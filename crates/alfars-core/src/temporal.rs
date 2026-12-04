// Temporal contract surface: trading dates, timestamps, immutable research
// epoch cutoffs (`ResearchCtx`), and monotonic replay watermarks (`PseudoProdCtx`).

use chrono::{Datelike, NaiveDate, TimeZone, Utc};
use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

// ---------------------------------------------------------------------------
// §1.1 TradingDate
// ---------------------------------------------------------------------------

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub struct TradingDate(pub u64);

impl TradingDate {
    pub fn from_u64(v: u64) -> Self {
        Self(v)
    }
    pub fn from_days(days: u64) -> Self {
        Self(days)
    }

    pub fn days(&self) -> u64 {
        self.0
    }

    pub fn date(&self) -> Date {
        Date::from_days(self.0 as u32)
    }
}

// ---------------------------------------------------------------------------
// §1.2 DayKind
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DayKind {
    FullTrading,
    HalfTrading,
    Closed,
}

// ---------------------------------------------------------------------------
// §1.3 SessionWindow
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionWindow {
    pub open: Timestamp,
    pub close: Timestamp,
}

// ---------------------------------------------------------------------------
// §1.4 CalendarBasis
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CalendarBasis {
    Trading,
    Workday,
    Civil,
}

// ---------------------------------------------------------------------------
// §1.5 Timestamp
// ---------------------------------------------------------------------------

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub struct Timestamp(pub u64);

impl Timestamp {
    pub fn from_u64(v: u64) -> Self {
        Self(v)
    }
    pub fn from_micros(us: u64) -> Self {
        Self(us)
    }

    pub fn micros(&self) -> u64 {
        self.0
    }

    #[allow(dead_code)] // DEBT-040: temporal contract surface pending wiring (B4/B5)
    pub fn from_civil_utc(
        year: i32,
        month: u8,
        day: u8,
        hour: u8,
        minute: u8,
        second: u8,
        micro: u32,
    ) -> Option<Self> {
        let date = NaiveDate::from_ymd_opt(year, month as u32, day as u32)?;
        let naive = date.and_hms_micro_opt(hour as u32, minute as u32, second as u32, micro)?;
        let micros = Utc.from_utc_datetime(&naive).timestamp_micros();
        (micros >= 0).then_some(Self(micros as u64))
    }

    pub fn date(&self) -> Date {
        Date::from_timestamp(self)
    }

    #[allow(dead_code)] // DEBT-040: temporal contract surface pending wiring (B4/B5)
    pub fn checked_add(&self, dur: Duration) -> Option<Self> {
        self.0.checked_add(dur.0).map(Self)
    }

    /// cr-045: consumed by paper-session window validation.
    pub fn duration_since(&self, earlier: &Timestamp) -> Duration {
        Duration(self.0.saturating_sub(earlier.0))
    }
}

// ---------------------------------------------------------------------------
// §1.6 TimeKind
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TimeKind {
    Event,
    Ingest,
    Process,
}

// ---------------------------------------------------------------------------
// §1.7 NavAxis
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NavAxis {
    TradingTick,
    CivilTick,
    CivilForwardFill,
}

// ---------------------------------------------------------------------------
// §1.8 ResearchCutoff
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResearchCutoff {
    Date(TradingDate),
    Instant(Timestamp),
}

impl ResearchCutoff {
    pub fn on(date: TradingDate) -> Self {
        Self::Date(date)
    }

    pub fn at(ts: Timestamp) -> Self {
        Self::Instant(ts)
    }

    pub fn admits_research(&self, at: &Timestamp) -> bool {
        match self {
            Self::Instant(bound) => at.micros() < bound.micros(),
            Self::Date(bound) => at.date() <= bound.date(),
        }
    }

    pub fn enforce_research(&self, at: &Timestamp) -> Result<(), TemporalError> {
        if self.admits_research(at) {
            Ok(())
        } else {
            Err(TemporalError::ResearchBoundaryBreach { at: *at })
        }
    }

    /// cr-053: day-granularity research-admission judge — the single semantic
    /// home for day-level cutoff decisions. The `Date` form reuses
    /// `admits_research` (pointwise equivalent to `td <= d`); the `Instant`
    /// form substitutes the last decidable instant of day `td` (next-day
    /// 00:00 minus 1μs, saturating arithmetic so extreme u64 internals never
    /// panic) into `admits_research`. No comparison logic is re-created here.
    pub fn admits_research_date(&self, td: TradingDate) -> bool {
        let last_instant =
            td.0.saturating_add(1)
                .saturating_mul(86_400_000_000)
                .saturating_sub(1);
        self.admits_research(&Timestamp(last_instant))
    }
}

// ---------------------------------------------------------------------------
// §1.8b FieldArrival (ADR-006 Wave 5): intraday field arrival timing
// ---------------------------------------------------------------------------

/// When a market or reference field becomes knowable relative to a trading session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldArrival {
    /// Available before or at session open (reference data, limit bands, pre-open auction).
    PreOpen,
    /// Arrives incrementally during the trading session (trades, quotes, intraday bars).
    Intraday,
    /// Finalized only at or after session close (daily close, settlement, post-close aggregates).
    PostClose,
}

// ---------------------------------------------------------------------------
// §1.8a VisibilityCtx (cr-055): three-lane visibility context family
// ---------------------------------------------------------------------------

/// Visibility context — the capability carrier for data queries (capability
/// = permission). Lane = context, not code branch: the same strategy/lab code
/// runs on all three lanes; only the ctx construction point differs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisibilityCtx {
    /// Research lane: fixed cutoff boundary.
    Research(ResearchCtx),
    /// Pseudo-prod lane: water level = simulated "now", advanced
    /// monotonically over the tail data.
    PseudoProd(PseudoProdCtx),
    /// Prod lane: wall clock authoritative.
    Prod(ProdCtx),
}

/// Research-lane context: visible upper bound = cutoff (fixed).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResearchCtx {
    cutoff: ResearchCutoff,
    generation: u32,
}

impl ResearchCtx {
    /// Construction discipline (cr-055): the single construction point is
    /// `AlfarsLab::set_cutoff` (carried by shape-lint candidate + review; the
    /// compiler guarantees the fields immutable).
    pub fn new(cutoff: ResearchCutoff, generation: u32) -> Self {
        Self { cutoff, generation }
    }

    pub fn cutoff(&self) -> ResearchCutoff {
        self.cutoff
    }

    pub fn generation(&self) -> u32 {
        self.generation
    }
}

/// Pseudo-prod-lane context: visible upper bound = water (monotonically
/// increasing with the replay cursor; the typed form of the cr-052 I-42
/// supply watermark).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PseudoProdCtx {
    water: Timestamp,
}

impl PseudoProdCtx {
    /// Construction discipline (cr-055): the single construction point is the
    /// pseudo-prod lane entry (`AlfarsLab::enter_pseudo_prod`), water start =
    /// replay window start.
    #[cfg_attr(not(test), allow(dead_code))] // cr-055 T2 wires the paper/streaming assembly
    pub fn starting_at(water: Timestamp) -> Self {
        Self { water }
    }

    pub fn water(&self) -> Timestamp {
        self.water
    }

    /// The sole `&mut` channel: water advances monotonically (standstill is
    /// legal — no new events); regression is an explicit Err (fail-closed).
    #[cfg_attr(not(test), allow(dead_code))] // cr-055 T2 wires the replay-cursor advance
    pub fn advance(&mut self, t: Timestamp) -> Result<(), TemporalError> {
        if t.micros() < self.water.micros() {
            return Err(TemporalError::WatermarkRegression {
                water: self.water,
                attempted: t,
            });
        }
        self.water = t;
        Ok(())
    }
}

/// Prod-lane context: visible upper bound = clock authority (SystemClock wall
/// clock). Declared: wall-clock rollback is not defended — query semantics are
/// clock semantics; clock discipline belongs to the deployment layer.
/// Construction discipline (cr-055): the single construction point is
/// `AlfarsLab::enter_prod(replay_window)` (crate-level visibility; carried by
/// shape-lint candidate + review).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProdCtx;

impl VisibilityCtx {
    /// cr-055: mechanical visibility dispatch for the data layer — is an
    /// event/fact timestamped `at` visible under this ctx?
    /// Research → the cr-053 `admits_research` semantics (Instant: strict
    /// `at < bound`; Date: day-granularity `at.date() <= bound.date()`);
    /// PseudoProd → `at ≤ water` (inclusive watermark, cr-052 I-42);
    /// Prod → no research boundary (pointwise equivalent to the pre-cr-055
    /// behavior).
    pub fn admits(&self, at: &Timestamp) -> bool {
        match self {
            Self::Research(rc) => rc.cutoff().admits_research(at),
            Self::PseudoProd(pp) => at.micros() <= pp.water().micros(),
            Self::Prod(_) => true,
        }
    }

    /// Day-granularity admission for day-keyed rows (slice/panel/prices).
    /// Research → the cr-053 `admits_research_date` ruling; PseudoProd →
    /// `td.date() < water.date()` (cr-057): the water's own day row is NOT
    /// visible — a day row is an aggregate granularity and the data layer
    /// cannot tell a water-filtered partial day row from a full-day
    /// aggregate (`Pool::insert_row` direct insert is undefended), so the
    /// boundary is conservative (the old "supply side already filtered"
    /// convention has no mechanical carrier). Intraday information (last
    /// print) is carried by the moment-level event face (`admits`, inclusive
    /// `≤`) — the day-row strict `<` vs event-face inclusive `≤` asymmetry
    /// is intentional; equivalence: day D is visible once
    /// `water ≥ D+1 00:00 UTC`. Prod → no boundary.
    pub fn admits_day(&self, td: TradingDate) -> bool {
        match self {
            Self::Research(rc) => rc.cutoff().admits_research_date(td),
            Self::PseudoProd(pp) => td.date() < pp.water().date(),
            Self::Prod(_) => true,
        }
    }

    /// Query-point composition rule (cr-055): the query point must lie within
    /// the ctx's visible upper bound — violation is an explicit Err, never a
    /// silent clamp (clamping would mislabel the upper-bound state as the
    /// query-point state). Prod's "asking the future" (query point > wall
    /// clock) is NOT judged here: the data layer holds no clock — it is
    /// declared the consumer/assembly-side duty (on the Prod lane query
    /// semantics are clock semantics).
    pub fn check_query_point(&self, at: &Timestamp) -> Result<(), TemporalError> {
        let ok = match self {
            Self::Research(rc) => rc.cutoff().admits_research(at),
            Self::PseudoProd(pp) => at.micros() <= pp.water().micros(),
            Self::Prod(_) => true,
        };
        if ok {
            Ok(())
        } else {
            Err(TemporalError::QueryPointBeyondCtx { at: *at })
        }
    }

    /// Session-aware field admission under `FieldArrival` semantics.
    ///
    /// - `Prod`: always admitted (wall clock is owned by the deployment layer).
    /// - `Research(Date(bound))`: admitted iff `field_day.date() <= bound.date()`
    ///   (and `event_at`, if supplied, also satisfies the cutoff).
    /// - `Research(Instant)` / `PseudoProd`:
    ///   - `PreOpen`: gated by `event_at.unwrap_or(session.open)`.
    ///   - `Intraday`: gated by `event_at.unwrap_or(session.close)` (fail-closed when
    ///     no intraday event timestamp is supplied).
    ///   - `PostClose`: gated by `event_at.map_or(session.close, |t| t.max(session.close))`
    ///     so a post-close field is never admitted before session close.
    pub fn admits_field_in_session(
        &self,
        field_day: TradingDate,
        arrival: FieldArrival,
        session: &SessionWindow,
        event_at: Option<Timestamp>,
    ) -> bool {
        match self {
            Self::Prod(_) => true,
            Self::Research(rc) => match rc.cutoff() {
                ResearchCutoff::Date(bound) => {
                    field_day.date() <= bound.date()
                        && event_at.is_none_or(|ts| rc.cutoff().admits_research(&ts))
                }
                ResearchCutoff::Instant(_) => {
                    let effective = match arrival {
                        FieldArrival::PreOpen => event_at.unwrap_or(session.open),
                        FieldArrival::Intraday => event_at.unwrap_or(session.close),
                        FieldArrival::PostClose => {
                            event_at.map_or(session.close, |ts| ts.max(session.close))
                        }
                    };
                    rc.cutoff().admits_research(&effective)
                }
            },
            Self::PseudoProd(pp) => {
                let effective = match arrival {
                    FieldArrival::PreOpen => event_at.unwrap_or(session.open),
                    FieldArrival::Intraday => event_at.unwrap_or(session.close),
                    FieldArrival::PostClose => {
                        event_at.map_or(session.close, |ts| ts.max(session.close))
                    }
                };
                effective.micros() <= pp.water().micros()
            }
        }
    }

    /// Day-granularity field admission without a `SessionWindow`.
    ///
    /// - `Research`:
    ///   - `Date(bound)`: `field_day.date() <= bound.date()` for all arrival classes.
    ///   - `Instant(_)`: `PreOpen` checks start-of-day admission; `Intraday | PostClose`
    ///     enforce full-day `admits_research_date(field_day)`.
    /// - `PseudoProd`: `PreOpen` allows `field_day.date() <= water.date()`, while
    ///   `Intraday | PostClose` enforce conservative `field_day.date() < water.date()`.
    /// - `Prod`: always admitted.
    pub fn admits_daily_field(&self, field_day: TradingDate, arrival: FieldArrival) -> bool {
        match self {
            Self::Research(rc) => match (rc.cutoff(), arrival) {
                (ResearchCutoff::Date(bound), _) => field_day.date() <= bound.date(),
                (ResearchCutoff::Instant(_), FieldArrival::PreOpen) => {
                    let start_of_day = field_day.0.saturating_mul(86_400_000_000);
                    rc.cutoff().admits_research(&Timestamp(start_of_day))
                }
                (ResearchCutoff::Instant(_), FieldArrival::Intraday | FieldArrival::PostClose) => {
                    rc.cutoff().admits_research_date(field_day)
                }
            },
            Self::PseudoProd(pp) => match arrival {
                FieldArrival::PreOpen => field_day.date() <= pp.water().date(),
                FieldArrival::Intraday | FieldArrival::PostClose => {
                    field_day.date() < pp.water().date()
                }
            },
            Self::Prod(_) => true,
        }
    }
}

// ---------------------------------------------------------------------------
// §1.9 AvailabilityDecl
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AvailabilityDecl {
    pub inputs_available_at: Timestamp,
    pub earliest_tradable_at: Timestamp,
    pub validity: SignalValidity,
}

impl AvailabilityDecl {
    pub fn new(
        inputs_available_at: Timestamp,
        earliest_tradable_at: Timestamp,
        validity: SignalValidity,
    ) -> Self {
        Self {
            inputs_available_at,
            earliest_tradable_at,
            validity,
        }
    }

    pub fn visible_at(&self, at: &Timestamp) -> bool {
        at.micros() >= self.inputs_available_at.micros()
    }

    pub fn tradable_at(&self, at: &Timestamp) -> bool {
        self.visible_at(at) && at.micros() >= self.earliest_tradable_at.micros()
    }

    pub fn expired_at(&self, at: &Timestamp, cal: &CalendarSemantics) -> bool {
        match self.validity {
            SignalValidity::Immediate => at.micros() > self.earliest_tradable_at.micros(),
            SignalValidity::WithinBar => {
                let end = self.bar_end_micros(cal);
                at.micros() > end
            }
            SignalValidity::WithinDay => {
                let day_end = self.day_end_micros(cal);
                at.micros() > day_end
            }
            SignalValidity::Persistent => false,
        }
    }

    fn bar_end_micros(&self, cal: &CalendarSemantics) -> u64 {
        let td = cal.trading_date_of(&self.earliest_tradable_at);
        let sessions = cal.sessions_of(td);
        let contained = sessions
            .iter()
            .find(|s| {
                self.earliest_tradable_at.micros() >= s.open.micros()
                    && self.earliest_tradable_at.micros() < s.close.micros()
            })
            .map(|s| s.close.micros());
        // DEBT-065: midday-break fallback to the first session's close can
        // precede the signal's own tradable instant (WithinBar born-expired);
        // should fail explicitly instead of silently falling back.
        contained
            .or_else(|| sessions.first().map(|s| s.close.micros()))
            .unwrap_or(self.earliest_tradable_at.micros())
    }

    fn day_end_micros(&self, cal: &CalendarSemantics) -> u64 {
        let td = cal.trading_date_of(&self.earliest_tradable_at);
        cal.sessions_of(td)
            .iter()
            .map(|s| s.close.micros())
            .max()
            .unwrap_or(self.earliest_tradable_at.micros())
    }
}

// ---------------------------------------------------------------------------
// §1.10 SignalValidity
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SignalValidity {
    Immediate,
    WithinBar,
    WithinDay,
    Persistent,
}

// ---------------------------------------------------------------------------
// §1.11 Frequency
// ---------------------------------------------------------------------------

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
    /// CR-201: calendar-quarter frequency. Quarter boundaries are calendar
    /// quarter ends (leap/year boundaries included); v1 deliberately has no
    /// fixed 90/91/92-day period and is excluded from microsecond
    /// period-ratio resampling (`freq_period_micros` returns `None`).
    Q1,
}

fn freq_period_micros(freq: &Frequency) -> Option<u64> {
    Some(match freq {
        Frequency::M1 => 60_000_000,
        Frequency::M5 => 300_000_000,
        Frequency::M15 => 900_000_000,
        Frequency::M30 => 1_800_000_000,
        Frequency::H1 => 3_600_000_000,
        Frequency::H8 => 28_800_000_000,
        Frequency::D1 => 86_400_000_000,
        Frequency::W1 => 604_800_000_000,
        Frequency::MN1 => 2_592_000_000_000,
        Frequency::Q1 => return None,
    })
}

// ---------------------------------------------------------------------------
// §1.12 ResampleRule
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResampleRule {
    DownFirst,
    DownLast,
    DownMean,
    DownSum,
    UpForwardFill,
    UpForbidden,
    /// CR-201: the only declared Q1→D1 alignment. A Q1 value is known from its
    /// visibility row onward and is never broadcast backwards; use
    /// `align(x, asof_prev_quarter_v1, 1d)`. All other Q1 resampling remains a
    /// `FrequencyGuardrail` in v1.
    AsofPrevQuarterV1,
}

// ---------------------------------------------------------------------------
// §1.13 EffectivePoint
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EffectivePoint {
    Immediate,
    NextBatch,
    NextTradingDay,
}

impl EffectivePoint {
    pub fn resolve(&self, changed_at: &Timestamp, ctx: &EffectiveCtx) -> Timestamp {
        match self {
            EffectivePoint::Immediate => *changed_at,
            EffectivePoint::NextBatch => ctx.next_batch_at,
            EffectivePoint::NextTradingDay => {
                let current = ctx.calendar.trading_date_of(changed_at);
                let next = ctx.calendar.shift_trading(current, 1);
                ctx.calendar
                    .sessions_of(next)
                    .first()
                    .map(|s| s.open)
                    .unwrap_or(*changed_at)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// §1.14 EffectiveCtx
// ---------------------------------------------------------------------------

pub struct EffectiveCtx<'a> {
    pub next_batch_at: Timestamp,
    pub calendar: &'a CalendarSemantics,
}

// ---------------------------------------------------------------------------
// §1.15 CalendarSet / CalendarSemantics
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum CalendarSlotFacts {
    Forecast(Arc<CalendarFacts>),
    Official {
        had_forecast: bool,
        facts: Arc<CalendarFacts>,
    },
}

#[derive(Debug, Clone)]
struct CalendarSlot {
    market: String,
    facts: CalendarSlotFacts,
}

impl CalendarSlot {
    fn new(facts: Arc<CalendarFacts>) -> Self {
        let market = facts.market.clone();
        let facts = match facts.version {
            CalendarVersion::Forecast => CalendarSlotFacts::Forecast(facts),
            CalendarVersion::Official => CalendarSlotFacts::Official {
                had_forecast: false,
                facts,
            },
        };
        Self { market, facts }
    }

    fn update(&mut self, facts: Arc<CalendarFacts>) -> Result<(), String> {
        match facts.version {
            CalendarVersion::Forecast => {
                let (has_forecast, has_official) = match &self.facts {
                    CalendarSlotFacts::Forecast(_) => (true, false),
                    CalendarSlotFacts::Official { had_forecast, .. } => (*had_forecast, true),
                };
                if has_forecast {
                    return Err(format!(
                        "duplicate Forecast facts for ({:?}, {})",
                        facts.kind, facts.market
                    ));
                }
                if has_official {
                    return Err(format!(
                        "Forecast regression after Official publish for ({:?}, {})",
                        facts.kind, facts.market
                    ));
                }
                self.facts = CalendarSlotFacts::Forecast(facts);
            }
            CalendarVersion::Official => {
                let had_forecast = matches!(
                    &self.facts,
                    CalendarSlotFacts::Forecast(_)
                        | CalendarSlotFacts::Official {
                            had_forecast: true,
                            ..
                        }
                );
                self.facts = CalendarSlotFacts::Official {
                    had_forecast,
                    facts,
                };
            }
        }
        Ok(())
    }

    fn active(&self) -> Arc<CalendarFacts> {
        match &self.facts {
            CalendarSlotFacts::Forecast(facts) | CalendarSlotFacts::Official { facts, .. } => {
                facts.clone()
            }
        }
    }

    fn active_version(&self) -> CalendarVersion {
        match &self.facts {
            CalendarSlotFacts::Forecast(_) => CalendarVersion::Forecast,
            CalendarSlotFacts::Official { .. } => CalendarVersion::Official,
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

#[derive(Debug, Clone)]
pub struct CalendarSet {
    inner: Arc<CalendarSetInner>,
    generation: Arc<AtomicU64>,
}

impl Default for CalendarSet {
    fn default() -> Self {
        Self::new()
    }
}

impl CalendarSet {
    /// Initial-layer finalized entry point: an empty set filled by `insert`.
    pub fn new() -> Self {
        Self {
            inner: Arc::new(CalendarSetInner::default()),
            generation: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Insert one calendar data unit under its `(kind, market)` key.
    ///
    /// Validates: single-market assembly, no duplicate `(kind, market)` slot,
    /// exactly one Trading slot per market, and no forecast regression after
    /// an official version has been published (A82).
    pub fn insert(&mut self, facts: Arc<CalendarFacts>) {
        if let Some(expected) = self.inner.market.as_deref() {
            assert!(
                expected == facts.market,
                "CalendarSet is single-market: expected {expected}, got {}",
                facts.market
            );
        }
        let inner = Arc::make_mut(&mut self.inner);
        if inner.market.is_none() {
            inner.market = Some(facts.market.clone());
        }
        let slot = match facts.kind {
            CalendarKind::Trading => &mut inner.trading,
            CalendarKind::Publication => &mut inner.publication,
            CalendarKind::ConnectChannel => &mut inner.connect_channel,
        };
        match slot {
            Some(existing) => {
                existing
                    .update(facts)
                    .expect("calendar slot update invariant"); // prod-check: allow-expect
            }
            None => *slot = Some(CalendarSlot::new(facts)),
        }
        self.generation.fetch_add(1, Ordering::SeqCst);
        assert!(
            inner.trading.is_some(),
            "exactly one Trading slot per market required (found 0)"
        );
    }
}

pub struct CalendarSemantics {
    trading: CalendarSlot,
    publication: Option<CalendarSlot>,
    generation: Arc<AtomicU64>,
    built_generation: u64,
}

impl CalendarSemantics {
    pub fn new(set: &CalendarSet) -> Result<Self, TemporalError> {
        let trading = set
            .inner
            .trading
            .clone()
            .ok_or(TemporalError::MissingTradingCalendar)?;
        Ok(Self {
            trading,
            publication: set.inner.publication.clone(),
            generation: set.generation.clone(),
            built_generation: set.generation.load(Ordering::SeqCst),
        })
    }

    pub fn is_stale(&self) -> bool {
        self.generation.load(Ordering::SeqCst) != self.built_generation
    }

    fn ensure_fresh(&self) {
        assert!(
            !self.is_stale(),
            "stale calendar semantics: rebuild from the current CalendarSet"
        );
    }

    fn trading_slot(&self) -> &CalendarSlot {
        self.ensure_fresh();
        &self.trading
    }

    fn trading_facts(&self) -> Arc<CalendarFacts> {
        self.trading_slot().active()
    }

    pub fn market(&self) -> &str {
        self.trading_slot().market.as_str()
    }

    fn trading_days(&self) -> Vec<TradingDate> {
        let mut days: Vec<TradingDate> = self
            .trading_facts()
            .days
            .iter()
            .filter(|d| !d.sessions.is_empty())
            .map(|d| TradingDate::from_days(d.date.days() as u64))
            .collect();
        days.sort();
        days.dedup();
        days
    }

    pub fn trading_days_in(&self, window: DateRange) -> Vec<TradingDate> {
        self.trading_days()
            .into_iter()
            .filter(|day| {
                let date = day.date();
                date >= window.start && date <= window.end
            })
            .collect()
    }

    /// CR-201 Q1: the last trading day admitted by the visibility context.
    ///
    /// The Q1 panel cutoff is a *day* gate, so the query point must resolve to
    /// the last fully admitted session rather than the day containing an
    /// instant: a `Date` cutoff admits that day's rows, an `Instant` cutoff
    /// strictly before the day's end does not (the cr-053
    /// `admits_research_date` rule), and a PseudoProd watermark admits only
    /// days before its own day. Prod holds no cutoff authority in the data
    /// layer (wall clock is the deployment's), so it has no Q1 decision day
    /// and returns `None` — the caller fails closed instead of guessing.
    #[allow(dead_code)] // CR-201 P2 dispatches the Q1 panel assembly through this.
    pub fn admitted_trading_day(&self, visibility: &VisibilityCtx) -> Option<TradingDate> {
        if matches!(visibility, VisibilityCtx::Prod(_)) {
            return None;
        }
        self.trading_days()
            .into_iter()
            .rev()
            .find(|day| visibility.admits_day(*day))
    }

    /// CR-201 Q1: the first bound-calendar trading day strictly after `date`.
    /// Used by the visibility-integrity check (a report is visible only from a
    /// later session onward); `None` means the calendar carries no such day.
    #[allow(dead_code)] // CR-201 Q1 visibility-integrity + anchor surface.
    pub fn first_trading_day_after(&self, date: Date) -> Option<TradingDate> {
        self.trading_days()
            .into_iter()
            .find(|day| day.date() > date)
    }

    pub fn trading_date_of(&self, ts: &Timestamp) -> TradingDate {
        let facts = self.trading_facts();
        let mut days: Vec<&CalendarDay> = facts
            .days
            .iter()
            .filter(|d| !d.sessions.is_empty())
            .collect();
        days.sort_by_key(|d| d.date.days());
        assert!(!days.is_empty(), "trading calendar has no trading days");
        for day in &days {
            for (open, close) in &day.sessions {
                if ts.micros() >= open.micros() && ts.micros() < close.micros() {
                    return TradingDate::from_days(day.date.days() as u64);
                }
            }
        }
        let ts_date = ts.date();
        if let Some(day) = days.iter().find(|d| d.date == ts_date) {
            return TradingDate::from_days(day.date.days() as u64);
        }
        if let Some(day) = days.iter().rev().find(|d| d.date < ts_date) {
            return TradingDate::from_days(day.date.days() as u64);
        }
        // DEBT-065: timestamps before the calendar's first day silently map
        // to the first (future) trading day — should be a range error.
        TradingDate::from_days(days[0].date.days() as u64)
    }

    pub fn day_kind(&self, date: TradingDate) -> DayKind {
        let facts = self.trading_facts();
        match facts
            .days
            .iter()
            .find(|d| d.date.days() as u64 == date.days())
        {
            None => DayKind::Closed,
            Some(day) => {
                if day.sessions.is_empty()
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
                }
            }
        }
    }

    pub fn sessions_of(&self, date: TradingDate) -> Vec<SessionWindow> {
        let facts = self.trading_facts();
        facts
            .days
            .iter()
            .find(|d| d.date.days() as u64 == date.days())
            .map(|day| {
                day.sessions
                    .iter()
                    .map(|(open, close)| SessionWindow {
                        open: *open,
                        close: *close,
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn is_basis_day(&self, date: TradingDate, basis: CalendarBasis) -> bool {
        match basis {
            CalendarBasis::Civil => true,
            CalendarBasis::Trading => self.day_kind(date) != DayKind::Closed,
            CalendarBasis::Workday => self.trading_facts().days.iter().any(|d| {
                d.date.days() as u64 == date.days()
                    && !d.tags.iter().any(|t| matches!(t, DayTag::Holiday))
            }),
        }
    }

    pub fn shift_trading(&self, date: TradingDate, n: i32) -> TradingDate {
        let days = self.trading_days();
        let pos = days
            .iter()
            .position(|d| *d == date)
            .expect("trading date not present in calendar");
        let target = pos as i64 + n as i64;
        // DEBT-065: out-of-calendar shift panics instead of returning an
        // explicit Err.
        assert!(
            (0..days.len() as i64).contains(&target),
            "shift_trading out of calendar range"
        );
        days[target as usize]
    }

    pub fn shift_release(&self, date: TradingDate, n: i32) -> TradingDate {
        self.ensure_fresh();
        let facts = self
            .publication
            .as_ref()
            .expect("missing calendar slot for Publication") // prod-check: allow-expect
            .active();
        let mut days: Vec<TradingDate> = facts
            .days
            .iter()
            .map(|d| TradingDate::from_days(d.date.days() as u64))
            .collect();
        days.sort();
        days.dedup();
        let pos = days
            .iter()
            .position(|d| *d == date)
            .expect("date not present in publication calendar");
        let target = pos as i64 + n as i64;
        assert!(
            (0..days.len() as i64).contains(&target),
            "shift_release out of publication calendar range"
        );
        days[target as usize]
    }

    pub fn active_calendar_at(&self, _at: &Timestamp) -> CalendarVersion {
        self.trading_slot().active_version()
    }

    pub fn version(&self) -> CalendarVersion {
        self.trading_slot().active_version()
    }

    pub fn periods_per_year(&self, freq: &Frequency) -> f64 {
        let facts = self.trading_facts();
        let mut days: Vec<&CalendarDay> = facts
            .days
            .iter()
            .filter(|d| !d.sessions.is_empty())
            .collect();
        days.sort_by_key(|d| d.date.days());
        let (Some(first), Some(last)) = (days.first(), days.last()) else {
            return 0.0;
        };
        let first = first.date;
        let last = last.date;
        let span_days = (last.days() as i64 - first.days() as i64 + 1).max(1) as f64;
        let span_years = span_days / 365.25;
        match freq {
            Frequency::D1 => days.len() as f64 / span_years,
            Frequency::M1
            | Frequency::M5
            | Frequency::M15
            | Frequency::M30
            | Frequency::H1
            | Frequency::H8 => {
                let period = freq_period_micros(freq)
                    .expect("intraday frequencies have a fixed microsecond period");
                let total: u64 = days
                    .iter()
                    .flat_map(|d| &d.sessions)
                    .map(|(open, close)| close.micros().saturating_sub(open.micros()) / period)
                    .sum();
                total as f64 / span_years
            }
            Frequency::W1 => {
                let mut weeks = HashSet::new();
                for day in &days {
                    let nd = day.date.as_naive();
                    weeks.insert((nd.iso_week().year(), nd.iso_week().week()));
                }
                weeks.len() as f64 / span_years
            }
            Frequency::MN1 => {
                let mut months = HashSet::new();
                for day in &days {
                    let nd = day.date.as_naive();
                    months.insert((nd.year(), nd.month()));
                }
                months.len() as f64 / span_years
            }
            Frequency::Q1 => {
                // CR-201: calendar quarters, never a fixed 90/91/92-day ratio.
                let mut quarters = HashSet::new();
                for day in &days {
                    let nd = day.date.as_naive();
                    quarters.insert((nd.year(), (nd.month() - 1) / 3));
                }
                quarters.len() as f64 / span_years
            }
        }
    }
}

// ---------------------------------------------------------------------------
// §1.16 Clock
// ---------------------------------------------------------------------------

pub trait Clock: Send + Sync {
    fn now(&self) -> Timestamp;
}

pub struct SystemClock;

impl SystemClock {
    pub fn new() -> Self {
        Self
    }
}
impl Default for SystemClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for SystemClock {
    fn now(&self) -> Timestamp {
        let micros = Utc::now().timestamp_micros();
        Timestamp(micros.max(0) as u64)
    }
}

pub struct FrozenClock {
    frozen: Timestamp,
}

impl FrozenClock {
    pub fn new(frozen: Timestamp) -> Self {
        Self { frozen }
    }
}

impl Clock for FrozenClock {
    #[allow(dead_code)] // DEBT-040: temporal contract surface pending wiring (B4/B5)
    fn now(&self) -> Timestamp {
        self.frozen
    }
}

/// Declared drift upper bound (500 ms). NTP jumps beyond this bound are
/// rejected by downstream semantics; the bound itself is a parameter value
/// owned by the implementation, not a contract constant.
#[allow(dead_code)] // DEBT-040: temporal contract surface pending wiring (B4/B5)
pub const DRIFT_BOUND_MICROS: u64 = 500_000;

#[allow(dead_code)] // DEBT-040: temporal contract surface pending wiring (B4/B5)
pub fn drift_exceeds_bound(now: Timestamp, previous: Timestamp) -> bool {
    previous.micros().saturating_sub(now.micros()) > DRIFT_BOUND_MICROS
}

// ---------------------------------------------------------------------------
// §1.17 TemporalError
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TemporalError {
    ResearchBoundaryBreach {
        at: Timestamp,
    },
    FrequencyGuardrail {
        from: Frequency,
        to: Frequency,
    },
    ExpiredSignal {
        at: Timestamp,
    },
    StaleCalendar {
        have: CalendarVersion,
        current: CalendarVersion,
    },
    /// cr-055: PseudoProdCtx water regression — `advance` called with a
    /// timestamp earlier than the current water level.
    WatermarkRegression {
        water: Timestamp,
        attempted: Timestamp,
    },
    /// cr-055: query point beyond the visibility ctx's upper bound
    /// (fail-closed, no silent clamp).
    QueryPointBeyondCtx {
        at: Timestamp,
    },
    /// Exactly one `Trading` calendar slot per market is required to construct
    /// `CalendarSemantics`.
    MissingTradingCalendar,
}

impl fmt::Display for TemporalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for TemporalError {}

// ---------------------------------------------------------------------------
// §1.18 Date
// ---------------------------------------------------------------------------

const EPOCH_CE_DAYS: i32 = 719_163; // days from CE for 1970-01-01

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub struct Date(pub u32);

impl Date {
    pub fn from_civil(year: i32, month: u8, day: u8) -> Option<Self> {
        let nd = NaiveDate::from_ymd_opt(year, month as u32, day as u32)?;
        Some(Self((nd.num_days_from_ce() - EPOCH_CE_DAYS) as u32))
    }

    pub fn from_timestamp(ts: &Timestamp) -> Self {
        Self((ts.micros() / 86_400_000_000) as u32)
    }

    pub fn from_days(days: u32) -> Self {
        Self(days)
    }

    pub fn days(&self) -> u32 {
        self.0
    }

    #[allow(dead_code)] // DEBT-040: temporal contract surface pending wiring (B4/B5)
    pub fn as_naive(&self) -> NaiveDate {
        NaiveDate::from_num_days_from_ce_opt(EPOCH_CE_DAYS + self.0 as i32).expect("valid date")
    }

    #[allow(dead_code)] // DEBT-040: temporal contract surface pending wiring (B4/B5)
    pub fn add_days(&self, n: i64) -> Option<Self> {
        let days = self.0 as i64 + n;
        if days < 0 || days > u32::MAX as i64 {
            None
        } else {
            Some(Self(days as u32))
        }
    }
}

// ---------------------------------------------------------------------------
// §1.19 DateRange
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DateRange {
    pub start: Date,
    pub end: Date,
}

impl DateRange {
    pub fn new(start: Date, end: Date) -> Option<Self> {
        if start <= end {
            Some(Self { start, end })
        } else {
            None
        }
    }
}

/// CR-201 Q1: the calendar quarter-end grid of a range, inclusive on both
/// ends. Quarter boundaries are the civil calendar ones (`03-31`, `06-30`,
/// `09-30`, `12-31`) — never a fixed 90/91/92-day period — so leap and year
/// boundaries need no special case. The Q1 panel axis is this grid (a period
/// label axis, not a trading-day axis); an empty grid is the caller's error.
#[allow(dead_code)] // CR-201 P2 Q1 panel axis; P1 assembler + tests consume it.
pub fn quarter_ends_in(range: DateRange) -> Vec<Date> {
    const QUARTER_ENDS: [(u8, u8); 4] = [(3, 31), (6, 30), (9, 30), (12, 31)];
    let start = range.start.as_naive();
    let end = range.end.as_naive();
    let mut quarters = Vec::new();
    for year in start.year()..=end.year() {
        for (month, day) in QUARTER_ENDS {
            if let Some(date) = Date::from_civil(year, month, day)
                && range.start <= date
                && date <= range.end
            {
                quarters.push(date);
            }
        }
    }
    quarters
}

// ---------------------------------------------------------------------------
// §1.20 Duration
// ---------------------------------------------------------------------------

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub struct Duration(pub u64);

impl Duration {
    pub fn from_micros(us: u64) -> Self {
        Self(us)
    }

    pub fn micros(&self) -> u64 {
        self.0
    }
}

// ---------------------------------------------------------------------------
// §3.4 check_frequency (free function)
// ---------------------------------------------------------------------------

pub fn check_frequency(
    f_from: &Frequency,
    f_to: &Frequency,
    rule: &ResampleRule,
) -> Result<(), TemporalError> {
    let guardrail = || TemporalError::FrequencyGuardrail {
        from: *f_from,
        to: *f_to,
    };
    if *rule == ResampleRule::AsofPrevQuarterV1 {
        // CR-201: the asof declaration is exactly Q1→D1; no other source or
        // target is accepted through it.
        return if *f_from == Frequency::Q1 && *f_to == Frequency::D1 {
            Ok(())
        } else {
            Err(guardrail())
        };
    }
    if f_from == f_to {
        return Ok(());
    }
    // CR-201: Q1 is a calendar family, not a microsecond period ratio. Every
    // other down/up sample involving Q1 fails closed.
    if *f_from == Frequency::Q1 || *f_to == Frequency::Q1 {
        return Err(guardrail());
    }
    let from = freq_period_micros(f_from).expect("non-Q1 frequencies have a fixed period");
    let to = freq_period_micros(f_to).expect("non-Q1 frequencies have a fixed period");
    if from < to {
        match rule {
            ResampleRule::DownFirst
            | ResampleRule::DownLast
            | ResampleRule::DownMean
            | ResampleRule::DownSum => Ok(()),
            _ => Err(guardrail()),
        }
    } else if from > to {
        match rule {
            ResampleRule::UpForwardFill => Ok(()),
            _ => Err(guardrail()),
        }
    } else {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Lane S1 tests (prefix `lane1_`; spec-locked invariants I-1..I-19).
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::CalendarFacts;
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    fn t(s: &str) -> Timestamp {
        let (date, time) = s.split_once('T').expect("timestamp literal");
        let mut dp = date.split('-');
        let y: i32 = dp.next().unwrap().parse().unwrap();
        let mo: u8 = dp.next().unwrap().parse().unwrap();
        let d: u8 = dp.next().unwrap().parse().unwrap();
        let mut tp = time.split(':');
        let h: u8 = tp.next().unwrap().parse().unwrap();
        let mi: u8 = tp.next().unwrap().parse().unwrap();
        let sec: u8 = tp.next().unwrap().parse().unwrap();
        Timestamp::from_civil_utc(y, mo, d, h, mi, sec, 0).unwrap()
    }

    fn date(s: &str) -> Date {
        let mut it = s.split('-');
        Date::from_civil(
            it.next().unwrap().parse().unwrap(),
            it.next().unwrap().parse().unwrap(),
            it.next().unwrap().parse().unwrap(),
        )
        .unwrap()
    }

    fn trading_day(s: &str, windows: &[(&str, &str)]) -> CalendarDay {
        CalendarDay {
            date: date(s),
            sessions: windows.iter().map(|(o, c)| (t(o), t(c))).collect(),
            tags: vec![],
        }
    }

    fn facts(
        kind: CalendarKind,
        market: &str,
        version: CalendarVersion,
        days: Vec<CalendarDay>,
    ) -> Arc<CalendarFacts> {
        Arc::new(CalendarFacts {
            kind,
            version,
            market: market.to_string(),
            days,
            published_at: t("2024-01-01T00:00:00"),
        })
    }

    fn set_from(items: Vec<Arc<CalendarFacts>>) -> CalendarSet {
        let mut set = CalendarSet::new();
        for item in items {
            set.insert(item);
        }
        set
    }

    fn trading_calendar(days: Vec<CalendarDay>) -> CalendarSemantics {
        let set = set_from(vec![facts(
            CalendarKind::Trading,
            "CN",
            CalendarVersion::Official,
            days,
        )]);
        CalendarSemantics::new(&set).unwrap()
    }

    #[test]
    fn lane1_session_attribution_unique() {
        let cal = trading_calendar(vec![
            trading_day(
                "2024-01-02",
                &[
                    ("2024-01-02T09:30:00", "2024-01-02T11:30:00"),
                    ("2024-01-02T13:00:00", "2024-01-02T15:00:00"),
                ],
            ),
            trading_day(
                "2024-01-03",
                &[("2024-01-03T09:30:00", "2024-01-03T11:30:00")],
            ),
            trading_day(
                "2024-01-05",
                &[("2024-01-05T09:30:00", "2024-01-05T11:30:00")],
            ),
        ]);
        let d2 = TradingDate::from_days(date("2024-01-02").days() as u64);
        let d3 = TradingDate::from_days(date("2024-01-03").days() as u64);
        let d5 = TradingDate::from_days(date("2024-01-05").days() as u64);
        assert_eq!(cal.trading_date_of(&t("2024-01-02T10:00:00")), d2);
        assert_eq!(cal.trading_date_of(&t("2024-01-03T14:00:00")), d3);
        assert_eq!(cal.trading_date_of(&t("2024-01-02T23:00:00")), d2);
        // Saturday 2024-01-06 maps to the previous trading day 2024-01-05.
        assert_eq!(cal.trading_date_of(&t("2024-01-06T10:00:00")), d5);
    }

    #[test]
    fn lane1_trading_date_attribution_total() {
        let cal = trading_calendar(vec![
            trading_day(
                "2024-01-02",
                &[("2024-01-02T09:30:00", "2024-01-02T15:00:00")],
            ),
            trading_day(
                "2024-01-03",
                &[("2024-01-03T09:30:00", "2024-01-03T15:00:00")],
            ),
            trading_day(
                "2024-01-04",
                &[("2024-01-04T09:30:00", "2024-01-04T15:00:00")],
            ),
            trading_day(
                "2024-01-05",
                &[("2024-01-05T09:30:00", "2024-01-05T15:00:00")],
            ),
        ]);
        for day in 1..=8 {
            for hour in [0, 6, 12, 18] {
                let at = Timestamp::from_civil_utc(2024, 1, day, hour, 0, 0, 0).unwrap();
                let _ = cal.trading_date_of(&at); // total function: must not panic
            }
        }
    }

    #[test]
    fn lane1_release_shift_ignores_trading_calendar() {
        let set = set_from(vec![
            facts(
                CalendarKind::Trading,
                "CN",
                CalendarVersion::Official,
                vec![
                    trading_day(
                        "2024-01-02",
                        &[("2024-01-02T09:30:00", "2024-01-02T15:00:00")],
                    ),
                    trading_day(
                        "2024-01-03",
                        &[("2024-01-03T09:30:00", "2024-01-03T15:00:00")],
                    ),
                    trading_day(
                        "2024-01-04",
                        &[("2024-01-04T09:30:00", "2024-01-04T15:00:00")],
                    ),
                ],
            ),
            facts(
                CalendarKind::Publication,
                "CN",
                CalendarVersion::Official,
                vec![
                    CalendarDay {
                        date: date("2024-01-02"),
                        sessions: vec![],
                        tags: vec![],
                    },
                    CalendarDay {
                        date: date("2024-01-04"),
                        sessions: vec![],
                        tags: vec![],
                    },
                ],
            ),
        ]);
        let cal = CalendarSemantics::new(&set).unwrap();
        let d1 = TradingDate::from_days(date("2024-01-02").days() as u64);
        assert_eq!(
            cal.shift_trading(d1, 1).days(),
            date("2024-01-03").days() as u64
        );
        assert_eq!(
            cal.shift_release(d1, 1).days(),
            date("2024-01-04").days() as u64
        );
    }

    #[test]
    fn lane1_official_supersedes_forecast() {
        let mut set = CalendarSet::new();
        set.insert(facts(
            CalendarKind::Trading,
            "CN",
            CalendarVersion::Forecast,
            vec![trading_day(
                "2024-01-02",
                &[("2024-01-02T09:30:00", "2024-01-02T15:00:00")],
            )],
        ));
        let old = CalendarSemantics::new(&set).unwrap();
        assert_eq!(old.version(), CalendarVersion::Forecast);
        set.insert(facts(
            CalendarKind::Trading,
            "CN",
            CalendarVersion::Official,
            vec![trading_day(
                "2024-01-02",
                &[("2024-01-02T09:30:00", "2024-01-02T15:00:00")],
            )],
        ));
        let fresh = CalendarSemantics::new(&set).unwrap();
        assert_eq!(fresh.version(), CalendarVersion::Official);
        assert_eq!(
            fresh.active_calendar_at(&t("2024-01-02T10:00:00")),
            CalendarVersion::Official
        );
        assert!(old.is_stale());
    }

    #[test]
    fn lane1_stale_calendar_rejected() {
        let mut set = CalendarSet::new();
        set.insert(facts(
            CalendarKind::Trading,
            "CN",
            CalendarVersion::Forecast,
            vec![trading_day(
                "2024-01-02",
                &[("2024-01-02T09:30:00", "2024-01-02T15:00:00")],
            )],
        ));
        let old = CalendarSemantics::new(&set).unwrap();
        set.insert(facts(
            CalendarKind::Trading,
            "CN",
            CalendarVersion::Official,
            vec![trading_day(
                "2024-01-02",
                &[("2024-01-02T09:30:00", "2024-01-02T15:00:00")],
            )],
        ));
        assert!(old.is_stale());
        let result = catch_unwind(AssertUnwindSafe(|| {
            old.trading_date_of(&t("2024-01-02T10:00:00"))
        }));
        assert!(result.is_err(), "stale instance must be rejected");
    }

    #[test]
    fn lane1_calendar_set_kind_market_no_mixup() {
        let set = set_from(vec![
            facts(
                CalendarKind::Trading,
                "CN",
                CalendarVersion::Official,
                vec![
                    trading_day(
                        "2024-01-02",
                        &[("2024-01-02T09:30:00", "2024-01-02T15:00:00")],
                    ),
                    trading_day(
                        "2024-01-04",
                        &[("2024-01-04T09:30:00", "2024-01-04T15:00:00")],
                    ),
                ],
            ),
            facts(
                CalendarKind::Publication,
                "CN",
                CalendarVersion::Official,
                vec![
                    CalendarDay {
                        date: date("2024-01-02"),
                        sessions: vec![],
                        tags: vec![],
                    },
                    CalendarDay {
                        date: date("2024-01-03"),
                        sessions: vec![],
                        tags: vec![],
                    },
                ],
            ),
            facts(
                CalendarKind::ConnectChannel,
                "CN",
                CalendarVersion::Official,
                vec![CalendarDay {
                    date: date("2024-01-05"),
                    sessions: vec![],
                    tags: vec![],
                }],
            ),
        ]);
        let cal = CalendarSemantics::new(&set).unwrap();
        let d1 = TradingDate::from_days(date("2024-01-02").days() as u64);
        assert_eq!(cal.trading_date_of(&t("2024-01-02T10:00:00")), d1);
        assert_eq!(
            cal.shift_trading(d1, 1).days(),
            date("2024-01-04").days() as u64
        );
        assert_eq!(
            cal.shift_release(d1, 1).days(),
            date("2024-01-03").days() as u64
        );
        assert!((cal.periods_per_year(&Frequency::D1) - 243.5).abs() < 1e-9); // 2 trading days over a 3-day span
    }

    #[test]
    fn lane1_forecast_slot_superseded() {
        let mut set = CalendarSet::new();
        set.insert(facts(
            CalendarKind::Trading,
            "CN",
            CalendarVersion::Forecast,
            vec![trading_day(
                "2024-01-02",
                &[("2024-01-02T09:30:00", "2024-01-02T15:00:00")],
            )],
        ));
        let old = CalendarSemantics::new(&set).unwrap();
        set.insert(facts(
            CalendarKind::Trading,
            "CN",
            CalendarVersion::Official,
            vec![trading_day(
                "2024-01-02",
                &[("2024-01-02T09:30:00", "2024-01-02T15:00:00")],
            )],
        ));
        assert!(old.is_stale());
        let result = catch_unwind(AssertUnwindSafe(|| old.version()));
        assert!(result.is_err());
    }

    #[test]
    fn lane1_dst_switch_day_sessions() {
        let cal = trading_calendar(vec![trading_day(
            "2024-03-10",
            &[
                ("2024-03-10T09:30:00", "2024-03-10T11:30:00"),
                ("2024-03-10T13:00:00", "2024-03-10T15:00:00"),
            ],
        )]);
        let sessions = cal.sessions_of(TradingDate::from_days(date("2024-03-10").days() as u64));
        assert_eq!(sessions.len(), 2);
        assert_eq!(sessions[0].open, t("2024-03-10T09:30:00"));
        assert_eq!(sessions[1].close, t("2024-03-10T15:00:00"));
    }

    #[test]
    fn lane1_periods_per_year_derived_from_calendar() {
        let two = trading_calendar(vec![
            trading_day(
                "2024-01-02",
                &[("2024-01-02T09:30:00", "2024-01-02T15:00:00")],
            ),
            trading_day(
                "2024-01-04",
                &[("2024-01-04T09:30:00", "2024-01-04T15:00:00")],
            ),
        ]);
        let three = trading_calendar(vec![
            trading_day(
                "2024-01-02",
                &[("2024-01-02T09:30:00", "2024-01-02T15:00:00")],
            ),
            trading_day(
                "2024-01-03",
                &[("2024-01-03T09:30:00", "2024-01-03T15:00:00")],
            ),
            trading_day(
                "2024-01-04",
                &[("2024-01-04T09:30:00", "2024-01-04T15:00:00")],
            ),
        ]);
        let p2 = two.periods_per_year(&Frequency::D1);
        let p3 = three.periods_per_year(&Frequency::D1);
        assert!((p2 - p3).abs() > 0.0);
        assert_ne!(p2, 252.0);
        assert!(three.periods_per_year(&Frequency::M5) > 0.0);
        // CR-201: quarters are calendar quarters, so two one-quarter calendars
        // over the same span have the same annualization despite differing
        // daily row counts.
        assert_eq!(
            two.periods_per_year(&Frequency::Q1),
            three.periods_per_year(&Frequency::Q1)
        );
    }

    #[test]
    fn cr201_q1_frequency_guardrail_exception() {
        assert!(
            check_frequency(
                &Frequency::Q1,
                &Frequency::D1,
                &ResampleRule::AsofPrevQuarterV1
            )
            .is_ok()
        );
        for rule in [
            ResampleRule::DownFirst,
            ResampleRule::DownLast,
            ResampleRule::DownMean,
            ResampleRule::DownSum,
            ResampleRule::UpForwardFill,
            ResampleRule::UpForbidden,
        ] {
            assert!(matches!(
                check_frequency(&Frequency::Q1, &Frequency::D1, &rule),
                Err(TemporalError::FrequencyGuardrail { .. })
            ));
        }
        for target in [Frequency::W1, Frequency::MN1] {
            assert!(matches!(
                check_frequency(&Frequency::Q1, &target, &ResampleRule::AsofPrevQuarterV1),
                Err(TemporalError::FrequencyGuardrail { .. })
            ));
        }
        assert!(matches!(
            check_frequency(
                &Frequency::D1,
                &Frequency::Q1,
                &ResampleRule::AsofPrevQuarterV1
            ),
            Err(TemporalError::FrequencyGuardrail { .. })
        ));
        assert!(matches!(
            check_frequency(
                &Frequency::Q1,
                &Frequency::Q1,
                &ResampleRule::AsofPrevQuarterV1
            ),
            Err(TemporalError::FrequencyGuardrail { .. })
        ));
        assert!(check_frequency(&Frequency::Q1, &Frequency::Q1, &ResampleRule::DownMean).is_ok());
    }

    #[test]
    fn lane1_boundary_day_belongs_to_research() {
        let cutoff = ResearchCutoff::on(TradingDate::from_days(date("2024-01-02").days() as u64));
        assert!(cutoff.admits_research(&t("2024-01-02T23:59:59")));
        assert!(cutoff.enforce_research(&t("2024-01-02T23:59:59")).is_ok());
        assert!(!cutoff.admits_research(&t("2024-01-03T00:00:00")));
        assert!(matches!(
            cutoff.enforce_research(&t("2024-01-03T00:00:00")),
            Err(TemporalError::ResearchBoundaryBreach { .. })
        ));
    }

    #[test]
    fn lane1_instant_boundary_starts_prod() {
        let cutoff = ResearchCutoff::at(t("2024-01-02T10:00:00"));
        assert!(cutoff.admits_research(&t("2024-01-02T09:59:59")));
        assert!(!cutoff.admits_research(&t("2024-01-02T10:00:00")));
    }

    // -----------------------------------------------------------------------
    // cr-053: admits_research_date (day-granularity cutoff judge).
    // -----------------------------------------------------------------------

    #[test]
    fn admits_research_date_date_branch_pointwise() {
        // Date form is pointwise equivalent to `td.0 <= d.0` (three td/d pairs).
        let pairs = [
            ("2024-01-01", "2024-01-02"),
            ("2024-01-02", "2024-01-02"),
            ("2024-01-03", "2024-01-02"),
        ];
        for (td_s, d_s) in pairs {
            let td = TradingDate::from_days(date(td_s).days() as u64);
            let d = TradingDate::from_days(date(d_s).days() as u64);
            assert_eq!(
                ResearchCutoff::on(d).admits_research_date(td),
                td.0 <= d.0,
                "{td_s} vs {d_s}"
            );
        }
    }

    #[test]
    fn admits_research_date_instant_midday() {
        // Instant cutoff at D 12:00: D-1 is admitted, D is not — a day
        // containing a prod instant stays out of research wholesale.
        let cutoff = ResearchCutoff::at(t("2024-01-03T12:00:00"));
        let d_prev = TradingDate::from_days(date("2024-01-02").days() as u64);
        let d_cur = TradingDate::from_days(date("2024-01-03").days() as u64);
        assert!(cutoff.admits_research_date(d_prev));
        assert!(!cutoff.admits_research_date(d_cur));
    }

    #[test]
    fn admits_research_date_instant_midnight() {
        // Instant cutoff exactly at D 00:00: D-1 is still admitted (the 1μs
        // rollback cancels strict `<` at the day boundary), D is not.
        let cutoff = ResearchCutoff::at(t("2024-01-03T00:00:00"));
        let d_prev = TradingDate::from_days(date("2024-01-02").days() as u64);
        let d_cur = TradingDate::from_days(date("2024-01-03").days() as u64);
        assert!(cutoff.admits_research_date(d_prev));
        assert!(!cutoff.admits_research_date(d_cur));
    }

    #[test]
    fn admits_research_date_td_on_cutoff_day() {
        let d_cur = TradingDate::from_days(date("2024-01-03").days() as u64);
        // Date form: the cutoff day itself belongs to research.
        assert!(ResearchCutoff::on(d_cur).admits_research_date(d_cur));
        // Instant midday form: the cutoff day does not.
        let midday = ResearchCutoff::at(t("2024-01-03T12:00:00"));
        assert!(!midday.admits_research_date(d_cur));
    }

    #[test]
    fn admits_research_date_saturating_max_cutoff() {
        // cutoff = max representable instant: every td's last instant is
        // strictly below u64::MAX -> wholesale admission; no panic, and the
        // monotonicity upper bound holds.
        let cutoff = ResearchCutoff::at(Timestamp::from_micros(u64::MAX));
        for td in [
            TradingDate::from_days(0),
            TradingDate::from_days(20_000),
            TradingDate(u64::MAX),
        ] {
            assert!(cutoff.admits_research_date(td));
        }
    }

    #[test]
    fn admits_research_date_saturating_max_td() {
        // cutoff = 1μs with td = u64::MAX: the last instant saturates to
        // u64::MAX - 1 > 1 -> not admitted; no panic.
        let cutoff = ResearchCutoff::at(Timestamp::from_micros(1));
        assert!(!cutoff.admits_research_date(TradingDate(u64::MAX)));
    }

    #[test]
    fn lane1_cutoff_must_be_explicit() {
        fn gate(cutoff: Option<&ResearchCutoff>, at: &Timestamp) -> Result<(), TemporalError> {
            match cutoff {
                Some(c) => c.enforce_research(at),
                None => Err(TemporalError::ResearchBoundaryBreach { at: *at }),
            }
        }
        assert!(gate(None, &t("2024-01-02T10:00:00")).is_err());
    }

    #[test]
    fn lane1_visibility_monotone_no_lookahead() {
        let decl = AvailabilityDecl::new(
            t("2024-01-02T09:00:00"),
            t("2024-01-02T10:00:00"),
            SignalValidity::WithinDay,
        );
        assert!(!decl.visible_at(&t("2024-01-02T08:59:59")));
        assert!(decl.visible_at(&t("2024-01-02T09:00:00")));
        assert!(!decl.tradable_at(&t("2024-01-02T09:30:00")));
        assert!(decl.tradable_at(&t("2024-01-02T10:00:00")));
        // Monotonicity: once true, stays true.
        let mut seen = false;
        for minute in 0..=30 {
            let at = Timestamp::from_civil_utc(2024, 1, 2, 9, minute as u8, 0, 0).unwrap();
            let v = decl.visible_at(&at);
            assert!(v || !seen);
            seen = seen || v;
        }
    }

    #[test]
    fn lane1_expired_signal_explicitly_voided() {
        let cal = trading_calendar(vec![trading_day(
            "2024-01-02",
            &[
                ("2024-01-02T09:30:00", "2024-01-02T11:30:00"),
                ("2024-01-02T13:00:00", "2024-01-02T15:00:00"),
            ],
        )]);
        let decl = AvailabilityDecl::new(
            t("2024-01-02T09:00:00"),
            t("2024-01-02T09:30:00"),
            SignalValidity::WithinDay,
        );
        assert!(!decl.expired_at(&t("2024-01-02T10:00:00"), &cal));
        assert!(decl.expired_at(&t("2024-01-02T15:00:01"), &cal));
        assert!(decl.expired_at(&t("2024-01-03T09:00:00"), &cal));
        let persistent = AvailabilityDecl::new(
            t("2024-01-02T09:00:00"),
            t("2024-01-02T09:30:00"),
            SignalValidity::Persistent,
        );
        assert!(!persistent.expired_at(&t("2024-02-01T09:00:00"), &cal));
    }

    #[test]
    fn lane1_guardrail_requires_explicit_rule() {
        assert!(matches!(
            check_frequency(&Frequency::M5, &Frequency::D1, &ResampleRule::UpForwardFill),
            Err(TemporalError::FrequencyGuardrail { .. })
        ));
        assert!(check_frequency(&Frequency::M5, &Frequency::D1, &ResampleRule::DownLast).is_ok());
        assert!(matches!(
            check_frequency(&Frequency::D1, &Frequency::M5, &ResampleRule::UpForbidden),
            Err(TemporalError::FrequencyGuardrail { .. })
        ));
        assert!(
            check_frequency(&Frequency::D1, &Frequency::M5, &ResampleRule::UpForwardFill).is_ok()
        );
        assert!(check_frequency(&Frequency::M5, &Frequency::M5, &ResampleRule::DownMean).is_ok());
    }

    #[test]
    fn frequency_h8_period_guardrail_and_annualization() {
        assert_eq!(freq_period_micros(&Frequency::H8), Some(28_800_000_000));
        assert!(check_frequency(&Frequency::H1, &Frequency::H8, &ResampleRule::DownLast).is_ok());
        assert!(check_frequency(&Frequency::H8, &Frequency::D1, &ResampleRule::DownMean).is_ok());
        assert!(
            check_frequency(&Frequency::D1, &Frequency::H8, &ResampleRule::UpForwardFill).is_ok()
        );
        assert!(matches!(
            check_frequency(&Frequency::H8, &Frequency::D1, &ResampleRule::UpForwardFill),
            Err(TemporalError::FrequencyGuardrail { .. })
        ));
        assert!(matches!(
            check_frequency(&Frequency::D1, &Frequency::H8, &ResampleRule::UpForbidden),
            Err(TemporalError::FrequencyGuardrail { .. })
        ));

        // Two full 24h days -> 3 H8 bars/day -> 3 * 365.25 = 1095.75 periods/year
        let cal = trading_calendar(vec![
            trading_day(
                "2024-01-01",
                &[("2024-01-01T00:00:00", "2024-01-02T00:00:00")],
            ),
            trading_day(
                "2024-01-02",
                &[("2024-01-02T00:00:00", "2024-01-03T00:00:00")],
            ),
        ]);
        let ppy = cal.periods_per_year(&Frequency::H8);
        assert!((ppy - 1095.75).abs() < 1e-9, "ppy={ppy}");
    }

    #[test]
    fn lane1_same_batch_same_config() {
        let cal = trading_calendar(vec![
            trading_day(
                "2024-01-02",
                &[("2024-01-02T09:30:00", "2024-01-02T15:00:00")],
            ),
            trading_day(
                "2024-01-03",
                &[("2024-01-03T09:30:00", "2024-01-03T15:00:00")],
            ),
        ]);
        let ctx = EffectiveCtx {
            next_batch_at: t("2024-01-02T16:00:00"),
            calendar: &cal,
        };
        let a = EffectivePoint::NextBatch.resolve(&t("2024-01-02T10:00:00"), &ctx);
        let b = EffectivePoint::NextBatch.resolve(&t("2024-01-02T11:00:00"), &ctx);
        assert_eq!(a, b);
        assert_eq!(a, ctx.next_batch_at);
    }

    #[test]
    fn lane1_next_trading_day_uses_calendar() {
        let cal = trading_calendar(vec![
            trading_day(
                "2024-01-02",
                &[("2024-01-02T09:30:00", "2024-01-02T15:00:00")],
            ),
            trading_day(
                "2024-01-04",
                &[("2024-01-04T09:30:00", "2024-01-04T15:00:00")],
            ),
        ]);
        let ctx = EffectiveCtx {
            next_batch_at: t("2024-01-02T16:00:00"),
            calendar: &cal,
        };
        let resolved = EffectivePoint::NextTradingDay.resolve(&t("2024-01-02T10:00:00"), &ctx);
        assert_eq!(resolved, t("2024-01-04T09:30:00")); // 01-03 is a holiday
    }

    #[test]
    fn lane1_drift_beyond_bound_rejected() {
        let previous = t("2024-01-02T10:00:00");
        let now = Timestamp::from_micros(previous.micros() - 600_000);
        assert!(drift_exceeds_bound(now, previous));
        let small = Timestamp::from_micros(previous.micros() - 100_000);
        assert!(!drift_exceeds_bound(small, previous));
    }

    #[test]
    fn lane1_frozen_clock_same_semantics() {
        fn visible(clock: &dyn Clock, decl: &AvailabilityDecl) -> bool {
            decl.visible_at(&clock.now())
        }
        let decl = AvailabilityDecl::new(
            t("2024-01-02T10:00:00"),
            t("2024-01-02T10:00:00"),
            SignalValidity::Immediate,
        );
        let frozen = FrozenClock::new(t("2024-01-02T10:00:00"));
        assert!(visible(&frozen, &decl));
        assert!(decl.visible_at(&t("2024-01-02T10:00:00")));
    }

    #[test]
    fn lane1_routing_by_declared_kind() {
        fn route(kind: TimeKind) -> &'static str {
            match kind {
                TimeKind::Event => "replay-sort",
                TimeKind::Ingest => "latency",
                TimeKind::Process => "schedule",
            }
        }
        assert_eq!(route(TimeKind::Event), "replay-sort");
        assert_eq!(route(TimeKind::Ingest), "latency");
        assert_eq!(route(TimeKind::Process), "schedule");
    }

    #[test]
    fn lane1_utc_single_timebase() {
        let ts = t("1970-01-01T00:00:01");
        assert_eq!(ts.micros(), 1_000_000);
        let date = Date::from_timestamp(&ts);
        assert_eq!(date, Date::from_civil(1970, 1, 1).unwrap());
    }

    #[test]
    fn lane1_leap_second_day_composite_ordering() {
        let a = (t("2024-06-30T23:59:59"), 2u64);
        let b = (t("2024-06-30T23:59:59"), 5u64);
        let c = (t("2024-07-01T00:00:00"), 0u64);
        let mut items = vec![c, a, b];
        items.sort();
        assert_eq!(items, vec![a, b, c]);
    }

    #[test]
    fn lane1_date_range_validation() {
        assert!(DateRange::new(date("2024-01-02"), date("2024-01-02")).is_some());
        assert!(DateRange::new(date("2024-01-03"), date("2024-01-02")).is_none());
    }

    #[test]
    fn lane1_date_from_civil_invalid() {
        assert!(Date::from_civil(2024, 2, 30).is_none());
        assert!(Date::from_civil(2024, 13, 1).is_none());
    }

    #[test]
    fn lane1_duration_micros_roundtrip() {
        let d = Duration::from_micros(123_456);
        assert_eq!(d.micros(), 123_456);
    }

    #[test]
    fn lane1_visibility_ctx_family_readonly() {
        // cr-055: lane = context — all three lanes wrap into the single
        // VisibilityCtx capability carrier; fields are getter-only.
        let rc = ResearchCtx::new(ResearchCutoff::at(t("2024-06-30T00:00:00")), 3);
        assert_eq!(rc.cutoff(), ResearchCutoff::at(t("2024-06-30T00:00:00")));
        assert_eq!(rc.generation(), 3);
        let pp = PseudoProdCtx::starting_at(t("2024-07-01T00:00:00"));
        assert_eq!(pp.water(), t("2024-07-01T00:00:00"));
        let lanes = [
            VisibilityCtx::Research(rc),
            VisibilityCtx::PseudoProd(pp),
            VisibilityCtx::Prod(ProdCtx),
        ];
        assert!(matches!(lanes[2], VisibilityCtx::Prod(ProdCtx)));
    }

    #[test]
    fn lane1_pseudo_prod_ctx_advance_monotonic() {
        // cr-055: advance is the sole &mut channel — monotone advance and
        // standstill (no new events) are legal; regression = explicit Err.
        let mut ctx = PseudoProdCtx::starting_at(t("2024-07-01T00:00:00"));
        ctx.advance(t("2024-07-01T00:00:00")).unwrap(); // standstill legal
        ctx.advance(t("2024-07-02T00:00:00")).unwrap();
        assert_eq!(ctx.water(), t("2024-07-02T00:00:00"));
        let err = ctx.advance(t("2024-07-01T00:00:00"));
        assert_eq!(
            err,
            Err(TemporalError::WatermarkRegression {
                water: t("2024-07-02T00:00:00"),
                attempted: t("2024-07-01T00:00:00"),
            })
        );
        // A rejected regression leaves the water level unchanged.
        assert_eq!(ctx.water(), t("2024-07-02T00:00:00"));
    }

    fn q1_calendar() -> CalendarSemantics {
        // Friday 04-26, Monday 04-29, Tuesday 04-30 and Monday 05-06 are
        // sessions; 04-27/04-28 are the weekend gap and stay absent.
        trading_calendar(
            ["2024-04-26", "2024-04-29", "2024-04-30", "2024-05-06"]
                .into_iter()
                .map(|s| {
                    trading_day(
                        s,
                        &[
                            (&format!("{s}T09:30:00"), &format!("{s}T11:30:00")),
                            (&format!("{s}T13:00:00"), &format!("{s}T15:00:00")),
                        ],
                    )
                })
                .collect(),
        )
    }

    fn q1_td(s: &str) -> TradingDate {
        TradingDate::from_days(date(s).days() as u64)
    }

    #[test]
    fn q1_admitted_trading_day_respects_cutoff_granularity() {
        let cal = q1_calendar();
        let day_cutoff =
            |s| VisibilityCtx::Research(ResearchCtx::new(ResearchCutoff::on(q1_td(s)), 0));
        // A non-trading cutoff day resolves to the last session before it.
        assert_eq!(
            cal.admitted_trading_day(&day_cutoff("2024-04-27")),
            Some(q1_td("2024-04-26"))
        );
        assert_eq!(
            cal.admitted_trading_day(&day_cutoff("2024-04-29")),
            Some(q1_td("2024-04-29"))
        );
        assert_eq!(
            cal.admitted_trading_day(&day_cutoff("2024-05-06")),
            Some(q1_td("2024-05-06"))
        );
        // The instant form is strict: a cutoff inside a session day has not
        // admitted that day yet (the containing session is not enough).
        let instant = |s| VisibilityCtx::Research(ResearchCtx::new(ResearchCutoff::at(t(s)), 0));
        assert_eq!(
            cal.admitted_trading_day(&instant("2024-04-29T10:00:00")),
            Some(q1_td("2024-04-26"))
        );
        assert_eq!(
            cal.admitted_trading_day(&instant("2024-04-29T23:59:59")),
            Some(q1_td("2024-04-26"))
        );
        assert_eq!(
            cal.admitted_trading_day(&instant("2024-04-30T00:00:00")),
            Some(q1_td("2024-04-29"))
        );
        // Prod has no data-layer cutoff authority for Q1.
        assert_eq!(
            cal.admitted_trading_day(&VisibilityCtx::Prod(ProdCtx)),
            None
        );
        // A cutoff before the calendar's first session has no admission.
        assert_eq!(cal.admitted_trading_day(&day_cutoff("2024-04-01")), None);
    }

    #[test]
    fn q1_admitted_trading_day_pseudo_prod_water_mark() {
        let cal = q1_calendar();
        let water = VisibilityCtx::PseudoProd(PseudoProdCtx::starting_at(t("2024-04-30T12:00:00")));
        // A day row is visible only once the watermark is past that day; the
        // water's own day (04-30) is not admitted.
        assert_eq!(cal.admitted_trading_day(&water), Some(q1_td("2024-04-29")));
        let after_close =
            VisibilityCtx::PseudoProd(PseudoProdCtx::starting_at(t("2024-05-01T00:00:00")));
        assert_eq!(
            cal.admitted_trading_day(&after_close),
            Some(q1_td("2024-04-30"))
        );
    }

    #[test]
    fn q1_first_trading_day_after_is_strict() {
        let cal = q1_calendar();
        assert_eq!(
            cal.first_trading_day_after(date("2024-04-26")),
            Some(q1_td("2024-04-29"))
        );
        // A weekend announcement is visible on the next session, not the
        // preceding one, and the boundary is strictly "after".
        assert_eq!(
            cal.first_trading_day_after(date("2024-04-27")),
            Some(q1_td("2024-04-29"))
        );
        assert_eq!(
            cal.first_trading_day_after(date("2024-04-25")),
            Some(q1_td("2024-04-26"))
        );
        assert_eq!(cal.first_trading_day_after(date("2024-05-06")), None);
    }

    #[test]
    fn q1_quarter_ends_are_calendar_boundaries() {
        let range = |start, end| DateRange::new(date(start), date(end)).unwrap();
        assert_eq!(
            quarter_ends_in(range("2023-12-30", "2024-04-01")),
            vec![date("2023-12-31"), date("2024-03-31")]
        );
        // Leap year: the boundaries are civil quarter ends, not 90-day steps.
        assert_eq!(
            quarter_ends_in(range("2024-01-01", "2024-12-31")),
            vec![
                date("2024-03-31"),
                date("2024-06-30"),
                date("2024-09-30"),
                date("2024-12-31"),
            ]
        );
        // Inclusive on both ends, and a non-quarter range is empty.
        assert_eq!(
            quarter_ends_in(range("2024-06-30", "2024-06-30")),
            vec![date("2024-06-30")]
        );
        assert!(quarter_ends_in(range("2024-01-01", "2024-01-02")).is_empty());
        assert!(quarter_ends_in(range("2024-04-01", "2024-06-29")).is_empty());
    }

    #[test]
    fn field_arrival_admits_across_research_pseudo_prod_and_prod() {
        let day = q1_td("2024-05-06");
        let next_day = q1_td("2024-05-07");
        let session = SessionWindow {
            open: t("2024-05-06T01:30:00"),
            close: t("2024-05-06T07:00:00"),
        };

        // 1. PseudoProd watermark at 01:00 UTC (before 01:30 open)
        let pp_pre =
            VisibilityCtx::PseudoProd(PseudoProdCtx::starting_at(t("2024-05-06T01:00:00")));
        assert!(pp_pre.admits_daily_field(day, FieldArrival::PreOpen));
        assert!(!pp_pre.admits_daily_field(day, FieldArrival::Intraday));
        assert!(!pp_pre.admits_daily_field(day, FieldArrival::PostClose));
        assert!(!pp_pre.admits_daily_field(next_day, FieldArrival::PreOpen));
        assert!(!pp_pre.admits_field_in_session(day, FieldArrival::PreOpen, &session, None));
        assert!(pp_pre.admits_field_in_session(
            day,
            FieldArrival::PreOpen,
            &session,
            Some(t("2024-05-06T00:45:00")),
        ));

        // 2. PseudoProd watermark intraday at 03:00 UTC (mid-session)
        let pp_mid =
            VisibilityCtx::PseudoProd(PseudoProdCtx::starting_at(t("2024-05-06T03:00:00")));
        assert!(pp_mid.admits_field_in_session(day, FieldArrival::PreOpen, &session, None));
        assert!(pp_mid.admits_field_in_session(
            day,
            FieldArrival::Intraday,
            &session,
            Some(t("2024-05-06T02:30:00")),
        ));
        assert!(!pp_mid.admits_field_in_session(
            day,
            FieldArrival::Intraday,
            &session,
            Some(t("2024-05-06T03:01:00")),
        ));
        // Intraday without event_at fails closed to session.close.
        assert!(!pp_mid.admits_field_in_session(day, FieldArrival::Intraday, &session, None));
        // PostClose cannot be admitted before session.close even if event_at is earlier.
        assert!(!pp_mid.admits_field_in_session(
            day,
            FieldArrival::PostClose,
            &session,
            Some(t("2024-05-06T02:00:00")),
        ));

        // 3. PseudoProd watermark at session close (07:00 UTC) and next day (00:00 UTC)
        let pp_close =
            VisibilityCtx::PseudoProd(PseudoProdCtx::starting_at(t("2024-05-06T07:00:00")));
        assert!(pp_close.admits_field_in_session(day, FieldArrival::PostClose, &session, None));
        // Daily conservative gate still waits until next UTC day for Intraday/PostClose.
        assert!(!pp_close.admits_daily_field(day, FieldArrival::PostClose));
        let pp_next =
            VisibilityCtx::PseudoProd(PseudoProdCtx::starting_at(t("2024-05-07T00:00:00")));
        assert!(pp_next.admits_daily_field(day, FieldArrival::Intraday));
        assert!(pp_next.admits_daily_field(day, FieldArrival::PostClose));

        // 4. Research lane (both Date and Instant cutoffs)
        let res_date = VisibilityCtx::Research(ResearchCtx::new(ResearchCutoff::on(day), 1));
        assert!(res_date.admits_daily_field(day, FieldArrival::PreOpen));
        assert!(res_date.admits_daily_field(day, FieldArrival::Intraday));
        assert!(res_date.admits_daily_field(day, FieldArrival::PostClose));
        assert!(!res_date.admits_daily_field(next_day, FieldArrival::PreOpen));
        assert!(res_date.admits_field_in_session(day, FieldArrival::PostClose, &session, None));
        assert!(!res_date.admits_field_in_session(next_day, FieldArrival::PreOpen, &session, None));

        let res_inst = VisibilityCtx::Research(ResearchCtx::new(
            ResearchCutoff::at(t("2024-05-06T07:00:00")),
            1,
        ));
        assert!(res_inst.admits_daily_field(day, FieldArrival::PreOpen));
        assert!(!res_inst.admits_daily_field(day, FieldArrival::PostClose));
        assert!(res_inst.admits_field_in_session(day, FieldArrival::PreOpen, &session, None));
        // Instant cutoff is strict `<`: 07:00 is not `< 07:00`.
        assert!(!res_inst.admits_field_in_session(day, FieldArrival::PostClose, &session, None));
        let res_inst_after = VisibilityCtx::Research(ResearchCtx::new(
            ResearchCutoff::at(t("2024-05-06T07:00:01")),
            1,
        ));
        assert!(res_inst_after.admits_field_in_session(
            day,
            FieldArrival::PostClose,
            &session,
            None,
        ));

        // 5. Prod lane admits all three arrival classes unconditionally.
        let prod = VisibilityCtx::Prod(ProdCtx);
        for arrival in [
            FieldArrival::PreOpen,
            FieldArrival::Intraday,
            FieldArrival::PostClose,
        ] {
            assert!(prod.admits_daily_field(next_day, arrival));
            assert!(prod.admits_field_in_session(next_day, arrival, &session, None));
        }

        // Serde snake_case roundtrip check.
        assert_eq!(
            serde_json::to_string(&FieldArrival::PreOpen).unwrap(),
            "\"pre_open\""
        );
        assert_eq!(
            serde_json::to_string(&FieldArrival::PostClose).unwrap(),
            "\"post_close\""
        );
    }
}

// ---------------------------------------------------------------------------
// Calendar data types (sunk from data/types.rs per DEBT-081)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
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

#[derive(Debug, Clone, PartialEq)]
pub enum DayTag {
    HalfDay,
    Holiday,
    MaintenanceWindow,
    ChannelClosed,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CalendarDay {
    pub date: Date,
    pub sessions: Vec<(Timestamp, Timestamp)>,
    pub tags: Vec<DayTag>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CalendarFacts {
    pub kind: CalendarKind,
    pub version: CalendarVersion,
    pub market: String,
    pub days: Vec<CalendarDay>,
    pub published_at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CalendarChange {
    pub kind: CalendarKind,
    pub market: String,
    pub affected: DateRange,
    pub summary: String,
    pub published_at: Timestamp,
}

/// Convert a UTC microsecond `Timestamp` into an Asia/Shanghai civil `Date`.
pub fn shanghai_date(at: Timestamp) -> Result<Date, &'static str> {
    let micros =
        i64::try_from(at.micros()).map_err(|_| "rebalance timestamp is outside chrono range")?;
    let offset = chrono::FixedOffset::east_opt(8 * 3600)
        .ok_or("Asia/Shanghai fixed UTC+8 offset is invalid")?;
    let local = Utc
        .timestamp_micros(micros)
        .single()
        .ok_or("rebalance timestamp is outside chrono range")?
        .with_timezone(&offset);
    Date::from_civil(local.year(), local.month() as u8, local.day() as u8)
        .ok_or("rebalance timestamp has invalid Asia/Shanghai date")
}

/// Convert a UTC microsecond `Timestamp` into an Asia/Shanghai `TradingDate`.
pub fn shanghai_trading_date(at: Timestamp) -> Result<TradingDate, &'static str> {
    Ok(TradingDate::from_days(shanghai_date(at)?.days() as u64))
}
