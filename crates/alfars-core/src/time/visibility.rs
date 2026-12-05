//! Three-lane PIT visibility capability model and field-arrival timing.

use serde::{Deserialize, Serialize};

use super::error::TemporalError;
use super::primitive::{MICROS_PER_DAY, SessionWindow, Timestamp, TradingDate};

/// Fixed research epoch boundary (either inclusive civil day or strict exclusive instant).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResearchCutoff {
    Date(TradingDate),
    Instant(Timestamp),
}

impl ResearchCutoff {
    #[must_use]
    pub const fn on(date: TradingDate) -> Self {
        Self::Date(date)
    }

    #[must_use]
    pub const fn at(ts: Timestamp) -> Self {
        Self::Instant(ts)
    }

    /// Instant-level research admission check (`utc_day(at) <= d` for `Date`, `at < b` for `Instant`).
    #[must_use]
    pub const fn admits_research(self, at: Timestamp) -> bool {
        match self {
            Self::Instant(bound) => at.micros() < bound.micros(),
            Self::Date(bound) => at.utc_day_u64() <= bound.days(),
        }
    }

    /// Day-granularity research admission check (`td <= d` for `Date`, `last_instant(td) < b` for `Instant`).
    #[must_use]
    pub const fn admits_research_date(self, td: TradingDate) -> bool {
        match self {
            Self::Date(bound) => td.days() <= bound.days(),
            Self::Instant(bound) => {
                let last_instant = td
                    .days()
                    .saturating_add(1)
                    .saturating_mul(MICROS_PER_DAY)
                    .saturating_sub(1);
                last_instant < bound.micros()
            }
        }
    }
}

/// When a market or reference field becomes knowable relative to a trading session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldArrival {
    /// Available before or at session open.
    PreOpen,
    /// Arrives incrementally during the trading session.
    Intraday,
    /// Finalized only at or after session close.
    PostClose,
}

/// Research-lane visibility capability: fixed cutoff boundary and epoch generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResearchCtx {
    cutoff: ResearchCutoff,
    generation: u32,
}

impl ResearchCtx {
    #[must_use]
    pub const fn new(cutoff: ResearchCutoff, generation: u32) -> Self {
        Self { cutoff, generation }
    }

    #[must_use]
    pub const fn cutoff(self) -> ResearchCutoff {
        self.cutoff
    }

    #[must_use]
    pub const fn generation(self) -> u32 {
        self.generation
    }
}

/// Pseudo-prod-lane visibility capability: monotonically advancing replay watermark.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PseudoProdCtx {
    water: Timestamp,
}

impl PseudoProdCtx {
    #[must_use]
    pub const fn starting_at(water: Timestamp) -> Self {
        Self { water }
    }

    #[must_use]
    pub const fn water(self) -> Timestamp {
        self.water
    }

    /// Monotonically advance the watermark (`t >= water`), failing closed on regression.
    pub const fn advance(&mut self, t: Timestamp) -> Result<(), TemporalError> {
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

/// Prod-lane visibility capability (wall-clock authority owned by deployment layer).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProdCtx;

/// Three-lane visibility context capability carrier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisibilityCtx {
    Research(ResearchCtx),
    PseudoProd(PseudoProdCtx),
    Prod(ProdCtx),
}

impl VisibilityCtx {
    /// Instant-level visibility check.
    #[must_use]
    pub const fn admits(self, at: Timestamp) -> bool {
        match self {
            Self::Research(rc) => rc.cutoff().admits_research(at),
            Self::PseudoProd(pp) => at.micros() <= pp.water().micros(),
            Self::Prod(_) => true,
        }
    }

    /// Day-granularity visibility check.
    #[must_use]
    pub const fn admits_day(self, td: TradingDate) -> bool {
        match self {
            Self::Research(rc) => rc.cutoff().admits_research_date(td),
            Self::PseudoProd(pp) => td.days() < pp.water().utc_day_u64(),
            Self::Prod(_) => true,
        }
    }

    /// Validate that query point `at` lies within the context's visible upper bound.
    pub const fn check_query_point(self, at: Timestamp) -> Result<(), TemporalError> {
        if self.admits(at) {
            Ok(())
        } else {
            Err(TemporalError::QueryPointBeyondCtx { at })
        }
    }

    /// Session-aware field admission under `FieldArrival` semantics.
    #[must_use]
    pub const fn admits_field_in_session(
        self,
        field_day: TradingDate,
        arrival: FieldArrival,
        session: SessionWindow,
        event_at: Option<Timestamp>,
    ) -> bool {
        match self {
            Self::Prod(_) => true,
            Self::Research(rc) => match rc.cutoff() {
                ResearchCutoff::Date(bound) => {
                    if field_day.days() > bound.days() {
                        return false;
                    }
                    match event_at {
                        None => true,
                        Some(ts) => rc.cutoff().admits_research(ts),
                    }
                }
                ResearchCutoff::Instant(_) => {
                    let effective = effective_arrival_instant(arrival, session, event_at);
                    rc.cutoff().admits_research(effective)
                }
            },
            Self::PseudoProd(pp) => {
                let effective = effective_arrival_instant(arrival, session, event_at);
                effective.micros() <= pp.water().micros()
            }
        }
    }
}

const fn effective_arrival_instant(
    arrival: FieldArrival,
    session: SessionWindow,
    event_at: Option<Timestamp>,
) -> Timestamp {
    match arrival {
        FieldArrival::PreOpen => match event_at {
            Some(ts) => ts,
            None => session.open(),
        },
        FieldArrival::Intraday => match event_at {
            Some(ts) => ts,
            None => session.close(),
        },
        FieldArrival::PostClose => match event_at {
            Some(ts) if ts.micros() > session.close().micros() => ts,
            _ => session.close(),
        },
    }
}
