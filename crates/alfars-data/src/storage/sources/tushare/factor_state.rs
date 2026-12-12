//! Stable Data-owned carriers for strict CPU factor backtests (CR-072a, L1).
//!
//! Thin facade over [`types`], [`resolve`], and [`daily`].

mod daily;
mod resolve;
mod types;

pub use daily::inspect_daily_execution_coverage;
pub(crate) use daily::{FactorStateEnvImpl, canonical_execution_set, suspension_source_symbols};
pub use resolve::{daily_listing_dates, is_delisted_on};
pub(crate) use resolve::{execution_listing_dates, suspension_sets, whole_day_suspensions};
pub use types::{
    AdjustmentFactor, BackwardAdjustmentScale, CalendarAnnualization, CnListedSecurityScope,
    CurrencyCode, DailyCutoff, DailyTradableCell, DailyTradableState, DecimalPrice,
    DelistingEvidence, DelistingEvidenceKind, HistoricalListingDate, HistoricalListingSnapshot,
    ListingSnapshot, MarketTradableState, ParticipationState, PublishedLimitCell,
    PublishedLimitObservation, PublishedLimitSide, PublishedLimitSnapshot,
    PublishedLimitSourceCaliber, SourceRevision, SourceVersion, StableCalendarVersion,
    StablePanelInputVersion, StablePanelVersion, StablePriceBasis, StableUniverseVersion,
    StateBenchmark, TerminalEvidenceSource, TerminalEvidenceUnavailableReason, VersionedPanelInput,
    daily_tradable_state_native_bound,
};
