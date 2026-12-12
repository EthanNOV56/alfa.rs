//! L3 Depth-2 research session domain (`AlfarsLab`, PIT epoch & lifecycle,
//! operational gates, and runtime telemetry/release/termination contracts).

pub(crate) mod gates;
mod in_memory;
mod lab;
mod lifecycle;
pub(crate) mod runtime;
pub(crate) mod state;
pub(crate) mod tushare_hooks;

pub use lab::{AlfarsLab, DirectLabBuildResult, resolve_symbols};
pub use state::{
    CachedMarket, CachedPostprocessContext, DynamicUniverseDef, InMemoryLabState, IndustrySpec,
    PitUniverseSummary, SessionCachedMarket, SessionCachedPostprocess, SessionSourceDigestCache,
};
pub(crate) use state::{DataSpecOrigin, LegacySessionSlots};
