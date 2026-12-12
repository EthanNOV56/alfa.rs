//! Native Rust PyO3 surface for declarative Stage-1 `DataSpec` types (L4):
//! `UniverseSpec`, `SessionClock`, `TableSource`, `TableJoin`, `StaticJoin`,
//! `AsofJoin`, `EventTriggerJoin`, `EventCountJoin`, `EventAggJoin`,
//! `IntervalJoin`, `DateAsofJoin`, `FundamentalAsofJoin`, `EventStateJoin`,
//! `IntradayRollupJoin`, `FuturesRollJoin`, `OptionSurfaceJoin`,
//! `ForeignAsset`, `DataSpec`, plus `_resolve_source_files`.

mod asof_joins;
mod event_joins;
mod extract;
mod market_joins;
mod sources;
mod spec;

pub(crate) use asof_joins::{PyDateAsofJoin, PyEventStateJoin, PyFundamentalAsofJoin};
pub(crate) use event_joins::{
    PyAsofJoin, PyEventAggJoin, PyEventCountJoin, PyEventTriggerJoin, PyIntervalJoin, PyStaticJoin,
    PyTableJoin,
};
pub(crate) use extract::extract_source_ref;
pub(crate) use market_joins::{PyFuturesRollJoin, PyIntradayRollupJoin, PyOptionSurfaceJoin};
pub(crate) use sources::{PySessionClock, PyTableSource, PyUniverseSpec};
pub(crate) use spec::{_resolve_source_files, PyDataSpec, PyForeignAsset};
