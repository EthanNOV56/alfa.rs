#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

//! Point-in-Time L1 Market Data-Plane (`alfars-data`, ADR-008):
//!
//! 1. [`schema`]: Leaf domain — pure metadata contracts, canonical field catalog,
//!    dataset/composite registry, ingestion quality gate, and trimmed master metadata.
//! 2. [`storage`]: Read-only physical columnar I/O, physical Parquet truncation,
//!    uniform read-only source adapters (`parquet`, `csv`, `clickhouse`, `tushare`),
//!    immutable archive, in-memory store, and startup configuration assembly.
//! 3. [`panel`]: Declarative `DataSpec`, multi-table/cross-frequency PIT alignment
//!    (`align`), canonical `(T × N)` `PanelCore`, and Rayon ephemeral dense panels.
//! 4. [`feed`]: Unified batch/streaming `MarketFeed`, working `Pool`, and
//!    version-bound `DataPool` price surface.

pub mod feed;
pub mod panel;
pub mod schema;
pub mod storage;

#[cfg(any(test, feature = "test-support"))]
pub mod testkit;
#[cfg(test)]
mod tests;

// Crate-internal aliases for L0 primitives (ADR-008: zero redundant public L0 re-exports).
pub(crate) use alfars_contracts::market::missing::MissingReason;
pub(crate) use alfars_core::ids::{
    DataVersion, DatasetHandle, InstrumentId, SchemaVersion, SourceId, StorageHandle,
};
pub(crate) use alfars_core::time::{
    CalendarDay, CalendarFacts, CalendarKind, CalendarVersion, DayTag,
};

// Explicit named top-level re-exports (zero `pub use ...::*` globs).
pub use feed::{DataPool, Feed, MarketFeed, Pool, ResolvedExplicitUniverseSelection};
pub use panel::{
    is_cumulative_adjusted_field, raw_escape_hatch_physical_field, required_physical_input_fields,
};
pub use schema::{
    AdjustmentAnchor, AssetClass, Auction, Bar, BarCompositionRule, BarEndpoint, BoundCalendar,
    CaliberDecl, CanonicalFieldCatalog, Capability, CleanRows, ColumnSlice, CompositeDatasetDecl,
    CompositeField, CoverageDecl, DataContract, DataError, DataSource, DatasetDescriptor,
    DatasetRegistry, DayPriceKind, DirectionCaliber, DisclosureDecl, Disposition, EventFilter,
    EventView, FeedEvent, FeedEventKind, FeedStream, FieldDType, FieldName, FieldSpec,
    FrequencySource, Gateway, LimitBenchmark, Master, MissingDecl, NeighborEntry, NeighborView,
    Panel, PanelCalendarLineage, PanelCore, PanelInput, PanelInputLineage, PanelPriceBasis,
    PanelSpec, PanelVersion, PanelWire, Permission, PitRule, PoolBase, PoolContract,
    PoolSnapshotVersion, Precision, PriceBasisDecl, QualityMark, QuoteSnap, RawBatch, RawRow,
    RawRows, ReferenceKind, RoundMethod, RoundingRule, SchemaMapEntry, SourceCapabilities,
    SourceSchemaMap, StatusKind, SubscriptionList, SupplyStatus, SyncCursor, SyncMode, SyncReceipt,
    TimestampSemantics, TradePhase, TradeTick, TypedRawRow, TypedValue, Usage, ValueRange,
    VectorField, VectorSlice, ZoneBasis, catalog_frequency_label, event_timestamp,
    frequency_from_catalog_label, market_utc_offset_micros, unit_scale,
};
pub use storage::sources::tushare::{
    FUND_NAV_T1_REQUIRED_COLS, OPT_CONTRACT_ADJ_OPTIONAL_COLS, OPT_CONTRACT_ADJ_REQUIRED_COLS,
    TushareProduct, derive_call_last_trading_date, fund_nav_t1_asof_join,
    opt_contract_adj_asof_join, validate_fund_nav_t1_columns, validate_opt_contract_adj_columns,
};
pub use storage::{
    Archive, AssembledDataEnv, CodeChangeCatalog, InstrumentSymbol, Store, assemble,
    configured_tushare_dataset_root, credential_like_key, default_contract, from_config,
    load_config, parse_config,
};

/// Crate-internal streaming SHA-256 wrapper delegating strictly to L0a `Sha256Sink`
/// and `Sha256Hex` (ADR-024 Stage 3a: eliminates direct `sha2` dependency from `alfars-data`).
pub(crate) struct Sha256Hasher(alfars_core::codec::canonical_json::Sha256Sink);

impl Sha256Hasher {
    pub(crate) fn new() -> Self {
        Self(alfars_core::codec::canonical_json::Sha256Sink::new())
    }

    pub(crate) fn update(&mut self, bytes: impl AsRef<[u8]>) {
        let _ = std::io::Write::write_all(&mut self.0, bytes.as_ref());
    }

    pub(crate) fn finalize(self) -> [u8; 32] {
        self.0.finish().1
    }

    pub(crate) fn finalize_hex(self) -> String {
        alfars_core::ids::Sha256Hex::<()>::from_bytes(self.finalize()).into_inner()
    }

    pub(crate) fn digest(bytes: impl AsRef<[u8]>) -> [u8; 32] {
        let mut h = Self::new();
        h.update(bytes);
        h.finalize()
    }

    pub(crate) fn digest_hex(bytes: impl AsRef<[u8]>) -> String {
        alfars_core::ids::Sha256Hex::<()>::from_bytes(Self::digest(bytes)).into_inner()
    }
}

impl std::io::Write for Sha256Hasher {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.0.flush()
    }
}
