//! Domain 1 (Leaf): Pure data-plane schemas, canonical field catalog,
//! dataset/composite registry, ingestion quality gate, and trimmed master metadata.
//!
//! Leaf invariant (ADR-008): depends strictly on L0 (`alfars-core`, `alfars-contracts`)
//! and `std`/`serde`/`sha2`/`chrono` — zero Arrow, Parquet, HTTP, ClickHouse, or OS I/O.

pub mod canonical;
pub mod gateway;
pub mod master;
pub mod registry;
pub mod time_util;
pub mod types;

pub use canonical::{
    CanonicalFieldCatalog, catalog_frequency_label, convert_text_unit, convert_typed_unit,
    derive_canonical_fields, frequency_from_catalog_label, unit_scale,
};
pub use gateway::Gateway;
pub use master::{
    Master, PANEL_CALENDAR_RULE_SCHEMA, cn_equity_sessions, lookup_category_label,
    lookup_instrument_symbol, market_utc_offset_micros, stable_category_hash_i64,
    stable_instrument_id,
};
pub use registry::{CompositeDatasetDecl, CompositeField, CompositeRegistration, DatasetRegistry};
pub use types::{
    AdjustmentAnchor, AlertLevel, AliasEntry, AssetClass, Auction, Bar, BarCompositionRule,
    BarEndpoint, BoundCalendar, CaliberDecl, Capability, CleanBatch, CleanRow, CleanRows,
    ColumnSlice, ControlSignal, CoverageDecl, DataContract, DataError, DataSource,
    DatasetDescriptor, DayPriceKind, DirectionCaliber, DisclosureDecl, Disposition, EventFilter,
    EventView, FeedEvent, FeedEventKind, FeedStream, FieldDType, FieldName, FieldSpec,
    FrequencySource, GateOutcome, IdentityChain, LimitBenchmark, LimitSide, Lineage, ManualBatch,
    ManualRow, MissingDecl, NeighborEntry, NeighborView, Panel, PanelCalendarLineage, PanelCore,
    PanelInput, PanelInputLineage, PanelPriceBasis, PanelSpec, PanelVersion, PanelWire, ParamKey,
    ParamValue, Permission, PitRule, PoolBase, PoolContract, PoolSnapshot, PoolSnapshotVersion,
    Precision, PriceBasisDecl, Q1PanelAudit, Qualification, QualificationKind, QualityMark,
    QuoteSnap, RawBatch, RawRow, RawRows, ReferenceKind, RelationSpec, RoundMethod, RoundingRule,
    SchemaMapEntry, SourceCapabilities, SourceCode, SourceSchemaMap, StatusKind, SubscriptionList,
    SubscriptionState, SupplyStatus, SyncCursor, SyncMode, SyncReceipt, TimeVaryingParam,
    TimestampSemantics, TradabilityView, TradeCorrection, TradePhase, TradeTick, TypedRawRow,
    TypedValue, Usage, ValueRange, VectorField, VectorSlice, ZoneBasis, event_timestamp,
    pool_contract_fingerprint,
};
