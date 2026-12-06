# `alfars-data::schema` Specification

> Layer: **L1 Data-Plane (`alfars-data`)** · Architecture: [alfars-data.md](../../../architecture/modules/l1/alfars-data.md) · Governing ADR: [ADR-008](../../../decisions/ADR-008-l1-data-plane-decomposition.md)

This specification defines the pure data-plane metadata contracts, error domain, canonical field catalog, dataset/composite registry, ingestion quality gate, trimmed master metadata, and direct-cut pruning rules for `alfars_data::schema`.

## Compliance Baseline
- **Leaf Domain**: `schema/` depends strictly on L0 (`alfars-core`, `alfars-contracts`) and `std`/`serde`/`sha2` — **zero** Arrow, Parquet, HTTP, ClickHouse, filesystem, or `crate::legacy` dependencies.
- **No Redundant L0 Re-Exports**: Downstream crates import L0 primitives (`InstrumentId`, `SourceId`, `DatasetHandle`, `StorageHandle`, `DataVersion`, `SchemaVersion`, `MissingReason`, `FieldArrival`, `CalendarKind`, `CalendarVersion`, `CalendarDay`, `CalendarFacts`, `PriceView`) directly from `alfars_core` or `alfars_contracts`, never through `alfars_data::*`.
- **Fail-Closed Lock & Error Discipline**: All contract/registration/validation failures return recoverable `Result<_, DataError>`. Poisoned shared locks return `Err(DataError::Internal { .. })` — never `PoisonError::into_inner`.

---

## 1. Error Domain (`schema/types.rs`)

```rust
#[derive(Debug, Clone, PartialEq)]
pub enum DataError {
    Transport { source: SourceId, reason: String },
    UnknownReference { kind: ReferenceKind, key: String },
    UnsupportedFrequency { reference: String },
    UnsupportedCapability { source: SourceId, capability: Capability },
    UnsupportedLayout { source: SourceId, layout: String },
    Storage { stage: String, reason: String },
    PriceUnavailable { reason: String },
    VisibilityBreach { reason: String },
    PriceVersionMismatch { expected: DataVersion, actual: DataVersion },
    Unmaterialized { dataset: String },
    StaleComposite { dataset: String, member: String },
    SnapshotUnavailable { at: Timestamp, contract_key: String },
    VersionNotVisible { reference: String, created_at: Timestamp, as_of: Timestamp },
    ResourceLimit { detail: String },
    Contract { detail: String },
    Internal { reason: String },
}
```

### Error-vs-Panic Contract
- All schema violations, unknown fields/datasets, missing prices, stale composites, visibility breaches, and poisoned locks return structured `DataError` variants.
- Production paths forbid `.unwrap()`, `.expect()`, and `panic!()`.

### Canonical Core Metadata Types Retained
- **Field & Contract Contracts**: `FieldName`, `FieldDType` (`Price | Volume | Amount | Ratio | Count | Text | Flag | Timestamp`), `FieldSpec`, `DataContract`, `CaliberDecl`, `DisclosureDecl`, `MissingDecl`, `PitRule`, `PriceBasisDecl`, `Precision`, `RoundingRule`, `RoundMethod`, `TimestampSemantics`, `ZoneBasis`, `BarCompositionRule`, `BarEndpoint`, `DayPriceKind`, `LimitBenchmark`, `CurrencyCode`, `AssetClass`, `CoverageDecl`, `SupplyStatus`, `Usage`, `SyncMode`, `SyncCursor`, `SyncReceipt`, `ReferenceKind`, `Capability`.
- **Dataset & Batch Types**: `DatasetDescriptor`, `SourceSchemaMap`, `RawBatch`, `RawRows`, `TypedRawRow`, `TypedValue`, `CleanRow`, `CleanBatch`, `QualityMark`, `Disposition`, `GateOutcome`.
- **Event & Stream Types**: `TradePhase`, `TradeTick`, `QuoteSnap`, `Bar`, `Auction`, `FeedEvent`, `FeedEventKind`, `EventFilter`, `FeedStream`, `SubscriptionList`.
- **Panel & Slice View Contracts**: `ColumnSlice`, `VectorField`, `VectorSlice`, `RelationSpec`, `NeighborEntry`, `NeighborView`, `PanelInput`, `PanelSpec`, `PanelCore`, `PanelWire`, `PanelCalendarLineage`, `PanelInputLineage`, `PanelVersion`, `PanelPriceBasis`, `AdjustmentAnchor`, `BoundCalendar`, `PoolBase`, `PoolContract`, `Q1PanelAudit`.

### Direct-Cut Pruning List (`types.rs`, `registry.rs` & `master.rs` — Zero External Callers)
Deleted directly with zero `#[deprecated]` shims:
- **Dead `master.rs` services, placeholder fields & `DEBT-038` stubs**: `CalendarService` (superseded by L0a `alfars_core::time::CalendarSemantics`), `Adjustment`, `Pit`, unused `Master` fields (`corrections`, `default_identity`, `default_profile`, `default_continuous`, `default_spread`, `default_benchmark`) and stub methods (`identity_chain`, `submit_correction`, `source_profile`, `continuous_rule`, `option_chain`, `spread_decl`, `taxonomy`, `benchmark_decl`, `index_events`), plus dead `DatasetRegistry::supply_changes` stub in `registry.rs`.
- **40 truly zero-caller types in `types.rs`** (all transitive types orphaned after trimming `Master`, `CalendarService`, `Adjustment`, `Pit`, and `supply_changes`): `VarietyId`, `BoardKind`, `LimitRule`, `ExpansionRule`, `SettlementCycle`, `RuleSet`, `CorrectionStage`, `CorrectionTicket`, `StitchRule`, `SwitchRule`, `ContinuousRule`, `OptionContractEntry`, `OptionChainSnap`, `SpreadKind`, `LegSelector`, `RollRule`, `SignConvention`, `SpreadDecl`, `TaxonomyScheme`, `IndustryTaxonomy`, `BenchmarkReturnKind`, `WeightingKind`, `MethodologyVersion`, `BenchmarkDecl`, `IndexConstituentEvent`, `CorporateActionEventId`, `FactorPoint`, `AdjustmentSeries`, `ActionKind`, `ActionPhase`, `DisclosureEvent`, `FactEntity`, `DisclosureStage`, `ChainVersion`, `Qualifier`, `FactPayload`, `DatedFact`, `SupplyChangeKind`, `SupplyChange`, `SourceProfile`.
- *(Note: `AliasEntry`, `QualificationKind`, `Qualification`, `LimitSide`, `TradeCorrection`, `ManualRow`, `ValueRange`, and `AlertLevel` are retained because they are field/variant payload types of active retained structs/enums: `IdentityChain`, `TradabilityView`, `StatusKind`, `FeedEvent`, `ManualBatch`, `FieldSpec`, and `ControlSignal`.)*

---

## 2. Canonical Field Catalog (`schema/canonical.rs`)

- `CanonicalFieldCatalog::seed()` is the single authoritative catalog mapping `(Frequency, FieldName)` to canonical `(FieldDType, unit, range)`.
- `catalog_frequency_label(Frequency)` ↔ `frequency_from_catalog_label(&str)` defines the bijective frequency vocabulary (`"1d"`, `"1m"`, `"tick"`, `"q1"`, etc.).
- Unit conversion (`unit_scale`, `convert_typed_unit`, `convert_text_unit`) and deterministic field derivations (`derive_canonical_fields`) fail closed on unknown unit pairs or non-finite inputs.
- Contract derivation during startup config (`storage/config`) looks up every declared field in `CanonicalFieldCatalog`; a catalog miss is a hard registration error (`DataError::UnknownReference { kind: ReferenceKind::Field, .. }`).

---

## 3. Dataset & Composite Registry (`schema/registry.rs`)

- **Physical 1:1 Discipline**: Each physical `DatasetHandle` maps to exactly one `DatasetDescriptor` and one registered `SourceId`.
- **Composite Datasets (`CompositeDatasetDecl`, `CompositeField`, `CompositeRegistration`)**:
  - Dimension keys (`symbol`, `trade_date`) never enter `CompositeField`; only business fields map to a single authoritative member `DatasetHandle`.
  - Registration snapshots each authoritative `(member_handle, field_name, FieldSpec)`.
  - At stitch/query time, any drift in a member's `FieldSpec`, discontinued field, or version divergence raises `DataError::StaleComposite` or `DataError::Contract` (fail closed; never silently re-derives).
- **Q1 As-Of Marker**: `DatasetRegistry` tracks handles designated as derived D1 as-of projections of a flat Q1 PIT panel; marking an unregistered handle fails closed.

---

## 4. Ingestion Quality Gate (`schema/gateway.rs`)

`Gateway::check(&self, batch: &RawBatch, contract: &DataContract, calendar: &CalendarFacts) -> GateOutcome` validates raw text/typed batches against `contract`.

### Parse & Range Truth Table (`DEBT-038` Fix)

| Input Cell State | Value Emitted in `CleanRow` | `MissingReason` | `QualityMark` |
|---|---|---|---|
| Present, parses as finite `f64`, within `[min, max]` | Parsed `f64` | `None` | None |
| Present, finite `f64`, violates `range.min` or `range.max` | Parsed `f64` (or rejected per disposition) | `None` | `QualityMark { rule: "range.{min\|max}:{field}", .. }` |
| Absent / empty string | `f64::NAN` | `Some(MissingReason::Missing)` | None |
| **Present, fails `f64` parse or non-finite (`NaN`/`Inf`)** | **`f64::NAN` (NEVER `0.0`!)** | **`Some(MissingReason::Missing)`** | `QualityMark { rule: "parse:{field}", .. }` |

- **Hard Invariant (`DEBT-038` Retired)**: Parse/dtype failure **MUST NEVER** zero-fill `0.0`. Every `f64::NAN` emitted by `Gateway::check` carries an explicit `MissingReason::Missing` so downstream `PanelCore` invariants hold without silent numeric corruption.

---

## 5. Trimmed Master Metadata (`schema/master.rs`)

- Retains strictly the minimal `Master` handle and `market_utc_offset_micros` helper required by `Pool` and downstream callers (`Master::new(&archive, &registry)`), plus `identities`/`params`/`tradability` lookups backed by fail-closed `RwLock` access (`DataError::Internal` on lock poison).
- Calendar lookups belong exclusively to L0a `alfars_core::time::CalendarSemantics` (`CalendarService`, `Adjustment`, and `Pit` are deleted).
