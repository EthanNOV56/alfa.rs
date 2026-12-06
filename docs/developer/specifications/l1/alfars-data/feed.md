# `alfars-data::feed` Specification

> Layer: **L1 Data-Plane (`alfars-data`)** · Architecture: [alfars-data.md](../../../architecture/modules/l1/alfars-data.md) · Algorithm: [columnar-panel-and-pool.md](../../../algorithms/l1/alfars-data/columnar-panel-and-pool.md) · Governing ADR: [ADR-008](../../../decisions/ADR-008-l1-data-plane-decomposition.md)

This specification defines the unified batch/streaming market feed (`feed/stream`), columnar working pool (`feed/pool`), and versioned price query surface (`feed/prices`) for core L1 Domain 4 (`alfars_data::feed`).

---

## 1. Unified Market Feed (`feed/stream.rs`)

```rust
pub trait MarketFeed: Send {
    fn subscribe(&mut self, list: &SubscriptionList) -> Result<FeedStream, DataError>;
    fn replay(
        &self,
        ctx: &VisibilityCtx,
        dataset: &DatasetHandle,
        window: DateRange,
    ) -> Result<FeedStream, DataError>;
    fn session_clock(&self) -> Option<&SessionClock>;
}
```

### Three-Lane Causal Visibility Truth Table (`Feed::replay`, `Pool`, `DataPool`)

| `VisibilityCtx` Lane | Day-Keyed Rows (D1 / Prices) | Intraday / Event Stream (`Timestamp`) | Query Past Upper Bound |
|---|---|---|---|
| `Research(ResearchCutoff::Date(d))` | Admits `td <= d` strictly | Admits `event_ts <= end_of_day(d)` (closed bars only) | `Err(DataError::VisibilityBreach)` or excluded per query verb (never silently clamped to future data) |
| `Research(ResearchCutoff::Instant(t))` | Admits `ctx.admits_day(td)` strictly | Admits `event_ts <= t` (closed bars only) | Fail-closed; future revisions raise `DataError::VersionNotVisible` |
| `PseudoProd(watermark)` | **Water-day excluded** (`td < water_day` via `ctx.admits_day(td)`) — prevents leaking end-of-day close on an intraday watermark | Admits `event_ts <= watermark` (closed bars only; `SessionClock`-gated when configured) | Excluded / fail-closed |
| `Prod` | All days within `window` | All events within `window` | Pointwise equivalent to live arrival |

### Feed Invariants
- `Feed::with_supply_scope(symbols)` applies exact byte-level membership filtering at ingest (never reinterpreted as a research universe).
- Unclosed bars (`Bar { closed: false, .. }`) are excluded from `Research` and `PseudoProd` replay streams (`DEBT-062` fix).
- `Feed::archive_current_version` returns `None` when no event archive is bound (callers fail closed on `None`).

---

## 2. In-Memory Working Pool (`feed/pool.rs`)

- Stores aligned `(Date, InstrumentId)` columnar observations per dataset with explicit `MissingReason` codes and version lineage.
- **Composite Materialization Guards**:
  - Querying an unmaterialized composite returns `Err(DataError::Unmaterialized { dataset })`.
  - Querying a composite whose member version has advanced returns `Err(DataError::StaleComposite { dataset, member })`.
- **No Fake Zero-Version Fallback (`DEBT-038`)**: Missing dataset version raises an explicit error rather than fabricating an all-zero `DataVersion`.
- **Fail-Closed Locking**: Poisoned internal `RwLock` returns `Err(DataError::Internal { .. })` (eliminating `PoisonError::into_inner` across core read/write paths).

---

## 3. Versioned Price Query Surface (`feed/prices.rs`)

- `DataPool::new(version: DataVersion)` is scope-bound (research and production scopes never share a `DataPool` instance).
- `DataPool::insert(instrument, date, price)` validates `u32::try_from(date.days())` (or keys directly on `TradingDate` / `u64`), eliminating unchecked `date.0 as u32` truncation and failing closed on lock poison.
- `DataPool::prices(&self, ctx: &VisibilityCtx, instruments: &[InstrumentId], window: DateRange) -> Result<PriceView, DataError>`:
  - Filters `window` strictly through `ctx.admits_day(td)` before lookup (days beyond the visibility upper bound are never queried).
  - For every admitted `(date, instrument)`, a missing price **MUST** fail closed with `Err(DataError::PriceUnavailable { .. })` (never forward-filled or zero-filled).
  - Binds `self.version.clone()` into the returned L0 `PriceView`.
- **Convergence Debt**: `Pool` (`feed/pool.rs`) and `DataPool` (`feed/prices.rs`) are documented duplicate in-memory read stores scheduled to converge onto a single pool implementation once callers unify.
