# `alfars-data::panel` Specification

> Layer: **L1 Data-Plane (`alfars-data`)** · Architecture: [alfars-data.md](../../../architecture/modules/l1/alfars-data.md) · Algorithms: [pit-alignment-kernels.md](../../../algorithms/l1/alfars-data/pit-alignment-kernels.md), [columnar-panel-and-pool.md](../../../algorithms/l1/alfars-data/columnar-panel-and-pool.md) · Governing ADR: [ADR-008](../../../decisions/ADR-008-l1-data-plane-decomposition.md)

This specification defines the declarative `DataSpec` & `DataTable` contracts, multi-table / cross-frequency PIT alignment (`panel/align`) truth tables, canonical `(T × N)` `Panel`/`PanelCore`/`PanelWire` invariants, and explicit Frozen-Debt boundaries for `alfars_data::panel`.

## Compliance Baseline
- **Cross-Layer Capability Boundary**:
  - `panel/align` owns **multi-table and cross-frequency PIT alignment onto a primary `(symbol, date)` axis** (`TableJoin`, `StaticJoin`, `AsofJoin`, `DateAsofJoin`, `FundamentalAsofJoin`, `IntervalJoin`, `Event*Join`, `IntradayRollupJoin`, `quarterly` Q1→D1 PIT projection).
  - Single-panel completed-period calendar resampling (`1D → 1W/1M/1Q`) belongs exclusively to **L2 `alfars-expr::calendar_resample`** — never duplicated here.
- **Frozen Debts (Zero New Features Permitted)**:
  - `panel/dataspec/dsl*` (45-op Stage-1 tabular DSL): frozen; new expression operators belong exclusively in L2 `alfars-expr`.
  - `alfars-finmath` pricing calls inside `dsl_ops` and `joins_deriv` (`OptionSurfaceJoin` BS IV/Delta): frozen; new financial pricing models belong in L0 `alfars-finmath` invoked from L2 `alfars-expr`.
  - `assemble` disk cache (`read_cached_view`, `write_cached_view_atomic`, `load_cached_table`): frozen; new disk caching belongs exclusively in sibling L1 `alfars-persistence`.
- **Internalized Kernels**: `pit_joins` (0 external callers) is internalized as a private submodule under `panel/align/pit_kernels.rs` rather than a public crate-root module.

---

## 1. Declarative `DataSpec` & `DataTable` (`panel/dataspec/`)

### `DataTable` & `ColumnData` Invariants
```rust
pub enum ColumnData {
    F64 { values: Vec<f64>, valid: Option<Vec<u8>> },
    I64 { values: Vec<i64>, valid: Option<Vec<u8>> },
    Bool { values: Vec<u8>, valid: Option<Vec<u8>> },
    Date32 { values: Vec<i32>, valid: Option<Vec<u8>> },
    Str(StringArray),
}
```
- **Row-Length Invariant**: Every column in a `DataTable` has identical length `num_rows()`; any mismatch on construction or append returns `Err(DataError::Contract { .. })`.
- **`F64` Nullability Invariant**: Whenever `valid` is `Some(mask)` and `mask[i] == 0`, `values[i]` **MUST** be `f64::NAN`, enabling zero-copy `&[f64]` slicing directly into `dense::build_ephemeral_panel`.
- **Date Conversion Consolidation**: Duplicate `EPOCH_CE_DAYS` / civil-date helpers in `table.rs`, `parquet_filter.rs`, and `pit_joins.rs` delegate to a single checked helper backed by `alfars_core::time::Date`.

### Causal `adj_factor` Sanitization (`sanitize_adj_factor`)
| Policy | Input `adj_factor` State | Behavior |
|---|---|---|
| `SanitizeAdjFactor::Strict` | Any null, non-finite (`NaN`/`Inf`), or `<= 0.0` | Hard fail-closed `Err(DataError::Contract)` naming offending row |
| `SanitizeAdjFactor::FfillOrOne` | Null, non-finite, or `<= 0.0` | Strictly causal per-symbol forward-fill from latest prior valid `> 0.0` value; falls back to `1.0` strictly before the symbol's first valid observation (never back-fills from future rows) |

### Warmup & Lookback Planning (`assemble`)
- `compute_lookback_start_date`, `compute_safe_primary_min_date`, `compute_foreign_warmup_start`, and `infer_foreign_asset_lookback_td` compute conservative earlier start dates strictly prior to `start_date` using static AST lookback bounds — **never** extending past `cutoff` (`end_date`).

---

## 2. Multi-Table & Cross-Frequency PIT Alignment (`panel/align/`)

### Causal Admissibility Truth Table (`JoinSpec` — 13 Modes + Q1 Projection)

Every alignment operator MUST satisfy **zero-lookahead truncation invariance (`tol = 0.0`)**: physically truncating all input tables at any `trunc_date` yields bit-identical output on all rows with `date <= trunc_date`.

| Alignment Mode | Join Key & Time Condition | Tie-Breaking / Restatement Policy | Missing Cell Behavior |
|---|---|---|---|
| `TableJoin` | Exact `(key, date)` equality | Deterministic `keep="last"` in sorted file/row order | Null / `NaN` |
| `StaticJoin` | Exact `key` equality (time-invariant attributes) | Deterministic `keep="last"` | Null / `NaN` |
| `AsofJoin` | Same `key`, `right_ts <= left_ts` (optional `tolerance`) | Latest `right_ts <= left_ts`; deterministic last on ties | Null / `NaN` |
| `DateAsofJoin` | `right_date <= left_date` (optional `key` / global macro) | Latest `right_date <= left_date` | Null / `NaN` |
| `FundamentalAsofJoin` | Same `key`, **`announced_date <= left_date`** (never `period_end`) | Ordered by `(period_end, announced_date, update_flag, orig_row)` per `FundamentalDedupMode`; restatements supersede only on dates `>= restatement_announced_date` | Null / `NaN` before first disclosure |
| `IntervalJoin` | Same `key`, `start_date <= left_date <= end_date` (open `end_date` = active) | Latest `start_date` matching active interval | Null / `NaN` |
| `EventTriggerJoin` | Same `key`, event on `left_date` (or within lookback window) | Binary indicator / latest trigger value within causal window | `0` / Null |
| `EventCountJoin` | Same `key`, events in `[left_date - window, left_date]` | Exact integer event count (0 if none) | `0` |
| `EventAggJoin` | Same `key`, events in causal lookback window | `EventAggOp` (`Sum`, `Mean`, `Min`, `Max`, `Last`, `First`, `Count`) over finite values | Null / `NaN` if empty |
| `EventStateJoin` | Same `key`, `EventStateTransition` with `effective_date <= left_date` | Deterministic finite-state replay up to `left_date` | Default initial state / Null |
| `IntradayRollupJoin` | Same `key`, intraday bars mapped to `trading_day` via `SessionClock` (supports cross-midnight night sessions) | Completed-session aggregation strictly within `(symbol, trading_day)`; intra-session `lag_g` never crosses day boundary | Null / `NaN` |
| `quarterly` (`assemble_q1_panel`, `assemble_q1_asof_d1_panel`, `merge_q1_asof_d1_panel`) | Bitemporal Q1 panel gated strictly by **`visible_date <= decision_day`** (`Q1_VISIBILITY_POLICY = "visible_row_only_v1"`) | For each `(instrument, end_date)`, selects `max(announced_on)` among visible rows (`Q1_RESTATEMENT_POLICY = "latest_visible_v1"`). **Same-announcement conflicting values FAIL CLOSED** (`Err`, never row-order pick). Cutoff exactly on announcement day excludes. | Explicit `MissingReason::Missing` on quarter/day grid |
| `FuturesRollJoin` / `OptionSurfaceJoin` *(Frozen)* | Same underlying, `trade_date` causal roll / surface snapshot | Deterministic contract expiry parsing (`parse_contract_expiry_date`) and roll selection; `alfars-finmath` IV/Delta calls **frozen** | Null / `NaN` |

### Fail-Closed Join Error Rules
- Missing `left_key`, `right_key`, date/disclosure column, or requested physical field raises `Err(DataError::Contract)` listing available columns — never silently fills all-null columns.
- `quarterly` requires all 5 audit columns (`end_date`, `announced_on`, `visible_date`, `report_type`, `comp_type`); absence is `Err(DataError::UnknownReference { kind: ReferenceKind::Field, .. })`.

---

## 3. Canonical Aligned `(T × N)` Panel (`panel/core.rs`, `panel/dense.rs`)

### `PanelCore` Structural Invariants
- **Layout**: Contiguous C-order `channel × date × instrument` (`PANEL_LAYOUT = "channel_date_instrument_c"`), length `C * T * N` checked for overflow (`checked_mul`).
- **Axis Strictness**: `dates: Vec<TradingDate>` and `instruments: Vec<InstrumentId>` are strictly increasing (`axis[i] < axis[i+1]`).
- **Zero Bare `NaN` Invariant**: For every flat index `i`:
  - `values[i].is_nan()` $\iff$ `missing[i].is_some()`.
  - Non-finite `±Inf` is rejected on construction.
  - A present cell (`missing[i].is_none()`) MUST hold a finite `f64`.
- **Canonical Wire (`PanelWire`, `PANEL_WIRE_SCHEMA = "panel.v1"`)**:
  - Deterministic canonical encoding via streaming `BoundedPanelWireWriter` with scalar byte cap (`PANEL_WIRE_MAX_SCALAR_WRITE_BYTES = 64`), guaranteeing bit-identical SHA-256 payload fingerprints across runs and platforms.

### Price-Basis & Nominal Escape-Hatch Rules (`PanelPriceBasis`)
| `PanelPriceBasis` | Physical Columns Required | Transformation |
|---|---|---|
| `Raw` | Requested fields verbatim | None |
| `BackwardAdjusted { FirstValid }` | Requested fields + `adj_factor` | Anchored to first valid observation per instrument |
| `BackwardAdjusted { Cumulative }` | For `raw_*` escape-hatch fields (`raw_open`, `raw_high`, `raw_low`, `raw_close`, `raw_prev_close`, `raw_vwap`, `raw_volume`): underlying physical column unadjusted. For adjusted price fields (`open`, `high`, `low`, `close`, `prev_close`, `vwap`): `price * adj_factor(t)`. For `volume`: `volume / adj_factor(t)`. | Exact parity between `Pool::panel` and `dense::build_ephemeral_panel` |

### `dense::build_ephemeral_panel` Contract
- Accepts strictly increasing `dates_days: &[i32]`, unique `symbols: &[String]`, row indices `(row_date_idx, row_sym_idx)`, and `EphemeralChannel::{Float, Category}`.
- Rejects empty axes, empty channels, or channel-length mismatches with `Err(DataError::Internal)`.
- Returns `EphemeralPanelBuild { panel, orig_sym_to_col }` sorted strictly ascending by `stable_instrument_id(symbol)`, preserving exact `MissingReason` and `BackwardAdjusted { Cumulative }` parity with `Pool::panel`.
