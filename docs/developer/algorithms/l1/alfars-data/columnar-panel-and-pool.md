# `alfars-data` Columnar Panel, Pool & Interning Layouts

> Layer: **L1 Data-Plane (`alfars-data`)** · Architecture: [alfars-data.md](../../../architecture/modules/l1/alfars-data.md) · Specifications: [panel.md](../../../specifications/l1/alfars-data/panel.md), [feed.md](../../../specifications/l1/alfars-data/feed.md)

This document specifies the in-memory columnar layouts, parallel scatter-build mechanics, 1-byte missing-reason dictionary compression, canonical wire streaming, and lock-free/read-mostly interning structures shared across `panel/` and `feed/`.

---

## 1. Three Columnar Representations & Zero-Copy Bridges

L1 operates across three tightly bridged columnar layouts, each optimized for its access pattern:

| Structure | Location | Memory Layout | Primary Access Pattern |
|---|---|---|---|
| `DataTable` | `panel/dataspec/table.rs` | Vec of named typed columns (`F64`/`I64`/`Bool`/`Date32`/`Str`) with optional `Vec<u8>` validity masks (`mask[i] == 0 => values[i].is_nan()` for `F64`) | Stage-1 Parquet I/O, row filtering, multi-table PIT joins |
| `PanelCore` | `panel/core.rs` | Contiguous C-order `Vec<f64>` + `Vec<Option<MissingReason>>` indexed by `(c * T + t) * N + n` (`channel_date_instrument_c`) | Stage-2 `alfars-expr` vectorized rolling & cross-sectional kernels, canonical wire hashing |
| `Pool::ColumnarTable` | `feed/pool.rs` | Dataset-scoped dense `Vec<Vec<f64>>` + compact 1-byte status `Vec<Vec<u8>>` + interned `Vec<MissingReason>` | Incremental `Feed::sync` ingestion, composite stitching, slice queries |

### Direct Ephemeral Panel Scatter (`panel/dense.rs::build_ephemeral_panel`)
Bypasses temporary Parquet files and `Pool` staging when converting an assembled `DataTable` directly into a `Panel`:
1. **Instrument Axis Normalization ($O(N \log N)$)**: Computes `stable_instrument_id(symbol)` for each unique symbol, sorts ascending by `InstrumentId`, and records `orig_sym_to_col: Vec<usize>`.
2. **Rayon Per-Channel Parallel Allocation & Scatter ($O(C \cdot (T \cdot N + R))$ work, $O(C)$ parallel tasks)**:
   - Each output channel allocates its contiguous `T × N` `f64` buffer (initialized to `f64::NAN`) and `Option<MissingReason>` buffer (initialized to `Some(MissingReason::Missing)`) independently in parallel.
   - Scatters input rows via `(row_date_idx[r], orig_sym_to_col[row_sym_idx[r]])`; for `EphemeralChannel::Category`, resolves dictionary codes through `stable_category_hash_i64` as lossless `f64`.
3. **Cumulative Backward Adjustment Pass ($O(T \cdot N)$ per adjusted channel)**:
   - When `apply_cumulative_adj == true`, scales adjusted price channels by `* adj_factor(t, n)` and `volume` by `/ adj_factor(t, n)` while preserving `raw_*` nominal escape-hatch channels verbatim — matching `Pool::panel` bit-for-bit.

---

## 2. `Pool::ColumnarTable` 1-Byte Missing-Reason Interning (`feed/pool.rs`)

Storing a full `Option<MissingReason>` enum (plus heap `String` field names per cell) across multi-million-row `Pool` caches causes heavy memory amplification. `ColumnarTable` compresses metadata per dataset:

- **Field-Name Interning**: `field_names: Vec<FieldName>` + `field_index: HashMap<String, usize>` interns every column name once per dataset ($O(1)$ column lookup, zero per-row `String` clones).
- **1-Byte Status Encoding (`missing_codes: Vec<Vec<u8>>`)**:
  - `0` (`CELL_PRESENT`): finite value present in `values[col][row]`.
  - `1` (`CELL_ABSENT`): cell absent / not recorded on this row (maps to `MissingReason::Missing` without dictionary entry).
  - `2..=254` (`CELL_REASON_BASE + idx`): inline index into dataset-local `missing_reasons: Vec<MissingReason>` (up to 253 distinct reasons in 1 byte/cell).
  - `255` (`CELL_REASON_OVERFLOW`): rare fallback into `overflow_reasons: HashMap<(usize, usize), MissingReason>`.
- **Projected Incremental Materialization**: `materialized_columns: HashMap<String, HashSet<Date>>` tracks already-resident `(field, date)` pairs so subsequent projected syncs skip redundant column reads.

---

## 3. Process-Wide 52-Bit Lossless Interning (`storage/sources.rs`)

### `stable_category_hash_i64(label: &str) -> i64`
Allows string/category columns (e.g., industry codes, exchange tags) to travel inside numeric `PanelCore` (`Vec<f64>`) without inflating panel memory or losing future-truncation invariance:
- Computes deterministic 64-bit **FNV-1a** (`offset = 0xcbf2_9ce4_8422_2325`, `prime = 0x0100_0000_01b3`).
- Masks to the lower **52 positive bits** (`h & ((1u64 << 52) - 1)`, remapping `0 -> 1`).
- **IEEE-754 Exactness**: Every integer in `1..=2^52 - 1` round-trips losslessly through `f64` (`(key as f64).round() as i64 == key`), never collides with the `-1` missing group sentinel, and depends solely on the local UTF-8 string bytes (100% invariant under physical future truncation).
- **Read-Mostly Interning Table**: Fast path takes a shared `RwLock::read` check (`contains_key`) and only upgrades to `RwLock::write` on the first unseen label, amortizing lookup to $O(1)$ with zero write contention during Rayon parallel evaluation.

---

## 4. Streaming Canonical Wire & Bounded Serialization (`panel/core.rs`)

`PanelCore::write_canonical_wire<W: Write>` streams `PanelWire` (`panel.v1`) directly into any `Write` sink (such as a `Sha256` hasher or file writer) using `BoundedPanelWireWriter`:
- **Constant Streaming Memory ($O(1)$ extra heap beyond input panel)**: Never materializes a full JSON/wire `Vec<u8>` copy of a multi-gigabyte `(C × T × N)` panel just to hash or persist it.
- **Per-Scalar Write Bound**: Enforces `PANEL_WIRE_MAX_SCALAR_WRITE_BYTES = 64` per scalar emission and rejects non-finite bare `NaN`/`Inf` values on the wire, guaranteeing deterministic, bounded, cross-platform SHA-256 payload fingerprints.
