# `alfars-data::storage` Native Hive Scan & Physical Truncation Algorithms

> Layer: **L1 Data-Plane (`alfars-data`)** · Architecture: [alfars-data.md](../../../architecture/modules/l1/alfars-data.md) · Specification: [storage.md](../../../specifications/l1/alfars-data/storage.md)

This document specifies the physical I/O algorithms for native Arrow/Parquet Hive scanning (replacing DataFusion in `ParquetFileSource::hive_scan`), single-pass physical Parquet truncation (`parquet_filter`), and canonical date-conversion consolidation.

---

## 1. Native Arrow/Parquet Hive Scan (Replacing DataFusion)

### Problem With Legacy DataFusion Path
Previously, `ParquetFileSource::hive_scan` spun up a `tokio` runtime (`block_on`) and a `datafusion::prelude::SessionContext` with a `ListingTable` solely to perform four straightforward operations:
1. Discover Hive `key=value/*.parquet` files and prune by `trade_date` window bounds;
2. Project a requested column subset;
3. Filter rows by an optional single symbol (`code`/`symbol`);
4. Stream `RecordBatch`es into `Vec<TypedRawRow>`.

`storage/io.rs` (`dataspec/io.rs`) already performs partition pruning, column projection, and parallel Parquet decoding natively using `arrow` + `parquet` + `rayon` with **zero DataFusion and zero Tokio**.

### Native Replacement Algorithm (`ParquetFileSource::hive_scan`)

1. **Deterministic Partition Discovery & Pruning ($O(D \log D)$ on directory entries $D$)**:
   - Traverse `root` deterministically (lexicographically sorted directory entries).
   - Parse Hive segments `<key>=<value>` for declared `partition_keys`.
   - For fixed-width `YYYYMMDD` date partition keys (`trade_date`, `date`, or configured date key), prune entire partition subtrees outside `[window.start, window.end]` **before** opening any Parquet file handle or reading Parquet footers.
2. **Bounded Schema Sampling & Fail-Closed Projection ($O(C)$ on column count $C$)**:
   - Open the Parquet footer of the first in-window file (`sample_hive_schema`) to obtain the canonical Arrow schema.
   - Validate every requested column in `fields`: if absent from both the Parquet schema and `partition_keys`, fail closed immediately with `DataError::UnknownReference { kind: ReferenceKind::Field, .. }`.
   - Build a `parquet::arrow::ProjectionMask::roots(parquet_schema, &col_indices)` so unrequested Parquet column chunks are **never read or decompressed from disk**.
3. **Chunked Streaming Decode & Row-Level Symbol Filter ($O(R_{\text{pruned}} \cdot C_{\text{proj}})$ time, $O(B \cdot C_{\text{proj}})$ peak batch memory)**:
   - Iterate surviving partition files in deterministic order; for each file, open `ParquetRecordBatchReaderBuilder::try_new(file)?.with_projection(mask).with_batch_size(B)` (bounded batch size $B$, e.g. `16_384` rows).
   - Coerce cross-year string drift (`Utf8` / `LargeUtf8` / `Utf8View` / `Dictionary`) uniformly via a shared Arrow scalar extractor without loading full tables into memory.
   - Inject Hive partition key values directly from the pruned path metadata (zero per-row disk read for partition columns).
   - Apply the optional `symbol` equality check per row inside the streaming batch loop before materializing `TypedRawRow`.
4. **Runtime Elimination**:
   - Removes `datafusion`, `futures`, and `ParquetFileSource::hive_runtime: Option<tokio::runtime::Runtime>` completely — zero async runtime overhead for local Parquet scans.

### Complexity Summary

| Phase | Legacy DataFusion | Native Arrow/Parquet |
|---|---|---|
| Startup / Planner Overhead | `Tokio` runtime + `SessionContext` + SQL logical/physical optimizer | Zero (direct `ProjectionMask` + path pruning) |
| Directory & Partition Pruning | $O(D \log D)$ | $O(D \log D)$ (skips out-of-window footers) |
| Column I/O | Projected Parquet chunks | Identical `ProjectionMask` (only projected column chunks read) |
| Peak Batch Memory | Streaming `RecordBatch` | Bounded $O(B \cdot C_{\text{proj}})$ per batch |
| Compile-Time / Dep Weight | Heavy (`datafusion` + `futures` + `tokio` in Parquet path) | Pure `arrow` + `parquet` + `rayon` |

---

## 2. Parallel Multi-File Columnar Load (`storage/io.rs::load_table_raw`)

For `DataSpec` primary and sidecar table loads:
1. **File Resolution & Metadata Fingerprinting**: `resolve_source_files_with_meta` recursively collects sorted `*.parquet` files, applies Hive `year=` / `<date_col>=` pruning using `[min_date, cutoff]`, and collects `(posix_path, size_bytes, mtime_ns)` for deterministic SHA-256 fingerprinting.
2. **Rayon Parallel File Decode**: Surviving Parquet files are decoded in parallel via `files.par_iter()` using per-file `ProjectionMask`s, producing per-file typed `DataTable`s in deterministic index order.
3. **Schema Unification (`unify_column_kinds`)**: Across heterogeneous file batches (e.g., `Int64` in early years vs. `Float64` in later years, or `Utf8` vs. `LargeUtf8`), column kinds widen deterministically (`Bool` / `I64` → `F64`, `Date32` preserved, string variants normalized to Arrow `StringArray`) in a single concatenation pass ($O(R \cdot C)$).

---

## 3. Single-Pass Physical Parquet Truncation (`storage/parquet_filter.rs`)

Used by `lab.audit_truncation(..., tol=0.0)` to physically erase all rows with `date_col > trunc_date` from disk before re-running pipelines:

1. **Hive Partition Short-Circuit**: When traversing a Hive directory tree, any directory whose partition date key strictly exceeds `trunc_date` is skipped immediately (0 files opened, 0 output files written). Any partition strictly `<= trunc_date` still validates column presence / row survival deterministically.
2. **Unified 14-Type Arrow Predicate Evaluation ($O(R)$ per batch)**:
   - Dispatches once per `RecordBatch` on `date_array.data_type()` (avoiding per-row dynamic dispatch) across `Date32`, `Date64`, `Timestamp(S|Ms|Us|Ns)`, `Int8..64`, `UInt8..64`, `Utf8`, `LargeUtf8`, `Utf8View`, and `Dictionary<Int*/UInt*, Utf8*>`.
   - Builds a packed `arrow::array::BooleanArray` mask (`null => false`, `val <= trunc_val => true`) and slices the entire `RecordBatch` in one vectorized pass via `arrow::compute::filter_record_batch`.
3. **Fail-Closed Verification**: Tracks `total_rows_written`; if `date_col` is absent on any non-empty schema or `total_rows_written == 0` across the entire source, aborts with `DataError::Contract` (preventing empty/vacuous truncation runs).

---

## 4. Canonical Date-Conversion Consolidation

Previously, three L1 files independently duplicated `const EPOCH_CE_DAYS: i32 = 719_163` and civil-date / `YYYYMMDD` parsers (`dataspec/table.rs`, `parquet_filter.rs`, `pit_joins.rs`). All L1 date parsing and epoch-day conversions consolidate onto a single checked internal helper delegating to L0a `alfars_core::time::Date`:
- Zero unchecked `i32`/`u32` truncations or pre-1970 underflow paths.
- Single fast-path ASCII parser for fixed-width `YYYYMMDD` (8 bytes) and ISO `YYYY-MM-DD` (10 bytes) with zero heap allocation (eliminating temporary `String` allocations in hot batch loops like `str_date_le_ymd`).
