# `alfars-data::storage` Specification

> Layer: **L1 Data-Plane (`alfars-data`)** · Architecture: [alfars-data.md](../../../architecture/modules/l1/alfars-data.md) · Algorithm: [storage-io-and-truncation.md](../../../algorithms/l1/alfars-data/storage-io-and-truncation.md) · Governing ADR: [ADR-008](../../../decisions/ADR-008-l1-data-plane-decomposition.md)

This specification defines the read-only physical I/O contracts, universal two-plane Source/Ingest split, DataFusion retirement contract, physical truncation guarantees, archive invariants, and startup configuration assembly for `alfars_data::storage`.

## Compliance Baseline
- **Strictly Read-Only Market Plane**: `storage/` parses external files, lakes, and read-only databases into L1 tables/batches. Write-side vendor fetching, rate-limiting, raw `.json.lz4` archival, and `.zip`-to-Hive migration live in **L4 `alfars-cli`**.
- **Zero DataFusion / Zero `parking_lot`**: `datafusion`, `futures`, and `parking_lot` are completely removed from `alfars-data` (and `datafusion` from the workspace).
- **No New Disk Caches or OS Locks**: `store.rs` and `clickhouse_source.rs` disk caches are explicitly marked **Frozen Debt** (scheduled to converge onto sibling L1 `alfars-persistence`). `FetchLock`/`FetchState` live in `legacy::research`, never in core `storage/`.

---

## 1. Universal Two-Plane DataSource Contract

Every external data source splits symmetrically across two layers:

| Plane | Owner | Responsibility | Allowed Heavy Deps |
|---|---|---|---|
| **Write Side (Ingest & Migration)** | **L4 `alfars-cli`** | Vendor HTTP auth, rate-limiting, retry/backoff, raw `.json.lz4` capture, Hive partition publication, `.zip` migration, CLI log appenders (`tushare/{fetch, client, config, health, logging, table}`, `migrate`) | `reqwest`, `lz4`, `zip`, `tracing-appender`, `tracing-subscriber`, `time`, `dotenv`, `anyhow` |
| **Read Side (Source Adapters)** | **L1 `alfars-data::storage::sources`** | Read-only physical scan, column projection, Hive partition pruning, schema mapping (`SourceSchemaMap`), PIT column validation (`parquet`, `csv`, `clickhouse`, `tushare`) | `arrow`, `parquet`, `rayon`, `csv`, `encoding_rs`, read-only `clickhouse`/`reqwest` |

### Uniform Peer Source Adapters (`storage/sources/`)
1. **`sources/parquet.rs`** (`ParquetFileSource`, `FileLayout`, `validate_file_layout`):
   - **DataFusion Replacement Contract**: `ParquetFileSource::hive_scan(window, fields)` preserves exact prior behavior using native `arrow` + `parquet` (zero `datafusion`, zero `futures`, zero `tokio` runtime):
     - Partition pruning over fixed-width `YYYYMMDD` Hive partition directories (`trade_date=YYYYMMDD` or declared `partition_keys`) matching `window`.
     - Bounded schema sampling from one in-window file (tolerating cross-year `Utf8`/`LargeUtf8` drift via explicit reader coercion).
     - **Fail-Closed Projection**: Requesting a column absent from both the sampled file schema and `partition_keys` MUST return `Err(DataError::UnknownReference { kind: ReferenceKind::Field, .. })`.
     - Row-level symbol filter (`code` / `symbol`) applied per streamed `RecordBatch` without loading the entire lake into memory.
2. **`sources/csv.rs`** (`CsvFileSource`): Read-only CSV batch adapter with `SourceSchemaMap` normalization and explicit encoding support (`encoding_rs`).
3. **`sources/clickhouse.rs`** (`ClickHouseBatchSource` + `dataspec` HTTP read adapter):
   - Security invariants (fail-closed):
     - `ensure_readonly_url` rejects non-HTTP(S) schemes and mutating endpoints.
     - `validate_ch_ident`, `validate_ch_table_ident`, and `validate_ch_where_clause` reject SQL injection tokens, DDL/DML keywords, comments, and multi-statement separators.
     - `redact_sensitive` strips credentials/tokens from all error messages and logs.
   - **Convergence Debt**: Currently hosts two read transports (`clickhouse` crate in `sources.rs` and `reqwest` HTTP Parquet stream in `clickhouse_source.rs`); target convergence is a single read-only ClickHouse adapter (no third client permitted).
4. **`sources/tushare.rs`** (`TushareHiveSource`, `TushareProduct`, `TushareBoundedRead`, read-only `hive` helpers, `pit_contracts`, `CodeChangeCatalog`):
   - Strictly **read-only** Hive/PIT Parquet reader (`read_parquet`, `partition_file`, `full_product`, `PitSnapshot`, `read_pit_as_of`).
   - PIT contract validators & joins (`validate_opt_contract_adj_columns`, `validate_fund_nav_t1_columns`, `opt_contract_adj_asof_join`, `fund_nav_t1_asof_join`).
   - Generalized data-driven `CodeChangeCatalog` (replaces legacy 2-issuer `security_code_history` in `legacy::research`).
   - Write-side hive mutators used solely by `tushare/fetch.rs` move to `alfars-cli` alongside `fetch.rs`.
5. **Process-Wide Deterministic Interners** (`storage/sources.rs`):
   - `stable_instrument_id(symbol: &str) -> InstrumentId` and `lookup_instrument_symbol(InstrumentId) -> Option<Arc<str>>`.
   - `stable_category_hash_i64(label: &str) -> i64` (52-bit positive FNV-1a mask `1..=2^52-1`, lossless through IEEE-754 `f64`, never colliding with `-1` missing sentinel, 100% invariant under future truncation) and `lookup_category_label(i64) -> Option<Arc<str>>`.

---

## 2. Native Arrow/Parquet I/O (`storage/io.rs`)

Public contract:
- `resolve_source_files`, `resolve_source_files_with_meta`, `resolve_table_source_files` → `ResolvedSourceFiles { root, files, is_hive, all_hive_date_bounded, stats: Vec<FileStatEntry> }`.
- `load_table_raw` (column-projected, Rayon-parallel Parquet/Arrow IPC/in-memory `RecordBatch`/ClickHouse loader with multi-file `ColumnKind` unification).
- `load_calendar_dates` (sorted unique trading-calendar epoch days).
- `fingerprint_source` (deterministic SHA-256 over canonical POSIX paths, file sizes, and mtime metadata).
- `read_table_parquet`, `write_table_parquet`, `read_table_ipc`, `write_table_ipc`.

### Invariants
- File discovery order is **strictly deterministic** (lexicographically sorted POSIX paths) so multi-file `keep="last"` semantics are OS-independent.
- Hive partition pruning (`year=`, `trade_date=`, `<date_col>=`) skips out-of-range directories before opening Parquet footers.

---

## 3. Physical Parquet Truncation Filter (`storage/parquet_filter.rs`)

Public contract for `lab.audit_truncation(..., tol=0.0)`:
- `filter_parquet_physically(src, dst, date_col, trunc_date) -> Result<usize, DataError>`
- `filter_parquet_physically_with_options(...)`
- `filter_calendar_parquet_physically(src, dst, date_col, trunc_date) -> Result<usize, DataError>`

### Truth Table & Fail-Closed Guarantees
- Keeps strictly rows satisfying `date_col <= trunc_date` across all 14 supported Arrow column types (`Date32`, `Date64`, `Timestamp(Second|Millisecond|Microsecond|Nanosecond)`, `Int8..64`, `UInt8..64` as `YYYYMMDD`, `Utf8`/`LargeUtf8`/`Utf8View`/`Dictionary` as `YYYYMMDD` or `YYYY-MM-DD`).
- **Missing `date_col`**: Hard error (`DataError::Contract`), never silently copies unfiltered rows.
- **Zero surviving rows**: Hard error (fail-closed; prevents vacuous green truncation audits).
- **Null date values**: Excluded (`false` in filter mask).

---

## 4. Archive & Store (`storage/archive.rs`, `storage/store.rs`)

- **`Archive`**: Immutable versioned event/batch archive supporting `apply_schema_map`, deterministic row fingerprinting (`clean_row_fingerprint_part`), and `VisibilityCtx`-gated replay.
  - **Unclosed Bar Invariant (`DEBT-062` Fix)**: Under `VisibilityCtx::Research` and `VisibilityCtx::PseudoProd`, `FeedEvent::Bar(bar)` with `bar.closed == false` **MUST NOT** pass through unfiltered — unclosed bars are excluded from causal replay so intraday/partial bars cannot leak future close prices.
  - **Lock-Poison Discipline**: Poisoned `RwLock` returns `Err(DataError::Internal { .. })` (no `PoisonError::into_inner`).
- **`Store`** (`storage/store.rs`): **Frozen Debt** in-memory key-value backing placeholder (`put`, `get`, `remove`, `retained_bytes`, `fingerprint_enabled`). No new disk durability logic may be added here; durable storage belongs to `alfars-persistence`.

---

## 5. Pure Data-Plane Startup Config (`storage/config.rs`)

- `parse_config` / `load_config` / `assemble` / `from_config` parse explicit-path TOML (`version = 1`, `#[serde(deny_unknown_fields)]`) into `AssembledDataEnv`.
- **Fail-Closed Startup Rules**:
  - Unknown top-level domain, unknown field inside a known domain, unsupported `version`, or dangling route/source/dataset/composite reference → explicit startup `Err`.
  - `credential_like_key(key)` rejects any inline secret/token/password keys in TOML (secrets live strictly in local `.env` or environment variables).
  - `[instrument].symbols` defines **ingest supply scope only**, never a query-time research universe filter.
- **Decomposed `AssembledDataEnv` Invariant**:
  - `storage/config.rs` owns **only** core data-plane wiring fields and methods (`pool`, `dataset_handle`, `source_id`, etc.).
  - All 13+ vertical CR-xxx methods (`account_market`, `lob_replay`, `factor_inputs`, `factor_coverage`, `factor_state`, `daily_styles*`, `expr_corpus`, `mining_snapshot`, `local_mine_inputs`, `share_exchange`, `share_scale`, `termination_notice`) are decoupled into `legacy/` extension traits or standalone functions — zero `legacy` imports inside `storage/config.rs`.
  - Direct-delete dead `golden.rs` (788 LOC) and unused `AssembledDataEnv` test-only hooks.
