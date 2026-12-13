# `alfars-data` Architecture

> Layer: **L1 Data-Plane (`alfars-data` · 100% Legacy-Free · `21st / 21` `[strict_lint_ratchet]` · `0` Tarjan SCC Cycles)** · Governing ADRs: [ADR-008](../../../decisions/ADR-008-l1-data-plane-decomposition.md), [ADR-024](../../../decisions/ADR-024-workspace-zero-legacy-data-strict-lint-and-granularity.md)
> Scope: **Living architecture & implemented boundaries** — behavioral specifications live under [`specifications/l1/alfars-data/`](../../../specifications/README.md) (`schema.md`, `storage.md`, `panel.md`, `feed.md`) and [`alfars-data-zero-legacy-and-polish.md`](../../../specifications/l1/alfars-data-zero-legacy-and-polish.md).

## Purpose & Responsibility Boundaries

- **Owns (Implemented — ADR-008 + ADR-024)**:
  - Pure data-plane schemas, canonical field catalogs, dataset/composite registries, ingestion quality gates, and bounded instrument/category interning (`schema`: `MAX_INTERN_ENTRIES = 1_000_000` cap preserving deterministic hashing).
  - Read-only ingestion and schema normalization from external market data stores: native Arrow/Parquet Hive scans (`arrow`/`parquet 60.2`, zero `datafusion`), bounded CSV reads, hardened ClickHouse HTTP & Tokio-safe row-capped batch adapters, first-class pure-Rust `SourceKind::AkShare` (`storage/sources/akshare.rs`, `stock|etf|index|calendar` over shared `FetchLock` Hive lakes, [ADR-025](../../../decisions/ADR-025-akshare-first-class-source-alpha-zoo-and-engine-perf.md)), and the active Tushare read-only lake / PIT universe / Shenwan industry / tradable-state / daily-style / portable mining snapshot modules promoted cleanly under `storage/sources/tushare/`.
  - Symlink-refusing, FIFO-safe (`O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` on Unix; `cap-std`/`cap-fs-ext` on Windows), byte-bounded file reads and `O_EXCL` atomic temp publication (`storage/fs_read.rs`), preserving strict L1 sibling independence (`alfars-data ⊥ alfars-persistence`).
  - Declarative columnar panel assembly (`DataSpec`), physical Parquet truncation filtering (`audit_truncation`), and **multi-table / cross-frequency PIT alignment** onto a primary `(symbol, date)` axis (`joins`, `joins_event`, `joins_futures`, `joins_options`, `joins_intraday`, `pit_kernels`, `quarterly` Q1→D1 PIT projection).
  - Unified batch/streaming market feeds (`MarketFeed`), fail-closed `RwLock` in-memory working pools (`Pool`), and versioned price queries (`DataPool` → `PriceView`), strictly governed by L0 `VisibilityCtx` and `MissingReason`.
- **Does NOT own (Explicit Non-Goals & Single-Owner Boundaries)**:
  - **Calendars & date arithmetic** → owned by L0a `alfars-core::time`.
  - **Control-plane persistence, `lz4` compression, WAL, CAS blobs, or cross-workspace OS FS** → owned by sibling L1 `alfars-persistence` (`alfars-data ⊥ alfars-persistence` locked in `tools/policy.toml`).
  - **Write-side data acquisition, vendor HTTP scrapers, or lake migration** → owned by L4 `alfars-cli` (`fetch-tushare`, `fetch-akshare`, and `migrate_lake`).
  - **Expression DSL expansion, financial pricing solvers (`alfars-finmath`), or single-panel `1D→1W/1M/1Q` calendar resampling** → owned by L2 `alfars-expr`; existing Stage-1 `dataspec/dsl*` and `joins_futures`/`joins_options` pricing hooks remain frozen pending future L2 convergence.
  - **Legacy quarantine modules** → **100% deleted in ADR-024 Stage 2** (`0` `legacy/` files, `0` `::legacy::` references; permanently guarded by `tools/check_policy.py::scan_zero_legacy`).

## Universal Two-Plane DataSource Separation

Every external data source follows the same physical split regardless of vendor or storage medium:

```text
[L4 alfars-cli · Write Side]                       [L1 alfars-data::storage · Read Side]
  fetch-tushare / fetch-akshare / migrate_lake ──▶   sources/{parquet_*, csv, clickhouse*, akshare, tushare/*}
  (HTTP auth, rate-limit, retry, zip,                (Read-only parse, schema map, PIT validation,
   exclusive _fetch.lock swap fencing)                shared non-blocking FetchLock PIT readers)
```

Read-only PIT readers acquire a non-blocking **shared** `FetchLock` (`_fetch.lock`, `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`, `0o600`, no `O_TRUNC`) so concurrent readers coexist freely while excluding `alfars-cli` exclusive table swaps (`_fetch.<table>.lock < _fetch.lock < _fetch_state.lock`).

## Crate & Module Topology (Rust 2024 Edition — `106` Files, `0` SCC Cycles, `max_prod_loc = 1,421`)

```text
crates/alfars-data/src/
├── lib.rs                           # `#![forbid(unsafe_code)]`, 21st/21 `[strict_lint_ratchet]`, explicit exports (`0` `pub use *`)
├── schema.rs                        # [Domain 1 · Pure Leaf] Metadata, catalogs, registries & bounded interning (`0` IO)
├── schema/
│   └── {types, canonical, registry, gateway, master, time_util}.rs
├── storage.rs                       # [Domain 2] Read-only columnar IO, bounded O_NOFOLLOW FS, source adapters & config
├── storage/
│   ├── fs_read.rs                   # Pure leaf: Unix `O_NOFOLLOW | O_NONBLOCK` / Windows `cap-std` bounded reads & `O_EXCL` `0o600` atomics
│   ├── io.rs                        # Native Arrow/Parquet/IPC IO & Hive partition pruning (zero `datafusion`)
│   ├── parquet_filter.rs            # Physical Parquet truncation filter (`date_col <= trunc_date`) for `tol=0.0` causality audits
│   ├── archive.rs                   # Versioned immutable event/batch archive
│   ├── store.rs                     # [FROZEN DEBT] In-memory backing store
│   ├── config.rs + config/          # TOML startup assembly: `{raw, parse, env, assemble}.rs`
│   └── sources.rs + sources/        # Uniform read-only adapters:
│       ├── {akshare, csv, parquet_layout, parquet_columnar, parquet_scan, clickhouse_batch}.rs
│       ├── clickhouse.rs + clickhouse/{spec, http}.rs
│       └── tushare.rs + tushare/    # Read-only Tushare lake & promoted active PIT/mining primitives:
│           ├── {hive, state, pit_contracts, pit_helpers, code_change, env_ext}.rs
│           ├── {backup_listings, legacy_industry, official_industry, research_index, universe_listing}.rs
│           ├── {daily_styles, daily_style_history}.rs
│           ├── source.rs + source/{catalog, reader}.rs
│           ├── security_code_history.rs + security_code_history/{types, loader}.rs
│           ├── mining_snapshot.rs + mining_snapshot/{types, builder}.rs
│           ├── pit_neutral_snapshots.rs + pit_neutral_snapshots/{types, loader}.rs
│           ├── style_inputs.rs + style_inputs/{types, loader}.rs
│           ├── factor_state.rs + factor_state/{types, resolve, daily}.rs
│           └── universe.rs + universe/{types, resolve, lake}.rs
├── panel.rs                         # [Domain 3] Declarative `DataSpec`, PIT alignment & aligned `(T × N)` panels
├── panel/
│   ├── core.rs + core/              # `{types, wire, version}.rs`
│   ├── dense.rs                     # Rayon-parallel ephemeral `Panel` builder
│   ├── dataspec.rs + dataspec/      # `{spec_types, dsl_parse, dsl, dsl_ops, dsl_ops_window, spec_joins, spec,
│   │                                #   table_types, table_arrow, table, assemble, memory_env}.rs`
│   └── align.rs + align/            # `{common, joins, joins_event, joins_dense, joins_ext, joins_futures,
│                                    #   joins_options, joins_intraday, pit_kernels, quarterly}.rs`
├── feed.rs                          # [Domain 4] Unified batch/streaming market feeds & price query surface
├── feed/
│   ├── stream.rs + stream/          # `{replay, sync}.rs`
│   ├── pool.rs + pool/              # `{columnar, store, query}.rs` (fail-closed `RwLock`)
│   └── prices.rs                    # `DataPool` supplying version-bound L0 `PriceView`
├── testkit.rs                       # `#[cfg(any(test, feature = "test-support"))]` fallible fixtures (zero prod `.expect()`)
└── tests.rs                         # Hermetic offline unit tests (`146` `--lib` + `60` integration tests in CI)
```

### Internal Acyclic Dependency Rules (`5 → 0` Tarjan SCC Cycles)

- **Core Domain DAG (`0` Cycles)**:
  - `schema` is a pure leaf depending only on L0 (`alfars-core`, `alfars-contracts`) — zero physical IO, zero Arrow/Parquet/HTTP/ClickHouse.
  - `storage` → `schema` (with `storage/fs_read.rs` as a pure FS leaf, `storage/sources/clickhouse/spec.rs` decoupling `storage` from `panel`, and `security_code_history/types.rs` decoupling `schema/types.rs` from `loader.rs`).
  - `panel` → `{storage, schema}` (`panel/align/common.rs` breaks the join star cycle; `panel/dataspec/table_types.rs` breaks `table ↔ table_arrow`; `spec_types.rs ← dsl_parse.rs ← dsl.rs / spec_joins.rs ← spec.rs` breaks the `dataspec` cycle).
  - `feed` → `{panel, storage, schema}`.
- **Dependency Profile (`21 cross-platform + 2 Windows prod / 1 dev`)**:
  - Dropped `dotenv` (`RUSTSEC-2021-0141` retired), `uuid`, `sha2` (→ L0a `Sha256Sink`), and dead/legacy dev-deps `approx`, `proptest`, `rand`, `lz4`, `zip` (sole dev-dep: `tempfile`).
  - Zero `datafusion`, zero `alfars-persistence`, zero `legacy/` modules.

## Hardening & Quality Guarantees (ADR-024 Complete)

- **All `8/8` Core Security, FS & Concurrency Defects + Track B Hardening Closed**:
  1. Eliminated POSIX-UB `dotenv::dotenv()` (`RUSTSEC-2021-0141`); `.env` lookups read strictly read-only via bounded `O_NOFOLLOW` `fs_read`.
  2. Capped ClickHouse HTTP response bodies (`256 MiB` streaming chunk cap, `64 KiB` error body cap, no redirects, explicit timeouts).
  3. Unified ClickHouse SQL identifier/table validation (`validate_ch_ident` / `validate_ch_table_ident`), redacted transport errors, removed per-source Tokio runtimes via shared `OnceLock` runtime + off-Tokio fallback in `ClickHouseBatchSource`, and enforced `DEFAULT_MAX_CLICKHOUSE_ROWS = 20_000_000`.
  4. Eliminated PID-only temp-file races across Hive, ClickHouse cache, Parquet/IPC IO, truncation filter, and `assemble` via `pid + AtomicU64` + `O_EXCL` (`0o600`) + `sync_all()` + RAII cleanup + atomic rename.
  5. Dropped direct `uuid` and `sha2` crate dependencies (migrated to `pid + AtomicU64` and L0a `Sha256Sink`).
  6. Routed config, state, CSV (`512 MiB`), cache, `.env`, and catalog reads through `O_NOFOLLOW | O_NONBLOCK` bounded `storage/fs_read.rs` (FIFO/symlink DoS proof).
  7. Deleted silent `RwLock` poison recovery (`read_infallible`/`write_infallible`) in `feed/pool.rs`; all lock reads/writes fail closed on poison, and `FetchLock` uses shared non-blocking `flock` without `O_TRUNC`.
  8. Converted `testkit.rs` to fallible `Result<_, DataError>` (zero prod `.expect()`, explicit env-gated real-lake fixtures) and bounded process-global `CATEGORY_INTERN` / `INSTRUMENT_SYMBOL_INTERN` (`1_000_000` cap).
- **21st / 21 Strict-Lint Ratchet & CI Coverage**:
  - Locked as the **21st / 21** (100% workspace) crate in `tools/policy.toml [strict_lint_ratchet]` under `#![forbid(unsafe_code)]`, with `0` `mod.rs`, `0` `#[path]`, `0` prod `pub use *`, `0` single-file subdirs, and `max_prod_loc = 1,421 <= 1,500`.
  - Hermetically enrolled in `Makefile` and `.github/workflows/ci.yml`: **`146` offline `--lib`** tests (`HOME=/nonexistent`) + **`60` integration tests** across `7` suites.
