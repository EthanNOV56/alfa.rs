# `alfars-data` Architecture

> Layer: **L1 Data-Plane (`alfars-data`)** · Governing ADR: [ADR-008](../../../decisions/ADR-008-l1-data-plane-decomposition.md)
> Scope: **Target architecture & boundaries only** — detailed API specs and algorithms are written separately after architecture lock.

## Purpose & Responsibility Boundaries

- **Owns**:
  - Pure data-plane schemas, canonical field catalogs, dataset/composite registries, ingestion quality gates, and trimmed instrument master metadata.
  - Read-only ingestion and schema normalization from external market data stores (Parquet/Hive lakes, Arrow IPC, CSV, ClickHouse, vendor read-only lake layouts).
  - Declarative columnar panel assembly (`DataSpec`), physical Parquet truncation filtering (`audit_truncation`), and **multi-table / cross-frequency PIT alignment** onto a primary `(symbol, date)` axis (`joins`, `pit_kernels`, `quarterly` Q1→D1 PIT projection).
  - Unified batch/streaming market feeds (`MarketFeed`), in-memory working pools (`Pool`), and versioned price queries (`DataPool` → `PriceView`), strictly governed by L0 `VisibilityCtx` and `MissingReason`.
- **Does NOT own (Explicit Non-Goals & Single-Owner Boundaries)**:
  - **Calendars & date arithmetic** → owned by L0a `alfars-core::time` (delete 0-caller `master::{CalendarService, Adjustment, Pit}` and consolidate duplicate date helpers).
  - **Disk caching, atomic file publication, or OS file locks** → owned by sibling L1 `alfars-persistence` (no new disk caches or OS FS dependencies in `alfars-data`; existing `dataspec` disk caches and `store.rs` are marked frozen debt).
  - **Expression DSL expansion, financial pricing solvers (`alfars-finmath`), or single-panel `1D→1W/1M/1Q` calendar resampling** → owned by L2 `alfars-expr` (`alfars-expr::calendar_resample`); existing Stage-1 `dataspec/dsl*` and `joins_deriv` pricing calls are frozen debt pending convergence into L2.
  - **Write-side data acquisition or lake migration** → owned by L4 `alfars-cli` (`tushare` fetcher + `migrate` moved out of L1).
  - **Research screening policies, A-share-specific corporate/announcement CSV parsers, or L2/L3 workflows** → quarantined in `legacy::{execution, research}` (`universe`, `share_scale`, `share_exchange`, `termination_notice`, `lob_replay`, `account_market`, `factor_*`, `daily_styles*`, `expr_corpus`, `mining_snapshot`, etc.).
  - **SQL query engines without active workload justification** → `datafusion` and `futures` are removed; native Arrow/Parquet Hive pruning serves L1 scans directly.

## Universal Two-Plane DataSource Separation

Every external data source follows the same physical split regardless of vendor or storage medium:

```text
[L4 alfars-cli · Write Side]                       [L1 alfars-data::storage · Read Side]
  tushare_fetch / migrate / future ingest  ──────▶   sources/{parquet, csv, clickhouse, tushare}
  (HTTP auth, rate-limit, retry, lz4/zip)            (Pure read-only parse, schema map, PIT validation)
```

*(The Tushare-specific `FetchLock`/`FetchState` coordination seam is used exclusively by `alfars-cli` and `legacy::research` — never by core L1 reads — so it stays scoped inside `legacy::research` rather than polluting core `storage/`.)*

## Crate & Module Topology (Rust 2024 Edition)

```text
crates/alfars-data/src/
├── lib.rs                           # `#![forbid(unsafe_code)]`, explicit exports (zero `pub use *`), zero redundant L0 re-exports
├── schema.rs                        # [Domain 1 · Leaf] Pure data-plane metadata, contracts & quality gates (zero IO)
├── schema/
│   └── {types, canonical, registry, gateway, master}.rs
│                                    #   (`master`: trimmed — 0-caller CalendarService/Adjustment/Pit deleted)
├── storage.rs                       # [Domain 2] Read-only physical columnar IO, truncation, uniform source adapters & config
├── storage/
│   ├── io.rs                        # Native Arrow/Parquet/IPC IO & Hive partition pruning (zero DataFusion)
│   ├── parquet_filter.rs            # Physical Parquet truncation filter (`date_col <= trunc_date`) for `tol=0.0` causality audits
│   ├── sources.rs                   # Uniform read-only `DataSource` adapters:
│   ├── sources/                     #   `parquet`, `csv`, `clickhouse` [converge dual CH], `tushare` (hive + source + pit_contracts + code_change_catalog)
│   │   └── {parquet, csv, clickhouse, tushare}.rs
│   ├── store.rs                     # [FROZEN DEBT] In-memory backing placeholder (converge onto `alfars-persistence`)
│   ├── archive.rs                   # Versioned immutable event/batch archive
│   └── config.rs                    # Pure data-plane TOML startup assembly (`AssembledDataEnv` core only)
├── panel.rs                         # [Domain 3] Declarative columnar assembly, PIT multi-table alignment & aligned `(T × N)` panels
├── panel/
│   ├── dataspec.rs                  # Declarative `DataSpec` AST, `DataTable`, assembly & in-memory env
│   ├── dataspec/                    #   - `spec`, `table`, `table_arrow`, `memory_env`
│   │   └── {spec, table, table_arrow, assemble, memory_env, dsl, dsl_parse, dsl_ops}.rs
│   │                                #   - `assemble` disk cache: [FROZEN DEBT → `alfars-persistence`]
│   │                                #   - `dsl*` (+ `alfars-finmath`): [FROZEN DEBT → L2 `alfars-expr`, no new ops]
│   ├── align.rs                     # Multi-table / cross-frequency PIT alignment onto primary `(symbol, date)` axis:
│   ├── align/                       #   - `joins*` (absorbing internal `pit_joins`), `quarterly` (Q1→D1 PIT projection)
│   │   └── {joins, joins_dense, joins_ext, joins_deriv, joins_intraday, pit_kernels, quarterly}.rs
│   │                                #   - `joins_deriv` (`alfars-finmath` IV/Delta): [FROZEN DEBT → L2 `alfars-expr`]
│   │                                #   - Single-panel `1D→1W/1M/1Q` resampling stays exclusively in L2 `alfars-expr::calendar_resample`
│   ├── core.rs                      # Canonical `Panel`, `PanelCore`, `PanelWire`, `PanelSpec`
│   └── dense.rs                     # Rayon-parallel in-memory ephemeral `Panel` builder
├── feed.rs                          # [Domain 4] Unified batch/streaming market feeds & price query surface
├── feed/
│   ├── stream.rs                    # `Feed`, `MarketFeed`, `FeedStream`, `SessionClock`-gated replay
│   ├── pool.rs                      # Compact columnar in-memory working `Pool` [converge with `prices::DataPool`]
│   └── prices.rs                    # `DataPool` supplying version-bound L0 `PriceView`
├── legacy.rs                        # [Quarantine] Policy-guarded sink; zero core back-edges; forbid new callers
├── legacy/
│   ├── execution.rs                 # `lob_replay`, `account_market`, `portfolio_pricing`, `execution_rules`, `lob_experiment`
│   └── research.rs                  # `expr_corpus` (CLI stripped), `factor_{inputs,state,coverage}`, `label_evidence`,
│                                    # `daily_styles*`, `pit_neutral_snapshots`, `oracle_export`, `mining_snapshot`,
│                                    # `local_mine_inputs`, `research_index`, `security_code_history`, `share_scale`,
│                                    # `universe`, `universe_listing`, `share_exchange`, `termination_notice`, `lake_lock`,
│                                    # `official_industry` (scraper stripped), `backup_listings`, `legacy_industry`
└── testkit.rs                       # `#[cfg(any(test, feature = "test-support"))]` shared fixtures
```

### Internal Acyclic Dependency Rules

- **Core Domain DAG**:
  - `schema` is a pure leaf depending only on L0 (`alfars-core`, `alfars-contracts`) — zero physical IO, zero Arrow/Parquet/HTTP/ClickHouse.
  - `storage` → `schema` (read-only physical IO and source parsers; zero `alfars-finmath`, zero `datafusion`).
  - `panel` → `{storage, schema}` (absorbs `pit_joins` as an internal kernel under `panel/align`; frozen `alfars-finmath` usage isolated strictly to `panel/dataspec/dsl_ops` and `panel/align/joins_deriv`).
  - `feed` → `{panel, storage, schema}`.
- **One-Way Legacy Isolation**:
  - `legacy` → Core domains only. No module in `{schema, storage, panel, feed}` may depend on `legacy`.
  - `tools/policy.toml` enforces crate-level allowlists separately on `alfars_data::legacy::execution` and `alfars_data::legacy::research`.

## Module Disposition Summary

| Category | Modules / Items | Action | Rationale |
|---|---|---|---|
| **Direct Delete** (0 external callers) | `named_mine_geometry`, `golden`, `expr_corpus::run_expr_corpus_export_cli`, `universe::acquire_shenwan_history` / `official_industry::acquire`, `master::{CalendarService, Adjustment, Pit}`, `DEBT-040` dead stubs, `parking_lot`, `datafusion` + `futures`, redundant L0 re-exports | Delete directly | Zero external callers or superseded by L0/native Arrow/Parquet; eliminates ghost compile-time, duplicate, and security debt immediately. |
| **Extract to L4 `alfars-cli`** | `tushare/{fetch, client, config, health, logging, table}`, `migrate` | Move to `alfars-cli` | Write-side acquisition/migration tools whose external consumer is `alfars-cli`; sheds `lz4`, `tracing-*`, `time`, `anyhow`, and migrate `zip`. |
| **Quarantine (`legacy::execution`)** | `lob_replay`, `account_market`, `portfolio_pricing`, `execution_rules`, `lob_experiment` | Quarantine + allowlist | Misplaced L2 execution/portfolio logic with active callers in `executor`/`lab`/`cli`; exit retires `alfars_contracts::legacy` + `rustix`/`cap-std`. |
| **Quarantine (`legacy::research`)** | `expr_corpus` (trimmed), `factor_{inputs,state,coverage}`, `label_evidence`, `daily_styles*`, `pit_neutral_snapshots`, `oracle_export`, `mining_snapshot`, `local_mine_inputs`, `research_index`, `security_code_history`, `share_scale`, `universe`, `universe_listing`, `share_exchange`, `termination_notice`, `lake_lock`, `official_industry` (read-only), `backup_listings`, `legacy_industry` | Quarantine + allowlist | Misplaced L2/L3 research, mining, A-share equity screening/announcement, and Tushare-lock surfaces with external callers; exit retires `alfars-persistence`, `calamine` (`RUSTSEC-2026-0628`), and production `tempfile`. |
| **Core L1 (4 Domains)** | `schema`, `storage`, `panel` (incl. `align` + internalized `pit_joins`), `feed` | Restructure into Rust 2024 DAG | Lean, read-only L1 Market Data-Plane with zero speculative modules and explicit frozen-debt markers. |

## Architectural Invariants

- **Causal Visibility Enforcement**: Every physical scan, PIT alignment, pool read, price query, and replay stream enforces L0 `VisibilityCtx` (`Research(cutoff)` / `PseudoProd(watermark)` / `Prod`) and explicit `MissingReason` without silent forward-fill across unavailable disclosure dates.
- **No Research Vocabulary or A-Share Hardcoding in Core**: Core L1 domains never reference ML splits (`Train`/`Validation`/`FinalHoldout`), equity-hardcoded filter tags (`"st"`, `"bse"`, `ShenwanLevel`), or A-share announcement CSV formats.
- **Zero Speculative Expansion & Frozen Debt Discipline**: No new features may be added to frozen debts (`dataspec/dsl*`, `joins_deriv` pricing, `dataspec` disk caches, `store.rs`, duplicate ClickHouse/Parquet/Pool paths).
- **Decomposed `AssembledDataEnv`**: `AssembledDataEnv` carries only core data-plane wiring; quarantined modules extend it exclusively through `legacy/`-scoped functions or extension traits.
- **Panic & Safety Discipline**: Crate root enforces `#![forbid(unsafe_code)]`; core domains reject silent error swallowing, panicking `.unwrap()`/`.expect()` in production paths, and unguarded lock-poison recovery.
