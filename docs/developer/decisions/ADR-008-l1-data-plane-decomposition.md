# ADR-008: First-Principles L1 Data-Plane Decomposition (`alfars-data`), Source/Ingest Split & Legacy Quarantine

Status: Accepted (Target Architecture — Ready for Stage 1 Execution; amends [ADR-001](ADR-001-layered-rust-workspace.md), [ADR-003](ADR-003-pit-ephemeral-panels-and-cutoff.md), [ADR-006](ADR-006-orthogonal-primitives-and-vertical-workflows.md), and [ADR-007](ADR-007-l0-core-contracts-decomposition.md))

## Problem

After [ADR-007](ADR-007-l0-core-contracts-decomposition.md) decomposed L0 into three strict, pure crates (`alfars-core`, `alfars-contracts`, `alfars-finmath`), L1 `alfars-data` remains the largest monolith in the workspace at **122,701 LOC across 82 source files** (58 top-level modules, 18 `pub use ...::*` glob re-exports in `lib.rs`). Auditing `alfars-data` against both first principles and existing capabilities across L0 (`alfars-core`), sibling L1 (`alfars-persistence`), and L2 (`alfars-expr`) exposes seven structural defects:

1. **Massive upward and downward layer inversion (~56k LOC, ~46% of crate)**:
   - **L2 Execution / Portfolio / LOB (~12.6k LOC)**: `lob_replay`, `account_market`, `portfolio_pricing`, `execution_rules`, and `lob_experiment` live in L1, keeping `alfars_contracts::legacy` (`portfolio_t4_dto`, `exec_decls`) and OS filesystem crates (`rustix`, `cap-std`, `cap-fs-ext`) alive in L0/L1 data code.
   - **L2/L3 Research, Risk-Style, A-Share Equity Screening & Test Harnesses (~33.5k LOC)**: `expr_corpus` (7.9k LOC — the **sole** file causing `alfars-data` to depend on `alfars-persistence` and production `tempfile`), `factor_inputs`, `factor_state`, `factor_coverage`, `daily_styles*`, `pit_neutral_snapshots`, `oracle_export`, `mining_snapshot` (`Train`/`Validation`/`FinalHoldout`), `local_mine_inputs`, `research_index`, `label_evidence`, `security_code_history`, `share_scale`, `universe` + `universe_listing` (hardcoded A-share `"st"`/`"bse"`/`"listed_lt:Ny"`/`ShenwanLevel` research screening over Tushare), `share_exchange`, `termination_notice`, `official_industry` (sole owner of `calamine` and its `RUSTSEC-2026-0628` ignore), `backup_listings`, and `legacy_industry`.
   - **L4 Vendor HTTP Scrapers & Migration CLIs (~10.1k LOC)**: `tushare/{fetch, client, config, health, logging, state, table}` and `migrate` bundle outbound HTTP rate-limit loops, log appenders, `.json.lz4` archival, and `.zip` migration inside a library crate linked by 13 downstream crates.
2. **God-object `AssembledDataEnv` accretion**: `impl AssembledDataEnv` is scattered across **14 separate files**, bolting vertical CR-xxx research, execution, mining, and corpus-export methods directly onto one handle.
3. **Conflating external data acquisition with read-only source parsing**: `tushare/` mixes write-side HTTP fetching/migration with read-side Hive/PIT Parquet parsing, while ClickHouse reading is duplicated across `sources.rs` (`clickhouse` crate + `tokio`) and `dataspec/clickhouse_source.rs` (`reqwest` HTTP).
4. **Duplicating existing workspace infrastructure across layers**:
   - **vs. L0 (`alfars-core::time`)**: `master.rs` carries 0-external-caller `CalendarService`/`Adjustment`/`Pit` stubs while `alfars-core::time::calendar` owns pre-indexed calendars; `dataspec/table.rs` duplicates `Date` epoch-day conversion utilities.
   - **vs. L1 (`alfars-persistence`)**: `dataspec/assemble.rs` (`write_cached_view_atomic`/`read_cached_view`) and `dataspec/clickhouse_source.rs` hand-roll separate content-addressed disk caches, while `store.rs` remains a placeholder store.
   - **vs. L2 (`alfars-expr` + `alfars-finmath`)**: `dataspec/dsl*` (2.9k LOC) implements a second expression lexer/parser/AST/45-op evaluator inside L1, and `dataspec/joins_deriv.rs` + `dsl_ops.rs` pull `alfars-finmath` into L1 to compute Black-Scholes IV, Delta, and bond yields during data joins — even though expression evaluation and financial modeling belong to L2 `alfars-expr`, and single-panel causal calendar resampling (`1W`/`1M`/`1Q`) already lives in `alfars-expr::calendar_resample`.
5. **Internal dual-engine duplication inside `alfars-data`**: Two parallel engines coexist with duplicated primitives — two ClickHouse clients (`sources.rs` vs `dataspec/clickhouse_source.rs`), two Parquet/Hive readers (`sources.rs` vs `dataspec/io.rs`), and two in-memory pools (`pool.rs::Pool` vs `prices.rs::DataPool`).
6. **Dead zero-caller surfaces, ghost heavy dependencies, and redundant L0 re-exports**:
   - `datafusion` + `futures` — the workspace's heaviest compile-time dependency — is used in literally **one** `#[allow(dead_code)]` method (`sources.rs::ParquetFileSource::hive_scan`), while `dataspec/io.rs` already implements native Arrow/Parquet Hive partition pruning.
   - `parking_lot` has **0 references** in `alfars-data`.
   - `named_mine_geometry.rs` (1,526 LOC), `golden.rs` (788 LOC), `expr_corpus::run_expr_corpus_export_cli`, `universe::acquire_shenwan_history` / `official_industry::acquire`, and `master::{CalendarService, Adjustment, Pit}` have **0 external callers**.
   - `alfars-data` re-exports L0 primitives (`InstrumentId`, `DataVersion`, `MissingReason`, `StorageHandle`, etc.), obscuring layer ownership.

## Decision

Decompose L1 `alfars-data` into a **lean, strictly read-only, asset-class-agnostic Market Data-Plane** with **zero speculative modules** and **explicit cross-layer capability boundaries** so we neither reinvent sibling/upper-layer infrastructure nor dress up existing dual-engine/DSL debt as clean core architecture:

1. **Universal Two-Plane DataSource Split (Ingest vs. Read-Only Source Adapter)**:
   - Every data source separates **write-side acquisition & migration** (moved directly out of L1 into L4 `alfars-cli`) from **read-side parsing & normalization** (uniform peer adapters under `alfars-data::storage::sources::{parquet, csv, clickhouse, tushare}`, with `code_change_catalog` inside `sources/tushare` where its Tushare schema belongs).
   - `FetchLock` / `FetchState` are NOT elevated into a core L1 primitive: core data-plane reads do not require them (only `alfars-cli` writers and `legacy::research` readers use them), so they stay scoped strictly to the `legacy::research` / CLI coordination seam until `legacy::research` exits.
2. **Drop `datafusion` + `futures` Immediately**:
   - Replace `ParquetFileSource::hive_scan` with native Arrow/Parquet Hive partition pruning and remove `datafusion` and `futures` from `alfars-data` and the workspace. Re-introduce DataFusion later only if true multi-table SQL query planning is justified.
3. **Strict 4-Domain Core (Zero Speculative `reference/` Shell, Zero Overlap with `alfars-expr::calendar_resample`)**:
   - Do **not** invent a speculative 4-submodule `reference/` layer with empty placeholders, and do **not** create a broad `resample/` framework that overlaps L2 `alfars-expr::calendar_resample`.
   - Organize actual core L1 code into **4 concrete, acyclic domains** (`schema` ← `storage` ← `panel` ← `feed`), with `panel/align` scoped strictly to **multi-table / cross-frequency PIT alignment onto the primary `(symbol, date)` axis** (`joins*` absorbing internal `pit_joins`, plus `quarterly` Q1→D1 PIT projection), while single-panel period resampling (`1D→1W/1M/1Q`) stays exclusively in L2 `alfars-expr::calendar_resample`.
4. **Honest Frozen-Debt Marking (No Disguising Remaining Duplications)**:
   - Remaining intra-L1 / Stage-1 debts that still have active external callers are explicitly marked **Frozen (No New Features / Scheduled Convergence)** rather than normalized as permanent L1 responsibilities:
     - **Frozen Debt #1 (`dataspec/dsl*` + `alfars-finmath` pricing in `joins_deriv`/`dsl_ops`)**: No new DSL operators or financial pricing models may be added to L1; new expression/pricing logic belongs exclusively in L2 `alfars-expr`.
     - **Frozen Debt #2 (Disk caches in `dataspec/assemble` & `dataspec/clickhouse_source` + placeholder `store.rs`)**: No new disk caching, atomic file publication, or file locking in `alfars-data`; all durability converges onto L1 `alfars-persistence`.
     - **Frozen Debt #3 (Internal dual-engine adapters)**: Dual ClickHouse (`sources.rs` vs `dataspec/clickhouse_source.rs`), dual Parquet (`sources.rs` vs `dataspec/io.rs`), and dual pools (`Pool` vs `DataPool`) are scheduled to converge to single implementations rather than growing in parallel.
5. **Honest Disposition Discipline**:
   - **Direct Delete (0 external callers)**: `named_mine_geometry.rs`, `golden.rs`, `expr_corpus::run_expr_corpus_export_cli`, `universe::acquire_shenwan_history` / `official_industry::acquire`, `master::{CalendarService, Adjustment, Pit}`, `DEBT-040` dead stubs, `parking_lot`, `datafusion` + `futures`, and redundant top-level L0 re-exports. Internalize `pit_joins` (0 external callers) into `panel/align/`.
   - **Move Out Now (L4 `alfars-cli`)**: Write-side ingest `tushare/{fetch, client, config, health, logging, table}` + `migrate.rs`.
   - **Policy-Guarded `legacy/` Quarantine**: All misplaced modules with active external callers — including A-share equity-specific `universe`, `universe_listing`, `share_scale`, `share_exchange`, and `termination_notice` — live under `alfars_data::legacy::{execution, research}` with per-crate allowlists in `tools/policy.toml` and zero core→legacy back-edges.

### Cross-Layer Capability Ownership (Preventing Future Overlap)

| Capability | Single Authoritative Owner | Explicitly Forbidden in `alfars-data` |
|---|---|---|
| Calendars, civil/trading date math, timezones, `VisibilityCtx` | **L0a `alfars-core::time`** | Re-implementing `CalendarService` or duplicate date-conversion tables |
| Cross-layer financial DTOs & read-only views | **L0b `alfars-contracts`** | Re-exporting L0 types from crate root or hosting L2 execution DTOs |
| Scalar financial pricing (IV, Greeks, YTM, CB, Merton) | **L0 `alfars-finmath`** (invoked by **L2 `alfars-expr`**) | Adding new pricing models/ops into L1 `dataspec` (existing calls frozen) |
| Disk caching, atomic writes, WAL, OS locks (`rustix`/`cap-std`) | **L1 `alfars-persistence`** | Adding new disk caches, atomic rename code, or OS FS deps in `alfars-data` |
| Read-only market IO, source parsing, PIT multi-table/cross-freq alignment, `(T × N)` panels, feeds | **L1 `alfars-data`** | Write-side vendor HTTP scrapers, lake migration, L2 execution/pricing, L3 research screening |
| Expression DSL, rolling/CS operators, single-panel `1D→1W/1M/1Q` resampling | **L2 `alfars-expr`** | Expanding `dataspec/dsl` or duplicating `calendar_resample` |
| Named research universes (e.g. CSI300 ex-ST/BSE) & multi-stage orchestration | **L3 `alfars-lab`** | Hardcoding equity filter strings (`"st"`, `"bse"`, `ShenwanLevel`) in L1 |
| Vendor API fetchers, rate-limit loops, raw `.lz4` archival, lake migration | **L4 `alfars-cli`** | Bundling CLI scrapers/migrators into L1 library crates |

### Target Topology

```mermaid
flowchart TB
    subgraph CLI["L4 · alfars-cli (Write-Side Ingest &amp; Lake Migration)"]
        ingest["ingest/{tushare_fetch, migrate}<br/>Auth · Rate-Limit · Archival · Migration<br/>(Owns lz4 · tracing-* · time · zip · anyhow)"]
    end

    subgraph CORE["L1 Core · alfars-data (4 Concrete Read-Only Domains · Zero DataFusion · Zero mod.rs)"]
        schema["1. schema/<br/>types · canonical · registry · gateway · master (trimmed)<br/>(Pure metadata, contracts &amp; quality gate · Zero IO)"]
        storage["2. storage/<br/>io (Native Arrow/Parquet/Hive) · parquet_filter<br/>sources/{parquet, csv, clickhouse, tushare (+code_change)}<br/>store* · archive · config (core wiring only)"]
        panel["3. panel/<br/>dataspec (spec/table/assemble*/memory_env · dsl* FROZEN)<br/>align (joins + internalized pit_joins + quarterly PIT projection · deriv* FROZEN)<br/>core (Panel/PanelCore/PanelWire) · dense"]
        feed["4. feed/<br/>stream (Feed/MarketFeed) · pool · prices (DataPool/PriceView)"]

        storage --> schema
        panel --> storage
        feed --> storage
        feed --> panel
    end

    subgraph LEGACY["alfars-data::legacy/ (Policy-Quarantined · Forbid New Callers · Zero Core Back-Edges)"]
        leg_exec["legacy/execution/ (~12.6k LOC)<br/>lob_replay · account_market · portfolio_pricing · execution_rules · lob_experiment<br/>Exit → L2 executor/portfolio (retires contracts::legacy + rustix/cap-std/zip)"]
        leg_res["legacy/research/ (~36.7k LOC)<br/>expr_corpus (CLI stripped) · factor_{inputs,state,coverage} · label_evidence<br/>daily_styles* · pit_neutral_snapshots · oracle_export · mining_snapshot<br/>local_mine_inputs · research_index · security_code_history · share_scale<br/>universe · universe_listing · share_exchange · termination_notice · lake_lock<br/>official_industry (scraper stripped) · backup_listings · legacy_industry<br/>Exit → L2 risk/book/expr/diag &amp; L3 lab/mine/distributed (retires persistence/calamine)"]
    end

    CLI -->|Lake writes| storage
    LEGACY --> CORE
```

*(Items marked `*` in Core are explicitly documented Frozen Debts scheduled for convergence onto `alfars-persistence` / `alfars-expr` / single-adapter unification — never expanded.)*

### Non-Negotiable Structural Invariants

1. **Strict Acyclic 4-Domain Core**: `schema` ← `storage` ← `panel` ← `feed`. No core domain may import `crate::legacy::*`, and all submodules adopt Rust 2024 layout (`foo.rs` + `foo/*.rs`, zero `mod.rs`) with explicit exports (zero `pub use ...::*` globs in `lib.rs`).
2. **Zero Speculative Modules**: Every module in `alfars-data` maps to concrete existing functionality; no empty placeholder domains (`reference/membership`, etc.) are created ahead of real consumers.
3. **Symmetric Source/Ingest Boundary**: `alfars-data` is strictly read-only; outbound vendor scrapers, rate-limited fetchers, and lake migrators live in `alfars-cli`.
4. **Asset-Agnostic Core Semantics**: Core L1 domains contain zero research-selection vocabulary (`"st"`, `"bse"`, `ShenwanLevel`, `Train/Validation/FinalHoldout`) and zero A-share-specific CSV announcement parsers (`share_exchange`, `termination_notice` quarantined in `legacy::research` alongside `universe` and `share_scale`).
5. **End of the `AssembledDataEnv` God-Object**: `AssembledDataEnv` defines only core data-plane wiring inside `storage/config`; quarantined vertical methods live strictly inside `legacy/` as standalone functions or extension traits.
6. **Mechanical Legacy Quarantine**: `tools/policy.toml` enforces per-crate allowlists on `alfars_data::legacy::execution` and `alfars_data::legacy::research` (mirroring `alfars_contracts::legacy`).

## Alternatives Rejected

- **Creating a 5th `reference/{identity, lifecycle, membership, events}` domain now**: Would fabricate empty/thin shells (especially `membership`) and pull A-share-specific CSV parsers (`share_exchange`, `termination_notice`) into core — classic scope expansion.
- **Building a broad `panel/resample/` framework in L1**: Overlaps L2 `alfars-expr::calendar_resample` (`1W`/`1M`/`1Q`). Scoping L1 strictly to `panel/align` (multi-table/cross-frequency PIT alignment onto the primary axis) preserves a sharp L1/L2 boundary.
- **Promoting `FetchLock` / `FetchState` into a core `storage/lake_lock` primitive**: Core data-plane reads do not use `FetchLock`; only `legacy::research` and `alfars-cli` do. Keeping it in `legacy::research` (shared with `alfars-cli`) prevents leaking Tushare lock conventions into L1 core.
- **Keeping `tushare` fetcher & `migrate` inside `alfars-data::legacy::ingest`**: Delays shedding ~9.6k LOC and 6 CLI-only dependencies (`lz4`, `tracing-appender`, `tracing-subscriber`, `time`, `zip`, `anyhow`).
- **Retaining `datafusion` for a single `#[allow(dead_code)]` Hive scan**: Imposes the workspace's heaviest compile-time dependency for functionality already proven natively with Arrow/Parquet in `dataspec/io.rs`.

## Consequences

- **Benefits**:
  - Immediately eliminates `datafusion`, `futures`, `parking_lot`, `lz4`, `tracing-appender`, `tracing-subscriber`, `time`, and `anyhow` from `alfars-data` (and removes `datafusion` from the entire workspace build).
  - Separates ~49.3k LOC of misplaced L2/L3/A-share-specific code behind policy-enforced quarantine walls with explicit dependency-retirement milestones (`contracts::legacy`, `rustix`, `cap-std`, `alfars-persistence`, `calamine`).
  - Exposes and freezes internal L1 duplications (`dsl`/`finmath`, disk caches, dual ClickHouse/Parquet/Pool) instead of hiding them under a "clean" label.
  - Zero scope creep: no speculative new abstractions or overlapping frameworks.
- **Trade-offs & Staged Execution**:
  - `alfars-cli` absorbs write-side ingest/migration dependencies (`lz4`, `tracing-*`, `time`, `zip`, `anyhow`), confining them strictly to L4 CLI binaries.
  - Executed incrementally so every stage keeps `make check` and `make test` green:
    1. **Stage 0 (Architecture Lock — Completed)**: Finalized ADR-008 and `docs/developer/architecture/modules/l1/{README, alfars-data}.md`.
    2. **Stage 1 (Prune, Extract Ingest & Quarantine)**:
       - **1a**: Delete zero-caller dead code (`named_mine_geometry`, `golden`, `run_expr_corpus_export_cli`, `acquire_shenwan_history` / `official_industry::acquire`, `master::{CalendarService, Adjustment, Pit}`, `DEBT-040` stubs, `parking_lot`), replace `ParquetFileSource::hive_scan` with native Arrow/Parquet, and remove `datafusion` + `futures`.
       - **1b**: Move write-side ingest (`tushare/{fetch, client, config, health, logging, table}` + `migrate`) into `alfars-cli`, leaving `lake_lock` (`FetchLock`/`FetchState`) scoped to `legacy::research` for CLI/legacy coordination.
       - **1c**: Quarantine misplaced external-caller modules into `legacy/{execution, research}`, enable `tools/policy.toml` allowlists, and direct-cut downstream crates off redundant L0 re-exports.
    3. **Stage 2 (Core 4-Domain Restructure)**: Reorganize core into Rust 2024 zero-`mod.rs` domains (`schema`, `storage`, `panel` with `align`, `feed`), unify source adapters under `storage/sources/`, internalize `pit_joins`, eliminate all 18 `pub use ...::*` globs in `lib.rs`, and strip `reqwest` from `termination_notice`.
    4. **Stage 3 (Boundary Hardening & Convergence)**: Decouple `AssembledDataEnv` from legacy extension methods, consolidate duplicate date helpers onto `alfars-core::time`, tighten core lint/panic posture, and verify full workspace `make check` + `make test`.
