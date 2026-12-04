# Workspace Architecture

`alfa.rs` organizes the quantitative research and backtesting stack into a pure virtual **19-crate Cargo workspace** (`crates/*`) paired with a dedicated Python subproject (`py-alfars/`), following the physical separation documented in [ADR-005](decisions/ADR-005-virtual-workspace-and-py-alfars-layout.md).

## Layering (L0 → L4 Acyclic DAG)

Every workspace dependency strictly points downward (`L(n)` may depend only on `< L(n)`, plus the unidirectional L2 allocation pipeline). This constraint is verified mechanically by `tools/check_policy.py` against `tools/policy.toml`.

```mermaid
flowchart TB
    L4["L4 Surfaces<br/>alfars · alfars-py (PyO3/NumPy) · alfars-server (Axum) · alfars-cli"]
    L3["L3 Vertical Workflows & Governance<br/>alfars-lab (AlfarsLab · Epoch Guard · Pure-Rust PipelineRunner · Scheduler) · alfars-warehouse (Passive Registry) · alfars-distributed · alfars-audit · alfars-mine (optional GPU)"]
    L2A["L2 Compute & Models (Zero Audit Deps)<br/>alfars-expr (AST/DAG · Exact Kernels)<br/>alfars-strat (Linear WF · Hedge · LightGBM)<br/>alfars-diag (Lean Ex-Post Analytics)"]
    L2B["L2 Allocation & Execution Pipeline (Zero Audit Deps)<br/>alfars-risk → alfars-book (Clarabel · KKT · ERC) → alfars-portfolio → alfars-executor (T+1 · LOB · optional GPU)"]
    L1["L1 Physical IO & Data Primitives (2 Crates)<br/>alfars-data (Data-Plane: Arrow/Parquet/DataFusion/PIT Joins)<br/>alfars-persistence (Control-Plane: LZ4 Atomic Checkpoints · Zero DataFusion/Tokio)"]
    L0["L0 Foundation (Zero heavy deps)<br/>alfars-core (fs_util · Calendars/FieldArrival · DecisionFact · AccountSnapshot · CorporateActions · data_views · Contracts · Canonical Wire)"]

    L4 --> L3
    L3 --> L2A
    L3 --> L2B
    L2A --> L1
    L2B --> L1
    L1 --> L0
```

## Crate Responsibilities & Heavy-Dependency Isolation

Heavy native or compile-time-expensive dependencies are isolated to a single owning crate so incremental builds stay localized:

| Layer | Crate | Responsibilities | Isolated Heavy Deps |
|---|---|---|---|
| **L0** | `alfars-core` | OS atomic filesystem primitives (`fs_util`), trading calendars (`shanghai_trading_date`, `FieldArrival`, `VisibilityCtx`), canonical wire encoding, deterministic IDs/fingerprints, shared `matrix`/`signal`/`audit_ids`/`warehouse_ids`/`artifact_closure`/`DecisionFact`/`data_views` (`PriceView`)/`prices`/`corporate_actions`/`account_snapshot` contracts, memory/resource limits | None (pure Rust) |
| **L1** | `alfars-data` | **Data-Plane** market ingestion & streaming port: declarative `DataSpec`, Arrow/Parquet/DataFusion/ClickHouse vectorized scans, PIT as-of/fundamental joins, `pit_neutral_snapshots.rs`, `MarketFeed` / `FeedStream::drain_admitted`, universe masks (sole `datafusion` owner) | `arrow`, `parquet`, `datafusion` (exclusive), `reqwest` |
| **L1** | `alfars-persistence` | **Control-Plane** state durability (~8.6k LOC): atomic LZ4 checkpoints, content-addressed blobs, hash-chained WAL, GC (zero `datafusion`/`parquet`/`arrow`/`tokio`) | `lz4` |
| **L2** | `alfars-expr` | Expression parser, checked AST→DAG compiler, CSE, 35-limb exact summation, rolling/CS kernels | None |
| **L2** | `alfars-strat` | Walk-forward linear models, online Hedge experts, native GBDT integration | `lightgbm3` / C++ build |
| **L2** | `alfars-risk` | Ledoit-Wolf shrinkage covariance, WLS style neutralization (`style_neutral_risk.rs`), pre-trade risk bounds (pure value-returning `DecisionFact`, decoupled from `alfars-data`/`datafusion` via L0 `data_views`) | `nalgebra`, `ndarray` |
| **L2** | `alfars-book` | Single-sleeve book builder & constraint projection: conic QP/SOCP optimization (`benchmark_neutral_qp.rs`), exact dual-bisection KKT solver, ERC, L1 turnover penalty, pure value-returning relax ladder (zero `lightgbm3`, zero `alfars-data`/`datafusion` normal dep) | `clarabel`, `amd` |
| **L2** | `alfars-portfolio` | Multi-sleeve book aggregation, position alignment, capital conservation, `ParentTargetDelta` rebalance planning from L0 `TieredAccountSnapshot` (zero `alfars-data`/`alfars-executor` dep) | None |
| **L2** | `alfars-executor` | T+1 cash-equity account backtesting, matrix screening, LOB replay & matching | `cudarc` (optional `gpu`) |
| **L2** | `alfars-diag` | Lean ex-post analytics (~8.3k LOC; zero direct `alfars-persistence`): factor IC/Rank-IC, quantile spread, FDR multiple-testing control, attribution | `statrs` |
| **L3** | `alfars-audit` | Append-only decision and execution audit trails, compliance, governance rituals, post-trade recon (promoted from L1; zero `datafusion`/`tokio`) | None |
| **L3** | `alfars-warehouse` | Passive research artifact registry (`#![forbid(unsafe_code)]`, ~34.6k LOC): `WarehouseMode::{ResearchRw, ProductionRo}` isolation, signed `ArtifactClosure` promotion, lineage, W2 family/streamed stats, W3 audit replay, delegating state durability to L1 `alfars-persistence` (zero direct `datafusion`/`tokio`) | None (synchronous `parquet` leaf index) |
| **L3** | `alfars-mine` | GP and LLM-assisted expression mining with similarity deduplication (promoted from L2) | `reqwest`, `tokio`, `cudarc` (optional `gpu`) |
| **L3** | `alfars-lab` | `AlfarsLab` session orchestrator (`#![forbid(unsafe_code)]`), durable `cutoff` epoch guard, pure-Rust `PipelineRunner` (`pipeline_runner.rs`, 7.6k LOC), public factor catalog (zero direct `reqwest`/`tokio`/`zeroize`) | Coordinates L1–L3 |
| **L3** | `alfars-distributed` | Coordinator/worker HTTP dispatch, research-bundle execution, and cluster state (`#![forbid(unsafe_code)]`, ~22.7k LOC) | `reqwest`, `tokio`, `zeroize` |
| **L4** | `alfars` | Pure-Rust facade re-exporting workspace APIs (zero Python deps) | None |
| **L4** | `alfars-py` | Thin `PyO3` + `rust-numpy` extension compiled as `alfars._core` (`pipeline.rs` slimmed from 11.4k → ~5.9k LOC delegating GIL-free via `py.detach` to `alfars-lab::PipelineRunner`) | `pyo3`, `numpy` |
| **L4** | `alfars-server` | Lightweight HTTP factor-board server | `axum`, `tower-http` |
| **L4** | `alfars-cli` | Diagnostic, migration, and worker CLI binaries (zero-dependency arg parsing) | None |

## Physical File-IO Boundary (Control-Plane vs. Data-Plane)

Physical I/O is deliberately partitioned across layers by workload and dependency profile (see [ADR-006](decisions/ADR-006-orthogonal-primitives-and-vertical-workflows.md)):

- **L0 `alfars-core::fs_util`**: Sole OS-level atomic filesystem syscall primitives (`sync_directory`, `rename_no_replace`, Windows stable handles) with zero heavy dependencies.
- **L1 `alfars-persistence` (Control-Plane State Durability)**: Sole physical executor for internal state durability (atomic checkpoints, content-addressed blobs, hash-chained WAL, GC) with **zero** `datafusion`, `parquet`, `arrow`, or `tokio`.
- **L1 `alfars-data` (Data-Plane Columnar Market Scans)**: Sole physical executor for external read-only market-fact ingestion and vectorized Parquet/DataFusion/ClickHouse scans plus unified batch/stream semantics.
- **L3 `alfars-warehouse` (Registry Intent & Domain Cache)**: Passive research artifact registry supporting physically isolated `WarehouseMode::{ResearchRw, ProductionRo}` deployments and signed `ArtifactClosure` promotion, delegating authoritative state durability to L1 `alfars-persistence` and using synchronous `parquet` (`ParquetRecordBatchReaderBuilder` + `ProjectionMask`) for leaf indexing — zero direct `datafusion`/`tokio`, keeping `datafusion` 100% exclusive to L1 `alfars-data`.

## Python Surface Synchronization

The Python package (`alfars/`) is intentionally a thin declarative facade over `alfars._core`. Three files are kept strictly synchronized and checked in CI (`tests/test_lib_surface.py`):

1. `crates/alfars-py/src/lib.rs` (PyO3 module registration)
2. `py-alfars/alfars/__init__.py` (`__all__` public exports & declarative wrappers)
3. `py-alfars/alfars/__init__.pyi` (PEP 484 type stubs)

## Explicit Trade-Offs & Current Technical Debt

- **Compile-time vs. runtime separation**: Isolating `lightgbm3`, `clarabel`, `datafusion`, and `pyo3` into distinct crates keeps crate-scoped `cargo test -p <crate>` cycles fast, at the cost of explicit DTO translation across boundaries.
- **ADR-006 Phase 2 architecture rollout (Complete — `v0.5.0`) ([ADR-006](decisions/ADR-006-orthogonal-primitives-and-vertical-workflows.md))**: All five waves of ADR-006 Phase 2 are complete across the 19-crate workspace — `alfars-opt` → `alfars-book` rename; pure value-returning `DecisionFact`s in `alfars-risk`/`alfars-book`; promotion of `alfars-audit` (L1 → L3) and `alfars-mine` (L2 → L3); retirement of all 3 `DEBT` `unsafe` files (0 `DEBT` `unsafe`; 13 `#![forbid(unsafe_code)]` crates including `alfars-lab`, `alfars-warehouse`, and `alfars-distributed`); severance of `book → strat` (`lightgbm3`) and `expr → persistence`; decoupling of `{alfars-risk, alfars-book, alfars-portfolio}` from `alfars-data`/`datafusion` via L0 `data_views` (`PriceView`); extraction of passive L3 `alfars-warehouse` with `WarehouseMode::{ResearchRw, ProductionRo}` isolation + signed `ArtifactClosure` promotion + exclusive L1 `alfars-data` ownership of `datafusion`; sinking pure-Rust `PipelineRunner` from `alfars-py/src/pipeline.rs` (11.4k → ~5.9k LOC) into L3 `alfars-lab`; extraction of L3 `alfars-distributed` (~22.7k LOC, zero direct `reqwest`/`tokio`/`zeroize` in `alfars-lab`); disambiguation of `neutral.rs` across `data`/`risk`/`book`; and L0 `CorporateActionEvent`, `TieredAccountSnapshot` → `ParentTargetDelta`, and `FieldArrival` / `MarketFeed` streaming contracts. Ongoing engineering focus (tracked in [engineering-workflow.md](engineering-workflow.md)) now centers on expanding independent Python reference oracles, splitting remaining large modules (`alfars-lab/src/scheduler.rs`, `alfars-warehouse/src/storage.rs`), and profiling `DataSpec` panel-build latency.
- **Research-first scope**: Live brokerage order routing is intentionally out of scope. Execution fidelity targets offline research, pseudo-production bar/tick replay, and backtest-to-signal parity.
