# Workspace Architecture

`alfa.rs` organizes its quantitative research, optimization, and backtesting stack into a pure virtual **21-crate Cargo workspace** (`crates/*`) paired with a dedicated Python subproject (`py-alfars/`), following the physical separation documented in [ADR-005](../decisions/ADR-005-virtual-workspace-and-py-alfars-layout.md) and the L0 decomposition in [ADR-007](../decisions/ADR-007-l0-core-contracts-decomposition.md).

## Layering (L0 → L4 Acyclic DAG)

Every workspace dependency points strictly downward (`L(n)` may depend only on `< L(n)`, plus the unidirectional L2 allocation pipeline). Layer boundaries and heavy-dependency isolation are enforced mechanically by `tools/check_policy.py` against `tools/policy.toml`.

```mermaid
flowchart TB
    L4["L4 Surfaces<br/>alfars · alfars-py (PyO3/NumPy) · alfars-server (Axum) · alfars-cli"]
    L3["L3 Vertical Workflows & Governance<br/>alfars-lab · alfars-warehouse · alfars-distributed · alfars-audit · alfars-mine"]
    L2A["L2 Compute & Analytics<br/>alfars-expr · alfars-strat · alfars-diag"]
    L2B["L2 Allocation & Execution Pipeline<br/>alfars-risk → alfars-book → alfars-portfolio → alfars-executor"]
    L1["L1 Physical IO & Data Primitives<br/>alfars-data (Data-Plane) · alfars-persistence (Control-Plane)"]
    L0["L0 Foundation<br/>alfars-core (L0a: Calendars · Codec · IDs · Provenance) · alfars-contracts (L0b: Domain Contracts &amp; Views) · alfars-finmath (Scalar Math · Exclusive libm)"]

    L4 --> L3
    L3 --> L2A
    L3 --> L2B
    L2A --> L1
    L2B --> L1
    L1 --> L0
```

## Crate Responsibilities & Heavy-Dependency Isolation

Heavy native, solver, query-engine, and runtime dependencies are isolated to a single owning crate so incremental builds and crate-scoped test cycles stay localized:

| Layer | Crate | Architectural Role | Isolated Heavy Deps |
|---|---|---|---|
| **L0a** | `alfars-core` | Pure platform-agnostic primitives: trading calendars and PIT visibility semantics, canonical wire/JSON codecs, scalar/digest IDs, and runtime build provenance with zero OS or workspace deps. | None (pure Rust) |
| **L0b** | `alfars-contracts` | Pure cross-layer financial domain DTOs, strongly typed cross-domain IDs, object-safe read-only data-view traits, governance facts, and policy-quarantined legacy DTOs depending strictly on `alfars-core`. | None (pure Rust) |
| **L0** | `alfars-finmath` | Pure-Rust scalar financial mathematics solvers (distributions, BSM/Black-76/Bachelier options & IV, bond YTM/IRR, Tsiveriotis-Fernandes CB tree, Merton DD) with zero workspace deps. | `libm` (exclusive) |
| **L1** | `alfars-data` | Data-plane market ingestion, declarative panel queries, point-in-time joins, universe masking, and unified batch/streaming market feeds. | `arrow`, `parquet`, `datafusion` (exclusive), `reqwest` |
| **L1** | `alfars-persistence` | Control-plane state durability and OS-level atomic filesystem primitives providing atomic checkpoints, content-addressed blobs, hash-chained WAL, garbage collection, and cross-platform durable directory/file guards without columnar or async runtimes. | `windows-permissions` (exclusive), OS FS primitives |
| **L2** | `alfars-expr` | Expression parser, checked AST-to-DAG compiler, common subexpression elimination, exact superaccumulator summation, and rolling/cross-sectional kernels. | None |
| **L2** | `alfars-strat` | Walk-forward linear models, online expert aggregation, and native gradient-boosted decision tree training and inference. | `lightgbm3` (C++ build) |
| **L2** | `alfars-risk` | Shrinkage covariance estimation, weighted least-squares style neutralization, and pre-trade risk bounds decoupled from market-data engines via L0 views. | `nalgebra`, `ndarray` |
| **L2** | `alfars-book` | Single-sleeve portfolio construction via conic QP/SOCP optimization, exact KKT projection, equal risk contribution, and turnover-penalized constraint relaxation. | `clarabel`, `amd` |
| **L2** | `alfars-portfolio` | Multi-sleeve book aggregation, position alignment, capital conservation, and target-delta rebalance planning from tiered account snapshots. | None |
| **L2** | `alfars-executor` | T+1 cash-equity account backtesting, matrix signal screening, and limit-order-book replay and matching. | `cudarc` (optional `gpu`) |
| **L2** | `alfars-diag` | Lean ex-post factor and portfolio analytics covering IC/Rank-IC, quantile spreads, multiple-testing FDR control, and performance attribution. | `statrs` |
| **L3** | `alfars-audit` | Append-only decision and execution audit trails, compliance checks, governance workflows, and post-trade reconciliation. | None |
| **L3** | `alfars-warehouse` | Passive research artifact registry enforcing read-write research vs. read-only production isolation, signed closure promotion, and lineage tracking. | Synchronous `parquet` leaf index only |
| **L3** | `alfars-mine` | Genetic-programming and LLM-assisted expression mining with structural and behavioral similarity deduplication. | `reqwest`, `tokio`, `cudarc` (optional `gpu`) |
| **L3** | `alfars-lab` | Session orchestrator enforcing research epoch cutoffs, pure-Rust pipeline execution, task scheduling, and factor catalog coordination across L1–L3. | None (coordinates L1–L3) |
| **L3** | `alfars-distributed` | Coordinator and worker HTTP dispatch, research-bundle execution, and distributed cluster state management. | `reqwest`, `tokio`, `zeroize` |
| **L4** | `alfars` | Pure-Rust facade crate re-exporting workspace APIs with zero Python dependencies. | None |
| **L4** | `alfars-py` | Thin PyO3 and NumPy extension (`alfars._core`) delegating GIL-free pipeline and compute execution to Rust. | `pyo3`, `numpy` |
| **L4** | `alfars-server` | Lightweight HTTP server for inspecting factor boards and research artifacts. | `axum`, `tower-http` |
| **L4** | `alfars-cli` | Diagnostic, migration, and worker CLI binaries with zero-dependency argument parsing. | None |

## Physical File-IO Boundary (Control-Plane vs. Data-Plane)

Physical I/O is partitioned across layers by workload and dependency profile (see [ADR-006](../decisions/ADR-006-orthogonal-primitives-and-vertical-workflows.md)):

- **L0 (`alfars-core`)**: 100% platform-agnostic value primitives with **zero** OS or filesystem dependencies.
- **L1 `alfars-persistence` (Control-Plane State Durability & OS Atomic FS)**: Sole physical executor for internal state durability and OS-level atomic filesystem primitives (directory sync, non-replacing atomic rename, stable cross-platform file handles, atomic checkpoints, content-addressed blobs, hash-chained WAL, and garbage collection), keeping **zero** `alfars-data`, `datafusion`, `parquet`, `arrow`, or `tokio` dependencies (unidirectional `alfars-persistence ← alfars-data` enforced in `tools/policy.toml`).
- **L1 `alfars-data` (Data-Plane Columnar Market Scans)**: Sole physical executor for external read-only market-fact ingestion, vectorized columnar scans, point-in-time joins, and unified batch/streaming feed semantics — maintaining exclusive ownership of `datafusion`.
- **L3 `alfars-warehouse` (Passive Registry Intent & Domain Cache)**: Manages artifact registry metadata, physically isolated research vs. production modes, and signed closure promotion by delegating durable state to `alfars-persistence` and using lightweight synchronous Parquet leaf indexing with zero direct `datafusion` or `tokio`.

## Python Surface Synchronization

The Python package (`py-alfars/alfars/`) is a thin declarative facade over the native `alfars._core` extension. Three files are kept strictly synchronized and verified in CI (`tests/test_lib_surface.py`):

1. `crates/alfars-py/src/lib.rs` (PyO3 module registration)
2. `py-alfars/alfars/__init__.py` (public exports & declarative wrappers)
3. `py-alfars/alfars/__init__.pyi` (PEP 484 type stubs)

## Design Trade-Offs & Scope

- **Compile-time vs. runtime isolation**: Isolating heavy dependencies (`lightgbm3`, `clarabel`, `datafusion`, `pyo3`, `axum`) into dedicated crates keeps crate-scoped builds and `cargo test -p <crate>` cycles fast, at the cost of explicit contract translation across layer boundaries.
- **ADR-006 architectural baseline**: The workspace implements the orthogonal-primitives and vertical-workflows design in [ADR-006](../decisions/ADR-006-orthogonal-primitives-and-vertical-workflows.md), separating pure L0–L2 compute and allocation engines from L3 workflow orchestration, passive artifact warehousing, distributed dispatch, and governance. Ongoing subsystem refactoring and independent Python oracle coverage are tracked in [engineering-workflow.md](engineering-workflow.md).
- **Research-first scope**: Live brokerage order routing is intentionally out of scope; execution fidelity targets offline quantitative research, pseudo-production bar/tick replay, and backtest-to-signal parity.
