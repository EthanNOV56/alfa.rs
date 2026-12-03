# Workspace Architecture

`alfa.rs` organizes the quantitative research and backtesting stack into a pure virtual **17-crate Cargo workspace** (`crates/*`) paired with a dedicated Python subproject (`py-alfars/`), following the physical separation documented in [ADR-005](decisions/ADR-005-virtual-workspace-and-py-alfars-layout.md).

## Layering (L0 → L4 Acyclic DAG)

Every workspace dependency strictly points downward (`L(n)` may depend only on `< L(n)`, plus the unidirectional L2 allocation pipeline). This constraint is verified mechanically by `tools/check_policy.py` against `tools/policy.toml`.

```mermaid
flowchart TB
    L4["L4 Surfaces<br/>alfars · alfars-py (PyO3/NumPy) · alfars-server (Axum) · alfars-cli"]
    L3["L3 Vertical Workflows & Governance<br/>alfars-lab (AlfarsLab · Epoch Guard · Pipeline · Scheduler) · alfars-audit · alfars-mine (optional GPU)"]
    L2A["L2 Compute & Models (Zero Audit Deps)<br/>alfars-expr (AST/DAG · Exact Kernels)<br/>alfars-strat (Linear WF · Hedge · LightGBM)<br/>alfars-diag"]
    L2B["L2 Allocation & Execution Pipeline (Zero Audit Deps)<br/>alfars-risk → alfars-book (Clarabel · KKT · ERC) → alfars-portfolio → alfars-executor (T+1 · LOB · optional GPU)"]
    L1["L1 Storage & Data (2 Crates)<br/>alfars-data (Arrow/Parquet/DataFusion/PIT Joins)<br/>alfars-persistence (LZ4 Atomic Checkpoints)"]
    L0["L0 Foundation (Zero heavy deps)<br/>alfars-core (Calendars · DecisionFact · data_views/PriceView · Matrix/Signal Contracts · Canonical Wire · Resource Caps)"]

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
| **L0** | `alfars-core` | Trading calendars (`shanghai_trading_date`), canonical wire encoding, deterministic IDs/fingerprints, shared `matrix`/`signal`/`audit_ids`/`DecisionFact`/`data_views` (`PriceView`)/`prices` contracts, memory/resource limits | None (pure Rust) |
| **L1** | `alfars-data` | Declarative `DataSpec`, Arrow/Parquet/DataFusion ingestion, PIT as-of/fundamental joins, universe masks | `arrow`, `parquet`, `datafusion`, `reqwest` |
| **L1** | `alfars-persistence` | Atomic LZ4 checkpoints, content-addressed cache keys, factor warehouse storage | `lz4`, `datafusion` |
| **L2** | `alfars-expr` | Expression parser, checked AST→DAG compiler, CSE, 35-limb exact summation, rolling/CS kernels | None |
| **L2** | `alfars-strat` | Walk-forward linear models, online Hedge experts, native GBDT integration | `lightgbm3` / C++ build |
| **L2** | `alfars-risk` | Ledoit-Wolf shrinkage covariance, WLS style neutralization, pre-trade risk bounds (pure value-returning `DecisionFact`, decoupled from `alfars-data`/`datafusion` via L0 `data_views`) | `nalgebra`, `ndarray` |
| **L2** | `alfars-book` | Single-sleeve book builder & constraint projection: conic QP/SOCP optimization, exact dual-bisection KKT solver, ERC, L1 turnover penalty, pure value-returning relax ladder (zero `lightgbm3`, zero `alfars-data`/`datafusion` normal dep) | `clarabel`, `amd` |
| **L2** | `alfars-portfolio` | Multi-sleeve book aggregation, position alignment, capital conservation (decoupled from `alfars-data`/`datafusion` via L0 `data_views`/`prices`) | None |
| **L2** | `alfars-executor` | T+1 cash-equity account backtesting, matrix screening, LOB replay & matching | `cudarc` (optional `gpu`) |
| **L2** | `alfars-diag` | Factor IC/Rank-IC, quantile spread, FDR multiple-testing control, attribution | `statrs` |
| **L3** | `alfars-audit` | Append-only decision and execution audit trails, compliance, governance rituals, post-trade recon (promoted from L1) | None |
| **L3** | `alfars-mine` | GP and LLM-assisted expression mining with similarity deduplication (promoted from L2) | `reqwest`, `tokio`, `cudarc` (optional `gpu`) |
| **L3** | `alfars-lab` | `AlfarsLab` session orchestrator (`#![forbid(unsafe_code)]`), durable `cutoff` epoch guard, `Pipeline` runner, public factor catalog | Coordinates L1–L3 |
| **L4** | `alfars` | Pure-Rust facade re-exporting workspace APIs (zero Python deps) | None |
| **L4** | `alfars-py` | `PyO3` + `rust-numpy` extension compiled as `alfars._core` | `pyo3`, `numpy` |
| **L4** | `alfars-server` | Lightweight HTTP factor-board server | `axum`, `tower-http` |
| **L4** | `alfars-cli` | Diagnostic, migration, and worker CLI binaries (zero-dependency arg parsing) | None |

## Python Surface Synchronization

The Python package (`alfars/`) is intentionally a thin declarative facade over `alfars._core`. Three files are kept strictly synchronized and checked in CI (`tests/test_lib_surface.py`):

1. `crates/alfars-py/src/lib.rs` (PyO3 module registration)
2. `py-alfars/alfars/__init__.py` (`__all__` public exports & declarative wrappers)
3. `py-alfars/alfars/__init__.pyi` (PEP 484 type stubs)

## Explicit Trade-Offs & Current Technical Debt

- **Compile-time vs. runtime separation**: Isolating `lightgbm3`, `clarabel`, `datafusion`, and `pyo3` into distinct crates keeps crate-scoped `cargo test -p <crate>` cycles fast, at the cost of explicit DTO translation across boundaries.
- **Large legacy files & Phase 2 target evolution ([ADR-006](decisions/ADR-006-orthogonal-primitives-and-vertical-workflows.md))**: ADR-006 Waves 1–2 have completed the `alfars-opt` → `alfars-book` rename, pure value-returning `DecisionFact`s in `alfars-risk`/`alfars-book`, promotion of `alfars-audit` (L1 → L3) and `alfars-mine` (L2 → L3), retirement of all 3 `DEBT` `unsafe` files (0 `DEBT` `unsafe`; 11 `#![forbid(unsafe_code)]` crates including `alfars-lab`), severance of `book → strat` (`lightgbm3`) and `expr → persistence`, and decoupling of `{alfars-risk, alfars-book, alfars-portfolio}` from `alfars-data`/`datafusion` at the normal-dependency level via L0 `data_views` (`PriceView`). Remaining Phase 2 waves (Waves 3–5) extract passive L3 `alfars-warehouse` (stripping `datafusion` from `alfars-persistence` and warehouse plumbing from `alfars-diag`), sink the `Pipeline` runtime from `alfars-py/src/pipeline.rs` into L3 `alfars-lab`, and extract optional `alfars-distributed`, as codified in [ADR-006](decisions/ADR-006-orthogonal-primitives-and-vertical-workflows.md) and tracked in [engineering-workflow.md](engineering-workflow.md).
- **Research-first scope**: Live brokerage order routing is intentionally out of scope. Execution fidelity targets offline research, pseudo-production bar/tick replay, and backtest-to-signal parity.
