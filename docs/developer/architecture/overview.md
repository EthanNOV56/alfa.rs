# Workspace Architecture

`alfa.rs` organizes its quantitative research, optimization, and backtesting stack into a pure virtual **21-crate Cargo workspace** (`crates/*`) paired with a dedicated Python subproject (`py-alfars/`), following the physical separation documented in [ADR-005](../decisions/ADR-005-virtual-workspace-and-py-alfars-layout.md), the L0 decomposition in [ADR-007](../decisions/ADR-007-l0-core-contracts-decomposition.md), the L1 data-plane decomposition in [ADR-008](../decisions/ADR-008-l1-data-plane-decomposition.md), the L1 control-plane persistence decomposition in [ADR-009](../decisions/ADR-009-l1-control-plane-persistence-decomposition.md), the L2 pure-compute expression plane decomposition in [ADR-010](../decisions/ADR-010-l2-pure-compute-expression-plane-decomposition.md), and the L2 pure-compute alpha modeling plane decomposition in [ADR-011](../decisions/ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md) (Implemented, Stages 1–3 Complete).

## Three-Plane Separation Principle (Business · Execution · Physical)

Every requirement in `alfa.rs` is decomposed strictly along **three orthogonal planes** before assigning code to a crate. **Pipeline execution order never determines architectural layer ownership**: a workflow step that runs early (e.g., disk caching, universe screening, or computing Black-Scholes IV) is still split across planes and orchestrated from above rather than sunk into L1.

| Plane | Question Answered | Workspace Layers | Strict Rule (Owns vs. Forbidden) |
|---|---|---|---|
| **Business / Intent Plane** | *What policy, workflow, or product rule applies?* | **L3** (`lab`, `warehouse`, `audit`, `mine`, `distributed`) & **L4** (`py`, `cli`, `server`, `alfars`) | Owns research epochs/cutoffs, named universe policies (e.g., equity screening presets), multi-stage orchestration, caching/promotion policies, compliance rules, and CLI/HTTP/Python entry points. **Forbidden**: embedding low-level Parquet/OS file mechanics or duplicating pure math/compute kernels. |
| **Execution / Compute Plane** | *How is a deterministic transformation or model computed?* | **L2** (`expr`, `strat`, `risk`, `book`, `portfolio`, `executor`, `diag`) & **L0** (`core`, `contracts`, `finmath`) | Owns pure, deterministic, I/O-free computation and contracts: time/visibility semantics, domain DTOs, scalar pricing (`finmath`), expression DAGs & calendar resampling (`expr`), ML (`strat`), risk/QP/allocation (`risk`→`book`→`portfolio`), simulation (`executor`), and diagnostics (`diag`). **Forbidden**: raw disk/network I/O, OS locks, vendor lake layouts, or research-session state. |
| **Physical Plane** | *Where and how do bytes, files, streams, and OS resources move?* | **L1** (`alfars-data` Data-Plane · `alfars-persistence` Control-Plane) & write-side external ingest tools in **L4 `alfars-cli`** | Owns physical storage formats, read-only market source parsing, PIT multi-table alignment, market feeds (`alfars-data`), and container-format-agnostic OS secure FS / exclusive byte-level `lz4` compression / atomic publication, locks & stale-temp cleanup / SHA-256 CAS blobs + physical sweep / atomic checkpoints / hash-chained WAL (`alfars-persistence`). **Forbidden**: research screening vocabularies, ML split semantics, GC retention policies in L1, L2 pricing/optimization/execution engines, or ad-hoc cross-plane duplication. |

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
| **L1** | `alfars-data` | Read-only 4-domain data-plane (`schema` ← `storage` ← `panel` ← `feed`, zero `mod.rs`, zero `pub use *`): native Arrow/Parquet Hive scans, declarative `DataSpec` panels, multi-table PIT alignment, unified batch/streaming market feeds, and policy-quarantined `legacy/{execution, research}` via explicit `Legacy*Ext` traits (zero `datafusion`, zero `alfars-persistence`, zero inherent legacy impls). | `arrow`, `parquet`, `reqwest` |
| **L1** | `alfars-persistence` | Domain-neutral, container-format-agnostic control-plane state durability, OS atomic FS & byte-compression primitives (`error` ← `{fs, compress}` ← `atomic` ← `{blob, checkpoint, wal}` + policy-quarantined `legacy/`, per [ADR-009](../decisions/ADR-009-l1-control-plane-persistence-decomposition.md)): Unix/Windows secure FS & credential/scratch sandboxes, exclusive `lz4` block/bounded-decompress/streaming primitives, atomic publication/locks & stale-temp cleanup, immutable SHA-256 CAS blobs + physical sweep, memory-budgeted atomic checkpoints, and append-only hash-chained WAL (strictly L0a `alfars-core`; zero `alfars-contracts`, `arrow`, `parquet`, `tokio`, `zip`, `crc32fast`, `flate2`, or `alfars-data`). | `lz4` (exclusive), `windows-permissions` (exclusive), locked `rustix` & `winsafe` OS FS ownership |
| **L2** | `alfars-expr` | Pure-compute, `#![forbid(unsafe_code)]`, acyclic Rust 2024 expression plane (`error` ← `{numerics, ast}` ← `operator` ← `checked` ← `parser` / `kernels` ← `eval` + policy-quarantined `legacy/{factor_warehouse, registry, qcut}`, implemented in [ADR-010](../decisions/ADR-010-l2-pure-compute-expression-plane-decomposition.md)): checked AST-to-DAG compiler, CSE, registry-driven warmup inference, AST label-mode guard, 35-limb exact/106-bit DD/QR numerical engines, unified rolling & stateless CS row kernels, exact `u128` `cs_qcut`/`cs_qbucket`, and single-panel calendar resampling (zero disk/Parquet/persistence I/O, zero `alfars_data::legacy::*` in core; see [`modules/l2/alfars-expr.md`](modules/l2/alfars-expr.md)). | None (pure Rust) |
| **L2** | `alfars-strat` | Pure-compute, zero-L1-dependency, I/O-free alpha modeling plane (`error` ← `{schedule, preprocess, lgbm::params}`; `preprocess` ← `{synthesis, linear, online}`; `lgbm::params` ← `lgbm::ffi` ← `lgbm::booster` + policy-quarantined `legacy::factor_warehouse`, implemented in [ADR-011](../decisions/ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md)): purged walk-forward linear models, strictly causal online experts, stateless blending, isolated native LightGBM C-API (`lgbm/ffi.rs` sole audited `unsafe` file), and 7/7 strict lint ratchet (see [`modules/l2/alfars-strat.md`](modules/l2/alfars-strat.md)). | `lightgbm3`, `lightgbm3-sys` (C++ build) |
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
| **L4** | `alfars-cli` | Write-side vendor data acquisition (`fetch-tushare`), Hive lake migration (`migrate_lake`), diagnostic, and cluster worker/coordinator CLI binaries (`#![forbid(unsafe_code)]` shared `ingest` lib). | `tracing-appender`, `time`, `zip` |

## Single Authoritative Capability Ownership & Negative Boundaries

To prevent cross-layer duplication and scope creep, every recurring capability has **exactly one authoritative owner** across the workspace (complementing heavy-dependency isolation in `tools/policy.toml`):

| Capability | Plane | Single Authoritative Owner | Explicitly Forbidden Elsewhere |
|---|---|---|---|
| Calendars, civil/trading date math, timezones, `VisibilityCtx` | Execution (L0a) | `alfars-core::time` | Re-implementing calendar indices or duplicate epoch-day converters in L1–L4 |
| Cross-layer financial DTOs & read-only views | Execution (L0b) | `alfars-contracts` | Re-exporting L0 types through L1 roots or hosting business algorithms in L0b |
| Scalar financial pricing (IV, Greeks, YTM, CB, Merton) | Execution (L0 / L2) | `alfars-finmath` (invoked by `alfars-expr` / L2) | Adding new pricing models into L1 `alfars-data` (existing Stage-1 calls frozen under ADR-008) |
| OS atomic FS, byte-level `lz4` compression (`compress`), process file locks, atomic publication & stale-temp cleanup, SHA-256 CAS blobs + physical sweep, atomic checkpoints, hash-chained WAL | Physical Control-Plane (L1) | `alfars-persistence` ([ADR-009](../decisions/ADR-009-l1-control-plane-persistence-decomposition.md)) | Hand-rolling atomic writes/temp cleanup, leaking `rustix`/`winsafe` OS FS I/O or direct `lz4` deps into L2/L3/L4 crates, or pulling container formats (`zip`/`flate2`/`parquet`) into `alfars-persistence` |
| Read-only market I/O, source parsing, PIT multi-table/cross-freq alignment, `(T × N)` panels, feeds | Physical Data-Plane (L1) | `alfars-data` | Bundling write-side vendor scrapers, lake migration, L2 execution/pricing, or L3 screening rules in `alfars-data` |
| Expression DSL, AST warmup/source rendering, rolling & stateless CS row kernels, single-panel `1D→1W/1M/1Q` calendar resampling | Execution (L2) | `alfars-expr` ([ADR-010](../decisions/ADR-010-l2-pure-compute-expression-plane-decomposition.md), [`modules/l2/alfars-expr.md`](modules/l2/alfars-expr.md)) | Expanding a parallel expression DSL or duplicating `calendar_resample` in L1; duplicating CS row transforms/warmup/AST printing in L2/L3; embedding portfolio weight formation, L3 factor-warehouse governance, or disk/Parquet I/O in core `alfars-expr` |
| Alpha modeling, walk-forward/live-refit scheduling, purged forward-return target construction, linear/online-expert/GBDT training & live scoring | Execution (L2) | `alfars-strat` ([ADR-011](../decisions/ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md), [`modules/l2/alfars-strat.md`](modules/l2/alfars-strat.md)) | Duplicating walk-forward schedulers, live row scoring/blending, or LightGBM param resolvers in L3 `alfars-lab`; leaking `lightgbm3`/`lightgbm3-sys` outside `alfars-strat`; embedding disk I/O, `alfars-persistence`, or L1 `alfars-data` storage coupling in `alfars-strat` |
| Risk estimation, QP construction, multi-sleeve allocation, T+1/LOB execution simulation | Execution (L2) | `alfars-risk` → `alfars-book` → `alfars-portfolio` → `alfars-executor` | Hosting LOB replay, account rules, style projections, or portfolio pricing in L1 `alfars-data` |
| Named research universes, cutoff enforcement, multi-stage orchestration & cache/promotion policies | Business / Intent (L3) | `alfars-lab` & `alfars-warehouse` | Hardcoding equity filter strings (`"st"`, `"bse"`, `ShenwanLevel`) or ML splits (`Train/Val/Holdout`) in L1 |
| Write-side external vendor fetching, rate-limiting, raw archival & lake migration | Physical Write Tooling (L4) | `alfars-cli` ([ADR-008](../decisions/ADR-008-l1-data-plane-decomposition.md)) | Coupling outbound vendor scrapers or migration CLIs into L1 library crates |

## Physical File-IO Boundary (Control-Plane vs. Data-Plane)

Physical I/O is partitioned across layers by workload and dependency profile (see [ADR-006](../decisions/ADR-006-orthogonal-primitives-and-vertical-workflows.md)):

- **L0 (`alfars-core`)**: 100% platform-agnostic value primitives with **zero** OS or filesystem dependencies.
- **L1 `alfars-persistence` (Control-Plane State Durability, OS Atomic FS & Byte Compression)**: Sole physical executor for internal state durability, byte-level `lz4` compression, and OS-level atomic filesystem primitives (`error` ← `{fs, compress}` ← `atomic` ← `{blob, checkpoint, wal}`, plus policy-quarantined `legacy/`, implemented in [ADR-009](../decisions/ADR-009-l1-control-plane-persistence-decomposition.md)), consolidating workspace `lz4`, `rustix`, `winsafe`, and `windows-permissions` primitives, atomic file/directory publication, exclusive process file locks, crash-residual stale-temp cleanup, immutable SHA-256 CAS blobs + physical sweep, memory-budgeted atomic checkpoints, and append-only hash-chained WAL — strictly container-format agnostic and depending solely on L0a `alfars-core` with **zero** `alfars-contracts`, `alfars-data`, `parquet`, `arrow`, `tokio`, `zip`, `crc32fast`, or `flate2` dependencies (bidirectionally independent L1 sibling of `alfars-data`).
- **L1 `alfars-data` (Data-Plane Columnar Market Scans)**: Sole physical executor for external read-only market-fact ingestion across four Rust 2024 domains (`schema`, `storage`, `panel`, `feed`), providing native Arrow/Parquet vectorized columnar scans, physical Parquet truncation filtering, multi-table point-in-time alignment, and unified batch/streaming feed semantics — zero `datafusion`, bidirectionally isolated from sibling `alfars-persistence`, and mechanically quarantined from `legacy/{execution, research}` (which extend core types strictly through explicit `Legacy*Ext` traits). Write-side external vendor ingestion and lake migration live separately in **L4 `alfars-cli`**.
- **L3 `alfars-warehouse` (Passive Registry Intent & Domain Cache)**: Manages artifact registry metadata, physically isolated research vs. production modes, and signed closure promotion by delegating durable state to `alfars-persistence` and using lightweight synchronous Parquet leaf indexing with zero direct `tokio`.

## Python Surface Synchronization

The Python package (`py-alfars/alfars/`) is a thin declarative facade over the native `alfars._core` extension. Three files are kept strictly synchronized and verified in CI (`tests/test_lib_surface.py`):

1. `crates/alfars-py/src/lib.rs` (PyO3 module registration)
2. `py-alfars/alfars/__init__.py` (public exports & declarative wrappers)
3. `py-alfars/alfars/__init__.pyi` (PEP 484 type stubs)

## Design Trade-Offs & Scope

- **Compile-time vs. runtime isolation**: Isolating heavy dependencies (`lightgbm3`, `lightgbm3-sys`, `clarabel`, `pyo3`, `axum`) into dedicated crates keeps crate-scoped builds and `cargo test -p <crate>` cycles fast, at the cost of explicit contract translation across layer boundaries.
- **ADR-006 through ADR-011 architectural baseline**: The workspace implements orthogonal primitives and vertical workflows ([ADR-006](../decisions/ADR-006-orthogonal-primitives-and-vertical-workflows.md)), the 3-crate strict L0 foundation ([ADR-007](../decisions/ADR-007-l0-core-contracts-decomposition.md)), the 4-domain read-only L1 data-plane split with write-side L4 ingest and policy-quarantined legacy boundaries ([ADR-008](../decisions/ADR-008-l1-data-plane-decomposition.md)), the L1 control-plane persistence decomposition (`error` ← `{fs, compress}` ← `atomic` ← `{blob, checkpoint, wal}`, exclusive `lz4`, OS FS convergence, physical stale-temp/CAS sweep wired to L3 `alfars-warehouse`, and hash-chained WAL wired to L3 `alfars-audit`; [ADR-009](../decisions/ADR-009-l1-control-plane-persistence-decomposition.md), Stages 1–4 complete), the L2 pure-compute expression plane decomposition (`alfars-expr`, [ADR-010](../decisions/ADR-010-l2-pure-compute-expression-plane-decomposition.md), Stages 1–3 complete: acyclic Rust 2024 DAG, `#![forbid(unsafe_code)]`, 7/7 strict lint ratchet, 4 cross-workspace primitive absorptions, 23 duplicate kernel pairs collapsed, zero disk/persistence I/O, policy-quarantined `legacy/`, and full offline `--lib` + `expr_operator_expansion` CI coverage), and the L2 pure-compute alpha modeling plane decomposition (`alfars-strat`, [ADR-011](../decisions/ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md), Stages 1–3 complete: acyclic 7-domain Rust 2024 DAG, zero L1 production dependencies, zero disk I/O, 6 pure L2 primitives absorbed from `alfars-lab`, sole audited FFI file `lgbm/ffi.rs`, 7/7 strict lint ratchet, policy-quarantined `legacy::factor_warehouse`, independent `walk_forward_oracle.py`, offline `--lib` + Strat Python CI coverage, and 3-place Python surface unification). Remaining Route B L2 decomposition (`alfars-risk → alfars-book → alfars-portfolio → alfars-executor → alfars-diag`), legacy drainage, and independent Python oracle coverage are tracked in [engineering-workflow.md](engineering-workflow.md).
- **Research-first scope**: Live brokerage order routing is intentionally out of scope; execution fidelity targets offline quantitative research, pseudo-production bar/tick replay, and backtest-to-signal parity.
