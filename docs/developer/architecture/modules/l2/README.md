# L2 Compute & Analytics Engines

> Governing decisions: [ADR-006](../../../decisions/ADR-006-orthogonal-primitives-and-vertical-workflows.md), [ADR-007](../../../decisions/ADR-007-l0-core-contracts-decomposition.md), [ADR-008](../../../decisions/ADR-008-l1-data-plane-decomposition.md), [ADR-009](../../../decisions/ADR-009-l1-control-plane-persistence-decomposition.md), and [ADR-010](../../../decisions/ADR-010-l2-pure-compute-expression-plane-decomposition.md) (Accepted, Pending Implementation).
> Scope: **Living architectural boundaries & topology** — concrete API contracts and algorithm design notes live separately under [`specifications/`](../../../specifications/README.md) and [`algorithms/`](../../../algorithms/README.md).

## Layer Role & Intra-Layer Dependency Topology

L2 hosts the workspace's **seven pure, deterministic, value-returning quantitative compute and analytics engines**. Every L2 crate executes strictly in-memory over L0 contracts/views or L1 read-only market panels, returning structured computation and decision facts as pure values with **zero `alfars-audit` dependencies** ([ADR-006](../../../decisions/ADR-006-orthogonal-primitives-and-vertical-workflows.md)).

### Intra-Layer DAG (Depth 0 → Depth 4)

```mermaid
flowchart TB
    subgraph D0["Depth 0 · Zero L2 Intra-Layer Dependencies"]
        expr["alfars-expr (Pure-Compute Expression Plane · 65.0k LOC baseline · 10-crate fan-out)"]
        risk["alfars-risk (Ex-Ante Covariance, Style Neutralization & Risk Gates · 6.8k LOC · Zero L1 prod deps)"]
    end

    subgraph D1["Depth 1"]
        strat["alfars-strat (Walk-Forward Linear · Online Experts · Isolated lightgbm3)"]
        book["alfars-book (Single-Sleeve Construction · Isolated clarabel/amd · Zero L1 prod deps)"]
    end

    subgraph D2["Depth 2"]
        port["alfars-portfolio (Multi-Sleeve Netting & Capital Allocation · Zero L1 prod deps)"]
    end

    subgraph D3["Depth 3"]
        exec["alfars-executor (Offline T+1 / LOB Simulation · Optional cudarc)"]
    end

    subgraph D4["Depth 4 · Read-Only Ex-Post Sink"]
        diag["alfars-diag (Ex-Post IC/Rank-IC · HAC · FDR/DSR/PBO · Attribution · Zero alfars-persistence)"]
    end

    strat --> expr
    book --> risk
    port --> book
    exec --> expr
    exec --> port
    diag --> expr
    diag --> strat
    diag --> risk
    diag --> book
    diag --> port
    diag --> exec
```

| Depth | Crate | Intra-Layer L2 Dependencies | L1 Production Dependencies | Isolated Heavy Deps | Architectural Role |
|---|---|---|---|---|---|
| **0** | `alfars-expr` | None | `alfars-data` (target: `eval` read views only; dropping misplaced `alfars-persistence` under [ADR-010](../../../decisions/ADR-010-l2-pure-compute-expression-plane-decomposition.md)) | None (pure Rust target) | Expression AST/DAG compiler, checked warmup & label-syntax validation, exact/106-bit DD/QR numerics, rolling & cross-sectional kernels, single-panel calendar resampling. |
| **0** | `alfars-risk` | None | None (decoupled via L0 `data_views`/`prices`) | `nalgebra`, `ndarray` | Ex-ante shrinkage covariance estimation, weighted least-squares style neutralization, and pre-trade risk bounds. |
| **1** | `alfars-strat` | `alfars-expr` | `alfars-data`, `alfars-persistence` | `lightgbm3` (C++ build) | Alpha modeling and walk-forward learning (linear walk-forward, online experts, isolated LightGBM). |
| **1** | `alfars-book` | `alfars-risk` | None (decoupled via L0 views) | `clarabel`, `amd` | Single-sleeve portfolio construction via conic QP/SOCP optimization, exact KKT projection, ERC, and constraint relaxation. |
| **2** | `alfars-portfolio` | `alfars-book` | None (decoupled via L0 views) | None | Multi-sleeve book aggregation, netting, capital conservation, and target-delta rebalance planning. |
| **3** | `alfars-executor` | `alfars-expr`, `alfars-portfolio` | `alfars-data` | `cudarc` (optional `gpu`) | Offline T+1 cash-equity account backtesting, matrix signal screening, and limit-order-book replay/matching. |
| **4** | `alfars-diag` | `alfars-expr`, `alfars-strat`, `alfars-risk`, `alfars-book`, `alfars-portfolio`, `alfars-executor` | `alfars-data` (zero direct `alfars-persistence`) | `statrs` | Read-only ex-post factor and portfolio analytics (Rank IC, HAC, quantile spreads, BH-FDR/DSR/PBO, attribution). |

## L2 Architectural Principles

1. **Pure Value-Returning Engines (Zero Governance or Audit Side Effects)**:
   - L2 crates never depend on `alfars-audit`, never mutate external session registries, and never perform raw filesystem/network I/O for research workflows.
   - `alfars-expr` and classic `alfars-strat` produce values (`Factor` / `Alpha`), never target portfolio weights; single-sleeve and multi-sleeve target weights belong strictly to `alfars-book` and `alfars-portfolio`.
2. **Unidirectional Allocation Pipeline & Ex-Ante vs. Ex-Post Separation**:
   - The allocation pipeline flows strictly in one direction (`alfars-risk → alfars-book → alfars-portfolio → alfars-executor`), mechanically enforced by `unidirectional_pipelines` in `tools/policy.toml`.
   - Ex-ante causal computation (`expr`, `risk`, `strat`, `book`, `portfolio`, `executor`) never depends on read-only ex-post analytics (`alfars-diag`).
3. **Heavy-Dependency Isolation & Clean L0/L1 Seams**:
   - Heavy solvers, C++ ML builds, and optional GPU runtimes stay confined to their owning crate (`lightgbm3` in `strat`, `clarabel`/`amd` in `book`, optional `cudarc` in `executor`, `statrs` in `diag`).
   - `{alfars-risk, alfars-book, alfars-portfolio}` remain decoupled from L1 `alfars-data` in production via L0 `alfars-contracts` views.
4. **Rust 2024 Edition Layout, `#![forbid(unsafe_code)]` & Policy-Guarded Quarantine**:
   - Decomposed L2 crates adopt acyclic Rust 2024 module trees (`foo.rs` + `foo/*.rs`, zero `mod.rs`, zero `pub use *`), `#![forbid(unsafe_code)]` (outside explicitly audited FFI/GPU files in `tools/policy.toml`), caller-backed public exports, and `tools/policy.toml`-guarded `legacy/` quarantine for misplaced external-caller code.

## Planned L2 Decomposition Sequence (Route B)

L2 crates are refactored bottom-up along topological depth and dependency leverage (**Route B**):

```text
alfars-expr  ──▶  alfars-strat  ──▶  alfars-risk  ──▶  alfars-book  ──▶  alfars-portfolio  ──▶  alfars-executor  ──▶  alfars-diag
 (Depth 0 ·         (Depth 1 ·         (Depth 0 ·        (Depth 1)          (Depth 2)              (Depth 3)            (Depth 4 ·
  10-crate           consumes           allocation                                                                       all-L2 sink)
  fan-out)           expr CS)           root)
```

- Starting with **`alfars-expr`** ([ADR-010](../../../decisions/ADR-010-l2-pure-compute-expression-plane-decomposition.md)) stabilizes the highest-fan-out L2 dependency and unifies cross-sectional row kernels, checked AST warmup/label primitives, and pure numerical engines before refactoring **`alfars-strat`** immediately above it.
- Walking the unidirectional allocation chain **`alfars-risk → alfars-book → alfars-portfolio → alfars-executor`** in dependency order ensures each downstream engine consumes clean upstream contracts before closing L2 at the Depth-4 sink **`alfars-diag`**.

## Module Index

| Crate | Depth | Status | Governing ADR | Architecture Doc |
|---|---|---|---|---|
| `alfars-expr` | 0 | Target Architecture Ratified (Pending Implementation) | [ADR-010](../../../decisions/ADR-010-l2-pure-compute-expression-plane-decomposition.md) | [alfars-expr.md](alfars-expr.md) |
| `alfars-strat` | 1 | Planned (Route B #2) | TBD | Planned |
| `alfars-risk` | 0 | Planned (Route B #3) | TBD | Planned |
| `alfars-book` | 1 | Planned (Route B #4) | TBD | Planned |
| `alfars-portfolio` | 2 | Planned (Route B #5) | TBD | Planned |
| `alfars-executor` | 3 | Planned (Route B #6) | TBD | Planned |
| `alfars-diag` | 4 | Planned (Route B #7) | TBD | Planned |
