# L2 Compute & Analytics Engines

> Governing decisions: [ADR-006](../../../decisions/ADR-006-orthogonal-primitives-and-vertical-workflows.md), [ADR-007](../../../decisions/ADR-007-l0-core-contracts-decomposition.md), [ADR-008](../../../decisions/ADR-008-l1-data-plane-decomposition.md), [ADR-009](../../../decisions/ADR-009-l1-control-plane-persistence-decomposition.md), [ADR-010](../../../decisions/ADR-010-l2-pure-compute-expression-plane-decomposition.md) (Implemented, Stages 1–3 Complete), [ADR-011](../../../decisions/ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md) (Implemented, Stages 1–3 Complete), [ADR-012](../../../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md) (Implemented, Stages 1–3 Complete — 100% Legacy-Free via ADR-016), [ADR-013](../../../decisions/ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md) (Implemented, Stages 1–3 Complete), [ADR-014](../../../decisions/ADR-014-l2-pure-compute-portfolio-construction-plane-decomposition.md) (Implemented, Stages 1–3 Complete), [ADR-015](../../../decisions/ADR-015-l2-pure-compute-execution-simulation-plane-decomposition.md) (Implemented, Stages 1a–3 Complete), and [ADR-016](../../../decisions/ADR-016-l2-pure-compute-ex-post-diagnostics-plane-decomposition.md) (Implemented, Stages 1–3 Complete — **7/7 L2 Route B Complete; Zero `statrs` Workspace-Wide**).
> Scope: **Living architectural boundaries & topology** — concrete API contracts and algorithm design notes live separately under [`specifications/`](../../../specifications/README.md) and [`algorithms/`](../../../algorithms/README.md).

## Layer Role & Intra-Layer Dependency Topology

L2 hosts the workspace's **seven pure, deterministic, value-returning quantitative compute and analytics engines**. Every L2 crate executes strictly in-memory over L0 contracts/views or L1 read-only market panels, returning structured computation and decision facts as pure values with **zero `alfars-audit` dependencies** ([ADR-006](../../../decisions/ADR-006-orthogonal-primitives-and-vertical-workflows.md)).

### Intra-Layer DAG (Depth 0 → Depth 4)

```mermaid
flowchart TB
    subgraph D0["Depth 0 · Zero L2 Intra-Layer Dependencies"]
        expr["alfars-expr (Pure-Compute Expression Plane · 43.2k LOC · 10-crate fan-out)"]
        risk["alfars-risk (Ex-Ante Covariance, Spectral, Attribution & Configurable Style Engine · Zero L1 Deps · ADR-012)"]
    end

    subgraph D1["Depth 1"]
        strat["alfars-strat (Walk-Forward Linear · Online Experts · Isolated Pure-Rust arborsum-core/arborsum-gbdt · Zero L1 prod deps · #![forbid(unsafe_code)] · ADR-011)"]
        book["alfars-book (Single-Book Construction: Heuristic + Prep + Linearly Constrained Convex QP/KKT/ERC · Isolated clarabel/amd · Zero L1 Deps · ADR-013)"]
    end

    subgraph D2["Depth 2"]
        port["alfars-portfolio (Multi-Book Blending, MTM Valuation, Deadzone, Lot Rounding & Rebalance Planning · Zero L1 / Zero Solver Deps · 3 Prod / 0 Dev Deps · ADR-014)"]
    end

    subgraph D3["Depth 3"]
        exec["alfars-executor (Execution Simulation, NAV Settlement & Intraday LOB Matching · Zero-L1 Core · Zero alfars-expr · Optional cudarc · ADR-015)"]
    end

    subgraph D4["Depth 4 · Read-Only Ex-Post Sink"]
        diag["alfars-diag (Ex-Post Stats · IC/HAC · Multiple Testing · Performance · Quantile · Verify · Zero-L1/Zero-L2 Core · Zero statrs · ADR-016 Complete)"]
    end

    strat --> expr
    book --> risk
    port -.->|"logical Depth 2 · zero physical alfars-book dep (ADR-014)"| book
    exec --> port
    diag -->|"legacy::factor_evidence only (core 0 L2 deps)"| exec
```

| Depth | Crate | Intra-Layer L2 Dependencies | L1 Production Dependencies | Isolated Heavy Deps | Architectural Role |
|---|---|---|---|---|---|
| **0** | `alfars-expr` | None | `alfars-data` (`eval` public read views only; zero `alfars-persistence` under [ADR-010](../../../decisions/ADR-010-l2-pure-compute-expression-plane-decomposition.md)) | None (pure Rust, `#![forbid(unsafe_code)]`) | Expression AST/DAG compiler, checked warmup & label-syntax validation, exact/106-bit DD/QR numerics, rolling & stateless CS row kernels, single-panel calendar resampling. |
| **0** | `alfars-risk` | None | None (**zero L1 prod & dev deps**, `7 prod / 0 dev` deps incl. `so-linalg`/`so-multivar`/`so-stats 0.6.0`, zero `nalgebra`, zero legacy allowlists under [ADR-012](../../../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md)) | None (pure Rust; `so-linalg`, `so-multivar`, `so-stats 0.6.0`; `ndarray` & `nalgebra` removed) | Pure-compute, stateless ex-ante risk modeling plane (**100% legacy-free** — `legacy::book_compat` deleted in [ADR-016](../../../decisions/ADR-016-l2-pure-compute-ex-post-diagnostics-plane-decomposition.md) Stage 1, workspace's first legacy-free L2 crate; acyclic 6-domain Rust 2024 DAG: `error`, `spectral`, `attribution`, `cov/{dense, compact, masked}`, `styles/{preprocess, descriptors, pure_portfolios}`; configurable `StyleDescriptorKind` + `MarketTz` + `AsiaBarra7` preset + dynamic $K$-factor WLS-SVD; exact $O(TN)$ Ledoit-Wolf via `so-multivar`; `#![forbid(unsafe_code)]`; 7/7 strict lint ratchet; [ADR-012](../../../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md)). |
| **1** | `alfars-strat` | `alfars-expr` | None (**zero L1 prod deps**, `12 prod / 0 dev` deps incl. `arborsum-core`/`arborsum-gbdt 0.1.0` & `so-linalg`/`so-optim`/`so-reg`/`so-stats 0.6.0`, under [ADR-011](../../../decisions/ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md)) | `arborsum-core`, `arborsum-gbdt` (pure Rust, `#![forbid(unsafe_code)]`) | Pure-compute zero-L1 alpha modeling plane (acyclic 7-domain Rust 2024 DAG: walk-forward linear via `so-optim`/`so-reg`, strictly causal online experts, stateless blending, and pure-Rust ArborSum GBDT with LightGBM `.txt` interop & zero C++/unsafe FFI; [ADR-011](../../../decisions/ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md)). |
| **1** | `alfars-book` | `alfars-risk` | None (**zero L1 prod & dev deps**, 7 prod / 0 dev deps, zero consumed legacy allowlists under [ADR-013](../../../decisions/ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md)) | `clarabel`, `amd` | Pure-compute, stateless single-book portfolio construction & optimization plane (acyclic 9-domain Rust 2024 DAG: `error`, `numerics`, `book`, `heuristic`, `erc`, `prep`, `kkt`, `qp`, `controls/{fill_bound}` + policy-quarantined `legacy::{optimizer, neutral_qp}`; linearly constrained convex QP [`ZeroConeT` + `NonnegativeConeT` only], exact KKT + `alfars.solve_kkt`, Spinu Newton/CCD ERC + group budgets, dynamic-$K$/`MarketTz` controls, `#![forbid(unsafe_code)]`, 7/7 strict lint ratchet [`8/21` crates], 15 `src/` files / 12,231 LOC, 75 offline Rust tests, pure-NumPy `qp_optimizer_oracle.py`; [ADR-013](../../../decisions/ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md), see [`alfars-book.md`](alfars-book.md)). |
| **2** | `alfars-portfolio` | None *(unloaded physical `alfars-book` under [ADR-014](../../../decisions/ADR-014-l2-pure-compute-portfolio-construction-plane-decomposition.md) while preserving logical Depth 2 in `risk → book → portfolio → executor`)* | None (**zero L1 prod & dev deps**; **3 prod / 0 dev deps**) | None (pure Rust, `#![forbid(unsafe_code)]`) | Pure-compute, stateless multi-book portfolio construction & rebalance planning plane (**ADR-014 Implemented, Stages 1–3 Complete**: acyclic 8-module Rust 2024 DAG `error`, `semantics`, `target`, `rounding`, `valuation`, `deadzone`, `blend`, `planning` + policy-quarantined `legacy::t4`; drained 6 zero-`alfars-data` types out of `alfars-contracts::legacy`; vertically absorbed 4 pure Depth-2 math groups [`17` sites] from `alfars-executor`/`alfars-lab`; 9th `[strict_lint_ratchet]` crate [`9/21`]; `14 src/` + `1 tests/` = `6,647 LOC`; `21` offline Rust tests; `alfars.blend_sleeves` & `alfars.plan_portfolio_rebalance`; pure-NumPy `portfolio_rebalance_oracle.py`; [ADR-014](../../../decisions/ADR-014-l2-pure-compute-portfolio-construction-plane-decomposition.md), see [`alfars-portfolio.md`](alfars-portfolio.md)). |
| **3** | `alfars-executor` | `alfars-portfolio` *(zero `alfars-expr` under [ADR-015](../../../decisions/ADR-015-l2-pure-compute-execution-simulation-plane-decomposition.md))* | `alfars-data` *(confined strictly to `legacy/*`; zero L1 deps in core)* | `cudarc` (optional `gpu`, isolated in `gpu_t1.rs`) | Pure-compute execution simulation, settlement & matching plane (**ADR-015 Implemented, Stages 1a–3 Complete**: acyclic 8-module zero-L1 core DAG `error`, `tradability`, `cost`, `account`, `nav_account`, `intraday`, `t1`, optional `gpu_t1` + policy-quarantined `legacy::{matching, research, serial_matrix, account_matrix, portfolio_t4, lob_experiment}` with `37` core types locked in `legacy_forbid_inherent_impls`; `8 prod / 1 dev` deps; exited `alfars-expr`/`qcut`; drained 4 L0 types & `-1,782` net LOC from `alfars-data::legacy::execution`; absorbed 3 pure execution clusters removing `-3,784` net LOC from `alfars-lab`; 10th `[strict_lint_ratchet]` crate [`10/21`] under `#![deny(unsafe_code, unreachable_pub)]`; `30 src/` + `4 tests/` = `38,921 LOC`; `203` offline Rust tests; 4 real `executor_matching` benchmarks; `alfars.evaluate_t1_nav` & `alfars.simulate_nav_backtest`; pure-NumPy `t1_backtest_oracle.py`; [ADR-015](../../../decisions/ADR-015-l2-pure-compute-execution-simulation-plane-decomposition.md), see [`alfars-executor.md`](alfars-executor.md)). |
| **4** | `alfars-diag` | None *(100% legacy-free pure L0-only sink; exited `alfars-expr`, `alfars-strat`, `alfars-risk`, `alfars-book`, and `alfars-executor`; zero sibling L2 deps)* | None *(zero L1 prod & dev deps; `9 prod / 0 dev` deps incl. `so-core`/`so-special`/`so-stats`/`so-infer 0.6.0`; zero direct `alfars-persistence`)* | None *(pure Rust, `#![forbid(unsafe_code)]`; `so-core`, `so-special`, `so-stats`, `so-infer` 0.6.0; `statrs` eliminated workspace-wide)* | Read-only pure-compute ex-post analytics sink (**ADR-016 Implemented, Stages 1–3 Complete — 7/7 L2 Route B Complete**; 100% legacy-free via [ADR-024](../../../decisions/ADR-024-workspace-zero-legacy-data-strict-lint-and-granularity.md): acyclic 8-module zero-L1/zero-L2 core DAG `error`, `stats`, `multiple_testing`, `performance`, `tearsheet_metrics`, `ic`, `quantile`, `verify`; `9 prod / 0 dev` deps (`so-core`/`so-special`/`so-stats`/`so-infer`); `-1,881` upstream prod LOC absorbed vertically across 7 ex-post clusters; **11th** 7/7 `[strict_lint_ratchet]` crate locking **100% L0 + 100% L2 + L1 `alfars-persistence`**; `12 src/` + `2 tests/` = `10,145` LOC; `48` offline Rust tests; `alfars.evaluate_rank_ic` & `alfars.evaluate_multiple_testing`; pure-NumPy `diag_stats_oracle.py` [`1,780` LOC] + `test_diag_core.py`; [ADR-016](../../../decisions/ADR-016-l2-pure-compute-ex-post-diagnostics-plane-decomposition.md), see [`alfars-diag.md`](alfars-diag.md)). |

## L2 Architectural Principles

1. **Pure Value-Returning Engines (Zero Governance or Audit Side Effects)**:
   - L2 crates never depend on `alfars-audit`, never mutate external session registries, and never perform raw filesystem/network I/O for research workflows.
   - `alfars-expr` and classic `alfars-strat` produce values (`Factor` / `Alpha`), never target portfolio weights; single-sleeve and multi-sleeve target weights belong strictly to `alfars-book` and `alfars-portfolio`.
2. **Unidirectional Allocation Pipeline & Ex-Ante vs. Ex-Post Separation**:
   - The allocation pipeline flows strictly in one direction (`alfars-risk → alfars-book → alfars-portfolio → alfars-executor`), mechanically enforced by `unidirectional_pipelines` in `tools/policy.toml`.
   - Ex-ante causal computation (`expr`, `risk`, `strat`, `book`, `portfolio`, `executor`) never depends on read-only ex-post analytics (`alfars-diag`).
3. **Heavy-Dependency Isolation & Clean L0/L1 Seams**:
   - Heavy solvers, ML engines, and optional GPU runtimes stay confined to their owning crate (`arborsum-core`/`arborsum-gbdt` in `strat`, `clarabel`/`amd` in `book`, optional `cudarc` in `executor`); `statrs`, `nalgebra`, and C++ `lightgbm3`/`lightgbm3-sys` are eliminated workspace-wide, and statistical/linear-algebra/special-function kernels are backed by pure-Rust StatOxide `0.6.0` crates (`so-core`/`so-special`/`so-stats`/`so-infer` in `alfars-diag`, `so-linalg`/`so-multivar`/`so-stats` in `alfars-risk`, `so-linalg` in `alfars-book`, `so-linalg`/`so-optim`/`so-reg`/`so-stats` in `alfars-strat`).
   - `{alfars-strat, alfars-risk, alfars-book, alfars-portfolio}` are decoupled from L1 `alfars-data` and `alfars-persistence` in production (**Zero L1 Dependencies**; `alfars-strat` completed under [ADR-011](../../../decisions/ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md), `alfars-risk` completed with zero L1 prod/dev deps under [ADR-012](../../../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md), `alfars-book` completed with zero L1 prod/dev deps & zero consumed legacy allowlists under [ADR-013](../../../decisions/ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md), and `alfars-portfolio` completed with zero L1 / zero solver `3 prod / 0 dev` deps under [ADR-014](../../../decisions/ADR-014-l2-pure-compute-portfolio-construction-plane-decomposition.md)), while `alfars-executor` ([ADR-015](../../../decisions/ADR-015-l2-pure-compute-execution-simulation-plane-decomposition.md)) and `alfars-diag` ([ADR-016](../../../decisions/ADR-016-l2-pure-compute-ex-post-diagnostics-plane-decomposition.md)) maintain strictly zero-L1 core DAGs with `alfars-data` confined exclusively inside policy-quarantined `legacy/*`.
4. **Rust 2024 Edition Layout, `#![forbid(unsafe_code)]` & Policy-Guarded Quarantine**:
   - Decomposed L2 crates adopt acyclic Rust 2024 module trees (`foo.rs` + `foo/*.rs`, zero `mod.rs`, zero `pub use *`), `#![forbid(unsafe_code)]` (outside explicitly audited FFI/GPU files in `tools/policy.toml`), caller-backed public exports, and `tools/policy.toml`-guarded `legacy/` quarantine for misplaced external-caller code.

## Completed L2 Decomposition Sequence (Route B — 7/7 Complete!)

All **7/7 L2 crates** have been decomposed bottom-up along topological depth and dependency leverage (**Route B**), with all **7/7 L2 crates** locked into `tools/policy.toml [strict_lint_ratchet]`, `alfars-risk` **100% legacy-free**, and **`statrs` eliminated workspace-wide**:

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
| `alfars-expr` | 0 | Implemented (Stages 1–3 Complete) | [ADR-010](../../../decisions/ADR-010-l2-pure-compute-expression-plane-decomposition.md) | [alfars-expr.md](alfars-expr.md) |
| `alfars-strat` | 1 | Implemented (Stages 1–3 Complete — Route B #2) | [ADR-011](../../../decisions/ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md) | [alfars-strat.md](alfars-strat.md) |
| `alfars-risk` | 0 | Implemented (Stages 1–3 Complete — Route B #3 · **100% Legacy-Free via ADR-016**) | [ADR-012](../../../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md) | [alfars-risk.md](alfars-risk.md) |
| `alfars-book` | 1 | Implemented (Stages 1–3 Complete — Route B #4) | [ADR-013](../../../decisions/ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md) | [alfars-book.md](alfars-book.md) |
| `alfars-portfolio` | 2 | Implemented (Stages 1–3 Complete — Route B #5) | [ADR-014](../../../decisions/ADR-014-l2-pure-compute-portfolio-construction-plane-decomposition.md) | [alfars-portfolio.md](alfars-portfolio.md) |
| `alfars-executor` | 3 | Implemented (Stages 1a–3 Complete — Route B #6) | [ADR-015](../../../decisions/ADR-015-l2-pure-compute-execution-simulation-plane-decomposition.md) | [alfars-executor.md](alfars-executor.md) |
| `alfars-diag` | 4 | Implemented (Stages 1–3 Complete — Route B #7 · **7/7 L2 Complete!**) | [ADR-016](../../../decisions/ADR-016-l2-pure-compute-ex-post-diagnostics-plane-decomposition.md) | [alfars-diag.md](alfars-diag.md) |
