# Risk Modeling & Book Construction (`alfars-risk`, `alfars-book`)

Allocation flows unidirectionally through risk estimation, single-sleeve book construction, multi-sleeve reconciliation, and execution. Both `alfars-risk` and `alfars-book` (along with `alfars-portfolio`) are pure value-returning L2 engines with zero `alfars-audit` or `alfars-data`/`datafusion` normal dependencies — they consume signals and market views via L0 `alfars-core` contracts (`signal`, `data_views`/`PriceView`, `prices`) and emit structured `DecisionFact` values for L3 `alfars-lab`/`alfars-audit` persistence:

`alfars-risk` → `alfars-book` → `alfars-portfolio` → `alfars-executor`

## Risk & Neutralization (`alfars-risk`)

- **Covariance Estimation**:
  - Sample covariance with staggered-listing / pairwise availability handling.
  - **Ledoit-Wolf shrinkage** toward a structured target (constant correlation / diagonal variance) to stabilize inversion when `N` approaches or exceeds `T`.
- **Cross-Sectional Style Neutralization (`style_neutral_risk.rs`)**:
  - Weighted/ordinary least-squares orthogonalization against market-cap, industry dummies, and style exposures using QR decomposition, respecting per-day universe participation masks (disambiguated from `alfars-data/src/pit_neutral_snapshots.rs` and `alfars-book/src/benchmark_neutral_qp.rs`).
- **Pre-Trade Bounds (`pretrade.rs`)**:
  - Translates asset-level tradability, suspension, and liquidity participation limits into feasible weight boxes `[lb_i, ub_i]`.

## Single-Sleeve Book Construction & Conic Optimization (`alfars-book`)

`alfars-book` (exposed as `alfars::book` in Rust and configured via `BookSpec` in Python) builds single-sleeve `Book` allocations via rules, constraint projection, Equal Risk Contribution (ERC), exact KKT dual bisection, or native **Clarabel** conic QP/SOCP optimization (`benchmark_neutral_qp.rs`, `research_qp.rs`; pure Rust, Apache-2.0):

$$\min_{w, t} \; -\alpha^\top w + \frac{\lambda}{2} w^\top \Sigma w + \frac{\gamma_2}{2} \|w\|_2^2 + \gamma_1 \sum_i t_i$$

subject to:
- Long-only (`0 <= w_i <= max_weight`, $\sum w_i \le 1$) or dollar-neutral (`sum(w) = 0`, gross exposure bound)
- Linear turnover epigraph: $-t_i \le w_i - w_i^{\text{prev}} \le t_i$, $t_i \ge 0$
- Optional factor/sector exposure tolerances and turnover caps
- **Rebalance Hysteresis & Dust Filtering**: Suppresses microscopic non-economic rebalances and zero/negative-alpha dust allocations.

## Exact KKT Dual Solver & Relax Ladder (`kkt.rs`, `relax.rs`)

- **Exact KKT Dual-Bisection Solver (`kkt.rs`)**: Zero-allocation safeguarded piecewise-linear Newton/bisection solver for diagonal/L2-regularized capped-simplex L1-turnover problems (`solve_kkt_section`), supporting warm-starting, group caps, and glidepath relaxation. Cross-checked directly against the Clarabel conic QP solver (`research_qp.rs`) on shared convex programs.
- **Structured Relax Ladder (`relax.rs`)**: When hard constraints are temporarily infeasible (e.g., severe suspension lockups combined with tight turnover caps), an explicit **relax ladder** loosens declared soft bounds in deterministic priority order and returns structured `DecisionFact` relaxation steps for L3 `alfars-audit` persistence.
