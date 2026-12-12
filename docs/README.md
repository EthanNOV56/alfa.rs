# `alfa.rs` Documentation

Documentation is split strictly by audience into two top-level entry points: **User Guide** (`user-guide/`) for quantitative researchers and end users, and **Developer Documentation** (`developer/`) for contributors and maintainers.

> **Status note**: These documents reflect the completed **21-crate** pure virtual workspace architecture (`ADR-005`–`ADR-024` — **21/21 crates 100% legacy-free**, **21/21 `[strict_lint_ratchet]`**, **6/6 automated policy gates** incl. `structural-hygiene` [`0` `mod.rs`, `0` single-file dirs, `max_prod_loc <= 1,550`], **`0` security/unsound RUSTSEC CVEs**, hardened FFI/concurrency/OS-FS boundaries, and **`cp311-abi3`** universal Python wheels): strict 3-crate L0 (`ADR-007`), independent L1 data & control planes (`ADR-008`, `ADR-009`, `ADR-024`), all 7 pure-compute L2 planes (`ADR-010`–`ADR-016`), all 5 L3 business/governance planes (`ADR-017`–`ADR-021`), and all 4 L4 surfaces (`ADR-022`, `ADR-023`).

## User Guide (`docs/user-guide/`)

| Guide | Scope |
|---|---|
| [PIT & Causality](user-guide/pit-and-causality.md) | Point-in-Time join semantics, disclosure-date gating, research epoch `cutoff`, truncation-invariance audit |
| [Expression Engine](user-guide/expression-engine.md) | Expression AST→DAG compiler, CSE, missingness/participation masking, rolling & cross-sectional kernels, CUDA path |
| [Alpha Modeling](user-guide/alpha-modeling.md) | Purged walk-forward linear models (`LinearSpec`), strictly causal online experts (`OnlineExpertSpec`), native LightGBM (`LgbmSpec`), stateless blending (`BlendSpec`), and `audit_truncation` |
| [Optimization & Risk](user-guide/optimization-and-risk.md) | Ledoit-Wolf shrinkage covariance, style neutralization, Clarabel linearly constrained convex QP solver, KKT verification, L1 turnover penalty |
| [Execution & Backtest](user-guide/execution-and-backtest.md) | Cash-equity T+1 execution semantics (lot rounding, price limits, suspension freeze, costs) and LOB replay |
| [Diagnostics & Tearsheet](user-guide/diagnostics-and-tearsheet.md) | Stateless Rank IC & Newey-West HAC, BH/BY-FDR, DSR & CSCV-PBO, quantile decile geometry & MR bootstrap, institutional PM tearsheets & causal volatility regimes |

## Developer Documentation (`docs/developer/`)

See [docs/developer/README.md](developer/README.md) for the full developer index:

| Document | Scope |
|---|---|
| [Workspace Architecture](developer/architecture/overview.md) | 21-crate L0→L4 acyclic workspace DAG, dependency isolation, Python/Rust boundary, known trade-offs |
| [Module Architectures](developer/architecture/modules/README.md) | Per-module architecture boundaries & Rust 2024 topology organized by layer (`ADR-007`–`ADR-024`) |
| [Module Specifications](developer/specifications/README.md) | Public interface contracts, invariants, truth tables, and wire/serialization specifications |
| [Algorithms & Data Structures](developer/algorithms/README.md) | Computer-science algorithms, index layouts, complexity bounds, and parsing/framing state machines |
| [Decision Records](developer/decisions/README.md) | Append-only timeline of irreversible architecture, specification, and algorithm trade-offs (`ADR-001`–`ADR-024`) |
| [Verification & Oracles](developer/architecture/verification-and-oracles.md) | Independent Python mathematical oracles (`py-alfars/tests/oracles/`), external-library cross-checks, policy guard (`tools/check_policy.py`) |
| [Engineering Workflow & Roadmap](developer/architecture/engineering-workflow.md) | Human-in-the-loop (carbon-silicon) development discipline and Phase 2 subsystem ownership & refactoring roadmap |
| [Financial & Matching References](developer/reference/finmath-models.md) | Scalar financial math formulations ([`finmath-models.md`](developer/reference/finmath-models.md)) and LOB matching assumptions ([`lob-experiment.md`](developer/reference/lob-experiment.md)) |
