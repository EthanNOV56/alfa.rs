# `alfa.rs` Documentation

Documentation is split strictly by audience into two top-level entry points: **User Guide** (`user-guide/`) for quantitative researchers, portfolio managers, and end users, and **Developer Documentation** (`developer/`) for contributors and maintainers.

## Where to Start

- **Quant Researchers**: Start with [PIT & Causality](user-guide/pit-and-causality.md) → [Expression Engine](user-guide/expression-engine.md) → [Alpha Modeling](user-guide/alpha-modeling.md), and try the runnable [Public Examples](../examples/README.md) (including the 450-factor Alpha Zoo workflow).
- **Portfolio Managers & Strategists**: Jump to [Optimization & Risk](user-guide/optimization-and-risk.md), [Execution & Backtest](user-guide/execution-and-backtest.md), and [Diagnostics & Tearsheet](user-guide/diagnostics-and-tearsheet.md).
- **Quant & Platform Engineers**: Start with [Workspace Architecture](developer/architecture/overview.md), [Public Examples & Configs](../examples/README.md), and [Module Specifications](developer/specifications/README.md).
- **Verifiers & Contributors**: Inspect [Verification & Oracles](developer/architecture/verification-and-oracles.md), [Python Math Oracles](../py-alfars/tests/oracles/README.md), [Benchmarks](../py-alfars/benches/README.md), and [Engineering Workflow & Roadmap](developer/architecture/engineering-workflow.md).

> **Status note**: These documents reflect the completed **21-crate** pure virtual workspace architecture (`ADR-005`–`ADR-025`): strict 3-crate L0 (`ADR-007`), independent L1 data & control planes (`ADR-008`, `ADR-009`, `ADR-024`), all 7 pure-compute L2 planes (`ADR-010`–`ADR-016`), all 5 L3 workflow & governance planes (`ADR-017`–`ADR-021`), all 4 L4 surfaces with `cp311-abi3` universal Python wheels (`ADR-022`, `ADR-023`), workspace-wide zero-legacy & safety hardening (`ADR-024`), and the first-class pure-Rust AkShare source, 450-factor Alpha Zoo, and Wave 6A/6B engine performance upgrades (`ADR-025`). Detailed policy gates and structural invariants live in [Workspace Architecture](developer/architecture/overview.md) and [`AGENTS.md`](../AGENTS.md).

## User Guide (`docs/user-guide/`)

| Guide | Scope |
|---|---|
| [PIT & Causality](user-guide/pit-and-causality.md) | Point-in-Time join semantics, disclosure-date gating, research epoch `cutoff`, truncation-invariance audit |
| [Expression Engine](user-guide/expression-engine.md) | Expression AST→DAG compiler, CSE, missingness/participation masking, rolling & cross-sectional kernels, exact numerics |
| [Alpha Modeling](user-guide/alpha-modeling.md) | Purged walk-forward linear models (`LinearSpec`), strictly causal online experts (`OnlineExpertSpec`), native LightGBM (`LgbmSpec`), stateless blending (`BlendSpec`), and `audit_truncation` |
| [Optimization & Risk](user-guide/optimization-and-risk.md) | Ledoit-Wolf shrinkage covariance, style neutralization, Clarabel linearly constrained convex QP solver, KKT verification, L1 turnover penalty |
| [Execution & Backtest](user-guide/execution-and-backtest.md) | Cash-equity T+1 execution semantics (lot rounding, price limits, suspension freeze, costs), optional CUDA batch screen, and LOB replay |
| [Diagnostics & Tearsheet](user-guide/diagnostics-and-tearsheet.md) | Stateless Rank IC & Newey-West HAC, BH/BY-FDR, DSR & CSCV-PBO, quantile decile geometry & MR bootstrap, institutional PM tearsheets & causal volatility regimes |

## Developer Documentation (`docs/developer/`)

See [docs/developer/README.md](developer/README.md) for the full developer index:

| Document | Scope |
|---|---|
| [Workspace Architecture](developer/architecture/overview.md) | 21-crate L0→L4 acyclic workspace DAG, dependency isolation, Python/Rust boundary, known trade-offs |
| [Module Architectures](developer/architecture/modules/README.md) | Per-module architecture boundaries & Rust 2024 topology organized by layer (`ADR-007`–`ADR-025`) |
| [Module Specifications](developer/specifications/README.md) | Public interface contracts, invariants, truth tables, and wire/serialization specifications |
| [Algorithms & Data Structures](developer/algorithms/README.md) | Computer-science algorithms, index layouts, complexity bounds, and parsing/framing state machines |
| [Decision Records](developer/decisions/README.md) | Append-only timeline of irreversible architecture, specification, and algorithm trade-offs (`ADR-001`–`ADR-025`) |
| [Verification & Oracles](developer/architecture/verification-and-oracles.md) | Independent Python mathematical oracles (`py-alfars/tests/oracles/`), external-library cross-checks, policy guard (`tools/check_policy.py`) |
| [Engineering Workflow & Roadmap](developer/architecture/engineering-workflow.md) | Human-in-the-loop (carbon-silicon) development discipline and subsystem ownership & engineering roadmap |
| [Financial & Matching References](developer/reference/finmath-models.md) | Scalar financial math formulations ([`finmath-models.md`](developer/reference/finmath-models.md)) and LOB matching assumptions ([`lob-experiment.md`](developer/reference/lob-experiment.md)) |
