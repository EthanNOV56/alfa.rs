# `alfa.rs` Documentation

Documentation is split strictly by audience into two top-level entry points: **User Guide** (`user-guide/`) for quantitative researchers and end users, and **Developer Documentation** (`developer/`) for contributors and maintainers.

> **Status note**: These documents reflect the completed `v0.5.0` [ADR-006](developer/decisions/ADR-006-orthogonal-primitives-and-vertical-workflows.md) Phase 2 workspace architecture (Waves 1–5 complete across 19 crates) and the target L0 decomposition in [ADR-007](developer/decisions/ADR-007-l0-core-contracts-decomposition.md).

## User Guide (`docs/user-guide/`)

| Guide | Scope |
|---|---|
| [PIT & Causality](user-guide/pit-and-causality.md) | Point-in-Time join semantics, disclosure-date gating, research epoch `cutoff`, truncation-invariance audit |
| [Expression Engine](user-guide/expression-engine.md) | Expression AST→DAG compiler, CSE, missingness/participation masking, rolling & cross-sectional kernels, CUDA path |
| [Optimization & Risk](user-guide/optimization-and-risk.md) | Ledoit-Wolf shrinkage covariance, style neutralization, Clarabel conic QP/SOCP solver, KKT verification, L1 turnover penalty |
| [Execution & Backtest](user-guide/execution-and-backtest.md) | Cash-equity T+1 execution semantics (lot rounding, price limits, suspension freeze, costs) and LOB replay |

## Developer Documentation (`docs/developer/`)

See [docs/developer/README.md](developer/README.md) for the full developer index:

| Document | Scope |
|---|---|
| [Workspace Architecture](developer/architecture/overview.md) | 19-crate L0→L4 acyclic workspace DAG, dependency isolation, Python/Rust boundary, known trade-offs |
| [Module Architectures](developer/architecture/modules/README.md) | Per-module target architecture boundaries & Rust 2024 topology organized by layer (`ADR-007`) |
| [Module Specifications](developer/specifications/README.md) | Public interface contracts, invariants, truth tables, and wire/serialization specifications |
| [Algorithms & Data Structures](developer/algorithms/README.md) | Computer-science algorithms, index layouts, complexity bounds, and parsing/framing state machines |
| [Decision Records](developer/decisions/README.md) | Append-only timeline of irreversible architecture, specification, and algorithm trade-offs (`ADR-001`–`ADR-007`) |
| [Verification & Oracles](developer/architecture/verification-and-oracles.md) | Independent Python mathematical oracles (`py-alfars/tests/oracles/`), external-library cross-checks, policy guard (`tools/check_policy.py`) |
| [Engineering Workflow & Roadmap](developer/architecture/engineering-workflow.md) | Human-in-the-loop (carbon-silicon) development discipline and Phase 2 subsystem ownership & refactoring roadmap |
| [Financial & Matching References](developer/reference/finmath-models.md) | Scalar financial math formulations ([`finmath-models.md`](developer/reference/finmath-models.md)) and LOB matching assumptions ([`lob-experiment.md`](developer/reference/lob-experiment.md)) |
