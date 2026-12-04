# `alfa.rs` Documentation

Concise, role-oriented documentation for the `alfa.rs` quantitative research, optimization, and backtesting workspace — organized into **User Guide** (usage & financial semantics), **Architecture** (workspace design, verification & ADRs), and **Reference**.

> **Status note**: These documents track the `v0.5.0` workspace architecture (including completed [ADR-006](architecture/decisions/ADR-006-orthogonal-primitives-and-vertical-workflows.md) Waves 1–3a boundaries). As remaining Phase 2 refactoring waves (Wave 3b, Waves 4–5) and human-authored Python reference oracles progress (see [Engineering Workflow & Roadmap](architecture/engineering-workflow.md)), each guide is progressively tightened.

## User Guide

| Guide | Scope |
|---|---|
| [PIT & Causality](user-guide/pit-and-causality.md) | Point-in-Time join semantics, disclosure-date gating, research epoch `cutoff`, truncation-invariance audit |
| [Expression Engine](user-guide/expression-engine.md) | Expression AST→DAG compiler, CSE, missingness/participation masking, rolling & cross-sectional kernels, CUDA path |
| [Optimization & Risk](user-guide/optimization-and-risk.md) | Ledoit-Wolf shrinkage covariance, style neutralization, Clarabel conic QP/SOCP solver, KKT verification, L1 turnover penalty |
| [Execution & Backtest](user-guide/execution-and-backtest.md) | Cash-equity T+1 execution semantics (lot rounding, price limits, suspension freeze, costs) and LOB replay |

## Architecture & Engineering

| Document | Scope |
|---|---|
| [Workspace Architecture](architecture/overview.md) | 18-crate L0→L4 acyclic workspace DAG, dependency isolation, Python/Rust boundary, known trade-offs |
| [Verification & Oracles](architecture/verification-and-oracles.md) | Independent Python mathematical oracles (`py-alfars/tests/oracles/`), external-library cross-checks, policy guard (`tools/check_policy.py`) |
| [Engineering Workflow & Roadmap](architecture/engineering-workflow.md) | Human-in-the-loop (carbon-silicon) development discipline and Phase 2 subsystem ownership & refactoring roadmap |
| [Architecture Decision Records (ADRs)](architecture/decisions/README.md) | Concise records of key architectural and financial trade-offs (`ADR-001`–`ADR-006`) |

## Reference

- [LOB Reconstruction & Matching Reference](reference/lob-experiment.md) — Order-book reconstruction and matching assumptions embedded by the LOB CLI diagnostics binaries.
