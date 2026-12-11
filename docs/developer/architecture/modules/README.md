# Module Architectures

Per-module target architecture documents organized by workspace layer and crate. Each document defines **purpose**, **responsibility boundaries**, **Rust 2024 Edition module topology** (no `mod.rs`), **acyclic dependency rules**, and **architectural invariants** — strictly decoupled from concrete API specs and implementation details.

## Layers

| Layer | Module Family | Governing ADR | Entry Point |
|---|---|---|---|
| **L0** | `alfars-core` (`L0a`) · `alfars-contracts` (`L0b`) · `alfars-finmath` | [ADR-007](../../decisions/ADR-007-l0-core-contracts-decomposition.md) | [L0 Module Index](l0/README.md) |
| **L1** | `alfars-data` (Data-Plane) · `alfars-persistence` (Control-Plane: OS FS, `lz4` Compress, Atomic, CAS Sweep, Checkpoint, WAL) | [ADR-008](../../decisions/ADR-008-l1-data-plane-decomposition.md), [ADR-009](../../decisions/ADR-009-l1-control-plane-persistence-decomposition.md) | [L1 Module Index](l1/README.md) ([`alfars-data.md`](l1/alfars-data.md) · [`alfars-persistence.md`](l1/alfars-persistence.md)) |
| **L2** | `alfars-expr` (Pure-Compute Expression Plane) · `alfars-strat` (Pure-Compute Alpha Modeling Plane) · `alfars-risk` (Pure-Compute Risk Modeling Plane) · `alfars-book` (Pure-Compute Book Construction & Optimization Plane; Route B sequence: `expr → strat → risk → book → portfolio → executor → diag`) | [ADR-010](../../decisions/ADR-010-l2-pure-compute-expression-plane-decomposition.md) (Implemented), [ADR-011](../../decisions/ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md) (Implemented), [ADR-012](../../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md) (Implemented), [ADR-013](../../decisions/ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md) (Phase 0A Approved — Implementation Pending) | [L2 Module Index](l2/README.md) ([`alfars-expr.md`](l2/alfars-expr.md) · [`alfars-strat.md`](l2/alfars-strat.md) · [`alfars-risk.md`](l2/alfars-risk.md) · [`alfars-book.md`](l2/alfars-book.md)) |
