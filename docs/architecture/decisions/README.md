# Architecture Decision Records (ADRs)

Short, durable notes recording **why** non-trivial architectural and financial semantics trade-offs were chosen, and what alternatives were rejected.

## Index

| ID | Title | Status |
|---|---|---|
| [ADR-001](ADR-001-layered-rust-workspace.md) | 17-Crate Acyclic Workspace & Heavy-Dependency Isolation | Accepted (Amended by ADR-006) |
| [ADR-002](ADR-002-thin-python-pyo3-facade.md) | Thin Python Facade Over a Unified Rust Core (`PyO3`) | Accepted |
| [ADR-003](ADR-003-pit-ephemeral-panels-and-cutoff.md) | Point-in-Time Ephemeral Panels & Mechanical `cutoff` Guard | Accepted |
| [ADR-004](ADR-004-static-safety-ratchet-and-oracles.md) | Static Safety Ratchet, Supply-Chain Policy & External Math Oracles | Accepted |
| [ADR-005](ADR-005-virtual-workspace-and-py-alfars-layout.md) | Pure Virtual Cargo Workspace & `py-alfars/` Subproject Layout | Accepted |
| [ADR-006](ADR-006-orthogonal-primitives-and-vertical-workflows.md) | Orthogonal Quant Primitives, Vertical L3 Workflows & Pure Value-Returning L2 Engines | Implemented (Phase 2 Complete — v0.5.0) |

## Format

Each ADR contains four brief sections: **Problem**, **Decision**, **Alternatives Rejected**, and **Consequences**.
