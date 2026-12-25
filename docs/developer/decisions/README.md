# Decision Records (`docs/developer/decisions/`)

Append-only timeline of durable records explaining **why** non-trivial trade-offs across **architecture**, **specifications**, and **algorithms** were chosen — and what alternatives were rejected. Living current-state documents live separately in [`architecture/`](../architecture/overview.md), [`specifications/`](../specifications/README.md), and [`algorithms/`](../algorithms/README.md).

## Index

| ID | Title | Status |
|---|---|---|
| [ADR-001](ADR-001-layered-rust-workspace.md) | 17-Crate Acyclic Workspace & Heavy-Dependency Isolation | Accepted (Amended by ADR-006) |
| [ADR-002](ADR-002-thin-python-pyo3-facade.md) | Thin Python Facade Over a Unified Rust Core (`PyO3`) | Accepted |
| [ADR-003](ADR-003-pit-ephemeral-panels-and-cutoff.md) | Point-in-Time Ephemeral Panels & Mechanical `cutoff` Guard | Accepted |
| [ADR-004](ADR-004-static-safety-ratchet-and-oracles.md) | Static Safety Ratchet, Supply-Chain Policy & External Math Oracles | Accepted |
| [ADR-005](ADR-005-virtual-workspace-and-py-alfars-layout.md) | Pure Virtual Cargo Workspace & `py-alfars/` Subproject Layout | Accepted |
| [ADR-006](ADR-006-orthogonal-primitives-and-vertical-workflows.md) | Orthogonal Quant Primitives, Vertical L3 Workflows & Pure Value-Returning L2 Engines | Implemented (Phase 2 Complete — v0.5.0) |
| [ADR-007](ADR-007-l0-core-contracts-decomposition.md) | First-Principles L0 Decomposition (`alfars-core`, `alfars-contracts`, `alfars-finmath`) & Legacy Quarantine | Accepted / Implemented (Stages 1–3 Complete) |
| [ADR-008](ADR-008-l1-data-plane-decomposition.md) | First-Principles L1 Data-Plane Decomposition (`alfars-data`), Source/Ingest Split & Legacy Quarantine | Accepted / Implemented (Stages 1–3 Complete) |
| [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md) | First-Principles L1 Control-Plane Persistence Decomposition (`alfars-persistence`, Physical Sweep, WAL & Exclusive `lz4`), Cross-Workspace OS FS Convergence & Legacy Quarantine | Accepted / Implemented (Stages 1–4 Complete) |
| [ADR-010](ADR-010-l2-pure-compute-expression-plane-decomposition.md) | First-Principles L2 Pure-Compute Expression Plane (`alfars-expr`) Decomposition, Numerical Engine Convergence & Legacy Quarantine | Accepted / Implemented (Stages 1–3 Complete) |
| [ADR-011](ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md) | First-Principles L2 Pure-Compute Alpha Modeling Plane (`alfars-strat`) Decomposition, Zero-L1 Decoupling & Legacy Quarantine | Accepted / Implemented (Stages 1–3 Complete) |
| [ADR-012](ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md) | First-Principles L2 Pure-Compute Risk Modeling Plane (`alfars-risk`) Decomposition, Zero-L1 Exit, Configurable Style Engine & Legacy Quarantine | Accepted / Implemented (Stages 1–3 Complete) |
| [ADR-013](ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md) | First-Principles L2 Pure-Compute Book Construction & Optimization Plane (`alfars-book`) Decomposition, Triple Legacy Exit, Cross-Workspace Absorption & Quarantine | Accepted / Implemented (Stages 1–3 Complete) |
| [ADR-014](ADR-014-l2-pure-compute-portfolio-construction-plane-decomposition.md) | First-Principles L2 Pure-Compute Multi-Book Portfolio Construction & Rebalance Planning Plane (`alfars-portfolio`) Decomposition, Minimal 3-Dep Profile, Cross-Workspace Absorption & T4 Quarantine | Accepted / Implemented (Stages 1–3 Complete) |
| [ADR-015](ADR-015-l2-pure-compute-execution-simulation-plane-decomposition.md) | First-Principles L2 Pure-Compute Execution Simulation, Settlement & Matching Plane (`alfars-executor`) Decomposition, `alfars-expr` Exit, Cross-Workspace Absorption & Quarantine | Accepted / Implemented (Stages 1a–3 Complete) |
| [ADR-016](ADR-016-l2-pure-compute-ex-post-diagnostics-plane-decomposition.md) | First-Principles L2 Pure-Compute Ex-Post Diagnostics Plane (`alfars-diag`) Decomposition, 6-of-8 Legacy Domino Exit, `statrs` Elimination & Cross-Workspace Absorption | Accepted / Implemented (Stages 1–3 Complete) |
| [ADR-017](ADR-017-l3-governance-audit-plane-decomposition.md) | First-Principles L3 Governance & Audit Plane (`alfars-audit`) Decomposition, Double L1 Legacy Exit, 100% Legacy-Free Core & Cross-Workspace Absorption | Accepted / Implemented (Stages 1–3 Complete) |
| [ADR-018](ADR-018-l3-research-artifact-registry-warehouse-decomposition.md) | First-Principles L3 Passive Research Artifact Registry Plane (`alfars-warehouse`) Decomposition, Concurrency/Isolation Hardening, Double Legacy Exit & Cross-Workspace Absorption | Accepted / Implemented (Stages 1a–3 Complete) |
| [ADR-019](ADR-019-l3-expression-mining-plane-decomposition.md) | First-Principles L3 Expression Mining Plane (`alfars-mine`) Decomposition, L3 Depth-0 Promotion, 4-of-4 Legacy Exit, Half-Manifest Diet & Cross-Workspace Absorption | Accepted / Implemented (Stages 1–3 Complete) |
| [ADR-020](ADR-020-l3-session-orchestrator-lab-decomposition.md) | First-Principles L3 Session & Workflow Orchestrator (`alfars-lab`) Decomposition, Double Upstream Domino Deletion, SCC Dissolution, Concurrency/HTTP/FS Hardening, 15th Strict Lint Ratchet & Cross-Workspace Absorption | Accepted / Implemented (Stages 1a–3 Complete) |
| [ADR-021](ADR-021-l3-distributed-coordination-decomposition.md) | First-Principles L3 Distributed Coordination Plane (`alfars-distributed`) Decomposition, Historic L1 `alfars-persistence::legacy` Domino Deletion, Golden-4 Harness Pruning, Concurrency/HTTP/Auth Hardening, 16th Strict Lint Ratchet (100% L3 Complete) & Cross-Workspace Absorption | Accepted / Implemented (Stages 1a–3 Complete) |
| [ADR-022](ADR-022-l4-facade-server-and-cli-decomposition.md) | First-Principles L4 Part 1 (`alfars`, `alfars-server`, `alfars-cli`) Decomposition, 100% Legacy Drainage, `lob_experiment` Domino Deletion, Security/Concurrency/CLI Hardening & 17th–19th Strict Lint Ratchets | Accepted / Implemented (Stages 1–3 Complete) |
| [ADR-023](ADR-023-l4-alfars-py-abi3-and-legacy-exit.md) | First-Principles L4 Part 2 (`alfars-py` & `py-alfars/`) — `abi3-py311` Single-Wheel Release, 100% Legacy Exit, Push-Down Thinning, Balanced Rust 2024 Decomposition & 20th Strict Lint Ratchet | Accepted / Implemented (Stages 1–3 Complete) |
| [ADR-024](ADR-024-workspace-zero-legacy-data-strict-lint-and-granularity.md) | Workspace-Wide Zero-Legacy Elimination, L1 `alfars-data` Hardening & 21st Strict Lint Ratchet, and Workspace File Granularity Polish | Accepted / Implemented (Stages 1–5 Complete + Zero-CVE & Safety Hardening) |
| [ADR-025](ADR-025-akshare-first-class-source-alpha-zoo-and-engine-perf.md) | First-Class Pure-Rust AkShare Source, Open-Source Alpha Zoo (450 Factors) & Wave 6A/6B Engine Performance | Accepted / Implemented (D1–D3 Complete) |
| [ADR-026](ADR-026-alfars-learn-and-quant-infra.md) | L2a `alfars-learn` Separation, 3-Slot Causal `Pipeline`, Dual-Solver `alfars-book` & Quant Infrastructure Expansion | Accepted / Implemented (22-Crate Workspace Complete) |

## Format

Each ADR contains four brief sections: **Problem**, **Decision**, **Alternatives Rejected**, and **Consequences**.
