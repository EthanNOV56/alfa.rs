# Module Architectures

Per-module target architecture documents organized by workspace layer and crate. Each document defines **purpose**, **responsibility boundaries**, **Rust 2024 Edition module topology** (no `mod.rs`), **acyclic dependency rules**, and **architectural invariants** — strictly decoupled from concrete API specs and implementation details.

## Layers

| Layer | Module Family | Governing ADR | Entry Point |
|---|---|---|---|
| **L0** | `alfars-core` (`L0a`) · `alfars-contracts` (`L0b`) · `alfars-finmath` | [ADR-007](../../decisions/ADR-007-l0-core-contracts-decomposition.md) | [L0 Module Index](l0/README.md) |
