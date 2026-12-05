# ADR-001: 17-Crate Acyclic Workspace & Heavy-Dependency Isolation

Status: Accepted (topology amended by [ADR-006](ADR-006-orthogonal-primitives-and-vertical-workflows.md))

## Problem

A monolithic single-crate Rust project pulling in `arrow`, `parquet`, `datafusion`, `lightgbm3` (C++ CMake build), `clarabel`, `pyo3`, and `axum` suffers from slow incremental recompilation, leaky module boundaries, and accidental transitive dependency coupling (e.g., pure-Rust CLI or unit tests paying the `pyo3` link penalty).

## Decision

Split the codebase into a strictly acyclic **17-crate Cargo workspace** organized in five layers (`L0` → `L4`), isolating each heavy external dependency to a single owning crate:

- `alfars-core` (L0): zero heavy dependencies; owns calendars, canonical IDs, and shared DTOs.
- `alfars-data` (L1): isolates `arrow`/`parquet`/`datafusion`.
- `alfars-strat` (L2): isolates `lightgbm3` C++ bindings.
- `alfars-opt` (L2): isolates `clarabel`/`amd`.
- `alfars-py` / `alfars-server` (L4): isolate `pyo3` and `axum`.

Enforce acyclicity mechanically via `tools/check_policy.py` and `tools/policy.toml`.

## Alternatives Rejected

- **Single Cargo crate with feature flags**: Keeps internal module coupling invisible and still triggers broad rebuilds on shared `lib.rs` edits.
- **Micro-repo per component**: Introduces multi-repo version drift across tightly coupled financial contracts (e.g., `MissingReason`, `TradingDate`, `DataSpec`).

## Consequences

- **Benefit**: Fast crate-scoped iteration (`cargo test -p <crate>`), clean pure-Rust root facade (`alfars`), and zero accidental PyO3/C++ leakage into core layers.
- **Cost**: Shared contract DTOs must live cleanly in `alfars-core`, and cross-layer refactors require explicit trait/DTO alignment.
