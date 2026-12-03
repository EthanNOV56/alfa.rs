# ADR-005: Pure Virtual Cargo Workspace & `py-alfars/` Subproject Layout

Status: Accepted

## Problem

In `v0.1.0`, the repository root acted as a three-way hybrid:
1. Cargo workspace root (`Cargo.toml`, `crates/`),
2. Pure-Rust facade crate root (`src/`, `benches/`, `tests/*.rs`), and
3. Python package root (`pyproject.toml`, `uv.lock`, `alfars/`, `tests/test_*.py`).

Alongside auxiliary top-level folders (`configs/`, `scripts/`, `proptest-regressions/`), this hybrid layout blurred the boundary between the Rust compute workspace and the Python bindings/test surface.

## Decision

Adopt a clean two-domain physical layout inspired by `pola-rs/polars`:

- **Pure virtual Cargo workspace at root**: Move the pure-Rust facade (`src/`, `benches/*.rs`, `tests/*.rs`) into `crates/alfars/`, making root `Cargo.toml` purely workspace configuration (`members`, `[workspace.dependencies]`, `[workspace.lints]`, `[profile]`). Keep all 17 Rust crates (including `crates/alfars-py`) uniformly inside `crates/`.
- **Dedicated Python subproject (`py-alfars/`)**: House `pyproject.toml`, `uv.lock`, `alfars/` (Python facade + `.pyi` stubs), `tests/` (pytest suites & independent Python math oracles under `tests/oracles/`), and `benches/` (`bench_python_vs_rust.py`) under `py-alfars/`.
- **Minimal root directories**: Rename `scripts/` → `tools/`, place example TOMLs under `examples/configs/`, and colocate `proptest-regressions/` inside `crates/alfars-expr/`.

## Alternatives Rejected

- **Keeping the hybrid root**: Convenient for single-crate maturin projects, but scales poorly across a 17-crate Rust workspace with separate Rust and Python test/benchmark suites.
- **Moving `crates/alfars-py` into `py-alfars/`**: Breaks uniform crate auditing and path conventions in `crates/*`; keeping `crates/alfars-py` in `crates/` (mirroring `crates/polars-python` in Polars) preserves clean Cargo tooling while isolating Python artifacts in `py-alfars/`.

## Consequences

- **Benefit**: The repository root contains only six focused top-level code/doc directories (`assets/`, `crates/`, `docs/`, `examples/`, `py-alfars/`, `tools/`) and standard manifests, cleanly separating Rust and Python concerns.
- **Cost**: Python commands use `--project py-alfars` (or `cd py-alfars`), and `tools/check_policy.py` / CI paths reference `py-alfars/`.
