# ADR-002: Thin Python Facade Over a Unified Rust Core (`PyO3`)

Status: Accepted

## Problem

Quantitative research stacks commonly prototype factor math and portfolio logic in Python/Pandas, then re-implement them in C++/Rust for backtesting or production. Maintaining two implementations causes subtle NaN-handling, rounding, and rolling-window divergence.

## Decision

Sink all numerical computation, PIT joining, expression evaluation, conic optimization, and T+1 backtest simulation into the Rust workspace, and expose a thin, declarative Python API (`alfars`) via `PyO3` + `rust-numpy` (`alfars._core`).

Enforce strict three-place synchronization between `crates/alfars-py/src/lib.rs`, `alfars/__init__.py`, and `alfars/__init__.pyi` via automated pytest surface checks (`tests/test_lib_surface.py`).

## Alternatives Rejected

- **Pure Python + Numba/Cython**: Weak type safety across complex financial state machines (suspension carry, T+1 settlement, KKT verification) and harder dependency/memory control.
- **Rust-only interface**: Unergonomic for exploratory quantitative research, notebooks, and interop with Pandas/Polars/Arrow/SciPy.

## Consequences

- **Benefit**: One numerical engine powers both interactive Python research and batch/replay execution, with full PEP 484 autocomplete stubs.
- **Cost**: Requires `maturin` rebuilds when changing PyO3 bindings and disciplined boundary marshaling across Arrow/NumPy buffers.
