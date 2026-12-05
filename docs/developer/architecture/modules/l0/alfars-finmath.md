# `alfars-finmath` Architecture

> Layer: **L0 Standalone Pure-Rust Library (Extracted from L0a in ADR-007 Stage 2a)** · Governing ADR: [ADR-007](../../../decisions/ADR-007-l0-core-contracts-decomposition.md)

## Purpose & Responsibility Boundaries

- **Owns**: Stateless, deterministic, pure-Rust scalar financial mathematics solvers shared identically across Stage-1 data derivation (`alfars-data`) and Stage-2 expression evaluation (`alfars-expr`), plus core statistical distribution primitives consumed by `alfars-diag` and `alfars-lab`. Exclusive workspace owner of `libm` (mechanically enforced via `tools/policy.toml` `[architecture.heavy_deps]`).
- **Does NOT own**: Vectorized/columnar array execution (owned by `alfars-expr` / `alfars-data`), market data views, calendar schedules, or portfolio optimization.

## Rationale for Isolation

- Serves a narrow consumer set (4 crates out of 20: `alfars-data`, `alfars-expr`, `alfars-diag`, `alfars-lab`) and is the sole owner of `libm`.
- Extracting it as a physical standalone crate removes `libm` and numerical solver churn from the universal L0a compilation root (`alfars-core`).

## Crate & Module Topology (Rust 2024 Edition)

```text
crates/alfars-finmath/src/
├── lib.rs                   # Crate root (`#![forbid(unsafe_code)]`, sole dep: `libm`, zero workspace deps)
├── dist.rs                  # [Leaf] Standard probability distributions & inverses
├── option.rs                # [→ dist] Option pricing, Greeks & implied-volatility solvers
├── fixed_income.rs          # [Leaf] Bond yield & cashflow IRR scalar solvers
├── convertible.rs           # [Leaf] Convertible-bond tree pricing solvers
├── credit.rs                # [→ dist] Structural credit-risk scalar solvers
└── tests.rs                 # Unit tests covering all 5 solver families & NaN/no-Inf boundaries
```

### Internal Acyclic Dependency Rules

- `dist`, `fixed_income`, and `convertible` are zero-internal-dependency leaves.
- `option` and `credit` depend only on `dist`.
- Zero workspace crate dependencies; depends exclusively on `libm`.

## Architectural Invariants

- **Deterministic NaN boundary**: Invalid, arbitrage-violating, non-finite, or non-convergent scalar inputs deterministically evaluate to `f64::NAN` — zero `±Inf` outputs and zero production panics.
- **Cross-stage numerical identity**: Single source of scalar math truth so Stage-1 and Stage-2 produce bit-for-bit identical results.
