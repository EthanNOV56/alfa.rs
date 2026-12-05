# ADR-004: Static Safety Ratchet, Supply-Chain Policy & External Math Oracles

Status: Accepted

## Problem

AI-assisted rapid iteration can silently introduce `.unwrap()`/`panic!` shortcuts, unvetted dependencies, cyclic crate imports, or self-referential tests that validate a buggy implementation against itself.

## Decision

Adopt three mechanical verification pillars enforced locally and in CI:

1. **Workspace Safety Lint Baseline & Diff Guard**: Workspace `unsafe_code = "deny"` (with `#![forbid(unsafe_code)]` on 10 core crates and an audited `unsafe` file allowlist in `tools/policy.toml`), paired with a git-diff guard in `tools/check_policy.py` preventing new `.unwrap()`, `.expect()`, `panic!`, `todo!()`, or unapproved `unsafe` in added production code.
2. **Supply-Chain & License Enforcement**: `cargo deny check advisories bans sources licenses` (`deny.toml`) plus heavy-dependency isolation and OSS hygiene checks in `tools/check_policy.py`.
3. **Independent External Mathematical Oracles**: Core expression, covariance/neutralization, QP optimization, and T+1 backtest semantics are verified against independent pure-Python reference implementations (`py-alfars/tests/oracles/`) using NumPy, SciPy, Clarabel, LightGBM, and VectorBT.

## Alternatives Rejected

- **Big-bang zero-warning rewrite upfront**: Blocks incremental progress across a large workspace.
- **Self-testing Rust against Rust only**: Misses shared conceptual bugs in financial formulas and optimization constraints.

## Consequences

- **Benefit**: Every new PR stays panic-free, dependency-vetted, acyclic, and numerically cross-checked against independent human-readable math specifications.
- **Cost**: Small maintenance overhead to keep the audited `unsafe` allowlist in `tools/policy.toml` minimal and expand independent oracle suites across Phase 2.
