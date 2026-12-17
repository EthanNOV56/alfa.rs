# Contributing to `alfa.rs`

Thank you for your interest in contributing to `alfa.rs`!

## Development Setup

### Prerequisites
- Rust toolchain (edition 2024, `cargo`, `rustfmt`, `clippy`)
- Python 3.11+ and [`uv`](https://docs.astral.sh/uv/)
- [`just`](https://github.com/casey/just) command runner (`cargo install just`)
- Optional: `cargo-deny` (`cargo install cargo-deny`) for supply-chain and license checks

### Build & Test Locally

```bash
just sync    # install Python dev/interop/demo dependencies into py-alfars/.venv
just build   # compile release PyO3 extension via maturin
just check   # rustfmt, clippy, ruff, cargo-deny, tools/check_policy.py, cargo check
just test    # Rust unit/integration suites + Python oracle/policy/contract tests
```

## Architecture & Engineering Standards

1. **Strict Acyclic Workspace Layering (L0 → L4)**:
   - Never introduce upward or cyclic crate dependencies.
   - Keep heavy dependencies (`arborsum-core`, `arborsum-gbdt`, `clarabel`, `pyo3`, `axum`, `cudarc`) isolated to their owning crates.
2. **PIT & Causality Discipline**:
   - No look-ahead bias, no survivorship bias, no silent forward-filling across unavailable disclosure timestamps.
   - New statistical/financial algorithms should include independent oracle cross-checks (SciPy, NumPy, Polars, Clarabel, or LightGBM) with explicit numerical tolerances.
3. **Production Safety**:
   - Follow workspace lints (`unsafe_code = "deny"`, `unwrap_used = "deny"`, `panic = "deny"`).
   - Never commit credentials, tokens, `.env` files, personal machine paths, or copyrighted third-party datasets/documents.

## Licensing of Contributions

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in `alfa.rs` shall be licensed under the **GNU Affero General
Public License v3.0 (`AGPL-3.0-only`)**, as set forth in [LICENSE](LICENSE),
without any additional terms or conditions.
