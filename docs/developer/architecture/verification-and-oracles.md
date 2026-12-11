# Verification & Independent Mathematical Oracles

A high-throughput Rust quantitative engine is only useful if its numerical semantics are independently verifiable. `alfa.rs` relies on three complementary verification layers.

## 1. Independent Python Reference Oracles (`tests/oracles/`)

Rather than testing Rust solely against Rust (which can hide shared conceptual bugs), core mathematical and financial algorithms are cross-checked against **independent, pure-Python reference implementations** using NumPy, SciPy, Pandas, Clarabel-Python, LightGBM, or VectorBT.

### Oracle Discipline
- **Zero shared implementation**: Reference modules under `tests/oracles/` never import `alfars`.
- **Explicit tolerances**:
  - Linear / rolling / cross-sectional expression formulas: `abs_tol = 1e-12` (IEEE-754 f64 arithmetic agreement).
  - Linearly constrained convex QP optimization & KKT weights: `abs_tol = 1e-6` (interior-point solver parity).
  - T+1 cash-equity state transitions (lot rounding, suspension freeze, costs): exact integer share match and `abs_tol = 1e-10` on NAV.
- **Human-authored oracle suite**: See [`py-alfars/tests/oracles/README.md`](../../../py-alfars/tests/oracles/README.md) and [`py-alfars/tests/test_human_oracles.py`](../../../py-alfars/tests/test_human_oracles.py) for the active human-written oracle alignment gate — including `classic_factors_oracle.py` (`alfars-expr`, `abs_tol = 1e-13`), `finmath_oracle.py` (`alfars-finmath`), `walk_forward_oracle.py` (`alfars-strat` purged walk-forward OLS/Ridge `abs_tol = 1e-10`, Lasso/ElasticNet `abs_tol = 1e-6`, strictly causal Fixed-Share/Discounted-MWU online experts & preview blending `abs_tol = 1e-12`, and `audit_truncation(..., tol=0.0)` under [ADR-011](../decisions/ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md)), **`cov_and_neutralize_oracle.py`** (`alfars-risk` pure-NumPy/stdlib dense outer-product & pairwise Ledoit-Wolf shrinkage, causal pairwise EWMA + diagonal shrinkage, complete-case sample & masked diagonal covariance, symmetric PSD projection / condition number / effective rank, ex-ante portfolio risk attribution, discrete `lower`/`higher` winsorize + `ddof=1` z-score, and dynamic $K$-factor thin-QR WLS/OLS pure-style neutralization with zero `scipy`/`sklearn`/`alfars` runtime dependency under [ADR-012](../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md)), **`qp_optimizer_oracle.py`** (`alfars-book` pure-NumPy/stdlib offline analytical equality-constrained Markowitz KKT saddle-point solver, sorted-breakpoint KKT solver + turnover bisection, FISTA & scaled-ADMM linearly constrained convex QP + exact KKT optimality certificates, and Spinu log-barrier Newton ERC / hierarchical group risk budgets with zero `scipy`/`cvxpy`/`clarabel`/`sklearn`/`lightgbm`/`alfars` runtime dependency under [ADR-013](../decisions/ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md)), and **`portfolio_rebalance_oracle.py`** (`alfars-portfolio` pure-NumPy/stdlib offline multi-sleeve `np.searchsorted` + `datetime.timezone` blending, MTM valuation with contract multipliers & fallback prices, weight-level deadzone + `1e-12` mandatory full-exit bypass, exact-rational `fractions.Fraction` cap headroom & half-away-from-zero lot quantization, end-to-end rebalance planning & T+1 `TieredAccountSnapshot` netting with zero `scipy`/`pandas`/`sklearn`/`cvxpy`/`clarabel`/`lightgbm`/`alfars` runtime dependency under [ADR-014](../decisions/ADR-014-l2-pure-compute-portfolio-construction-plane-decomposition.md)).

## 2. Structural & Causality Invariants

- **Truncation invariance (`audit_truncation(..., tol=0.0)`)**: Proves mathematically that appending future bars cannot alter historical factor values or portfolio weights.
- **Three-place Python surface sync (`tests/test_lib_surface.py`)**: Verifies `crates/alfars-py/src/lib.rs`, `py-alfars/alfars/__init__.py`, and `py-alfars/alfars/__init__.pyi` stay in exact export, version, and signature parity (enforced in CI via `pytest tests/test_lib_surface.py -k "three_place_sync or stub_member_and_signature_sync"`).
- **Deterministic fingerprints**: Identical `(data_version, cutoff, config)` tuples produce byte-identical canonical fingerprints across restarts.

## 3. Static Safety, Supply-Chain & Hygiene Policy (`tools/check_policy.py`)

Automated policy gates configured in [`tools/policy.toml`](../../../tools/policy.toml) and [`deny.toml`](../../../deny.toml):

- **Layer DAG & heavy-dep isolation**: Rejects any upward or cyclic dependency across L0–L4 crates and locks heavy dependencies (`pyo3`, `lightgbm3`, `lightgbm3-sys`, `clarabel`, `axum`, `cudarc`) to their owning crates.
- **Safety lint baseline & diff guard**: Workspace `unsafe_code = "deny"` (with `#![forbid(unsafe_code)]` on **17/21 workspace crates**, zero `DEBT` `unsafe`, and 4 audited FFI/GPU files in `tools/policy.toml`, plus **9/21 crates** locked in `[strict_lint_ratchet]` — `alfars-core`, `alfars-contracts`, `alfars-finmath`, `alfars-persistence`, `alfars-expr`, `alfars-strat` under [ADR-011](../decisions/ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md), `alfars-risk` under [ADR-012](../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md), `alfars-book` under [ADR-013](../decisions/ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md), and `alfars-portfolio` under [ADR-014](../decisions/ADR-014-l2-pure-compute-portfolio-construction-plane-decomposition.md)), plus a git-diff guard preventing any new `.unwrap()`, `.expect()`, `panic!`, `todo!()`, or unapproved `unsafe` in added production lines.
- **Supply-chain & license gate**: `cargo deny check advisories bans sources licenses` configured in [`deny.toml`](../../../deny.toml).
- **Public OSS hygiene guard**: Deterministically scans every tracked file via `git ls-files` for leaked personal paths, emails, secrets, regional mirror URLs, dangling internal doc links, and Cargo/Python version drift.
