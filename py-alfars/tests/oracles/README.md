# Independent Python Mathematical Oracles (`tests/oracles/`)

This directory holds **independent, pure-Python mathematical reference implementations** used to gate the Rust engine (`alfars`) against first-principles formulas rather than self-referential tests.

## Oracle Contract

1. **Zero `alfars` imports**: Every `*_oracle.py` / `*_reference.py` module must depend only on independent scientific Python libraries (`numpy`, `scipy`, `pandas`, `cvxpy`, etc.).
2. **Explicit tolerances**:
   - Expression engine formulas (`ts_*`, `cs_*`, classic factors): `abs_tol = 1e-12` (exact IEEE-754 `f64` parity on finite cells + exact `NaN` mask agreement).
   - Risk & conic QP optimization (`Ledoit-Wolf`, WLS neutralization, Clarabel QP): `abs_tol = 1e-6` on weights & objective value, plus primal/dual KKT residual checks.
   - Cash-equity T+1 execution simulator (lot rounding, price limits, suspension freeze, sided fees): exact share integer match and `abs_tol = 1e-10` on NAV.
3. **Human-in-the-loop gate**: Tests in [`tests/test_human_oracles.py`](../test_human_oracles.py) run in CI on every push and PR.

## Human-Authored Oracle Roadmap (Phase 2)

| Module | Subsystem Gated | Status |
|---|---|---|
| `classic_factors_oracle.py` | `alfars-expr` (20d momentum, 5d reversal, realized vol, cross-sectional z-score, volume-price correlation) | Active (`tests/test_human_oracles.py`) |
| `finmath_oracle.py` | `alfars-finmath` (distributions, BSM/Black-76/Bachelier pricing/Greeks/IV, bond YTM/IRR, TF CB tree, Merton DD via SciPy) | Active (`tests/test_finmath_oracle.py`) |
| `walk_forward_oracle.py` | `alfars-strat` (purged expanding/rolling walk-forward OLS/Ridge/Lasso/ElasticNet without PrefixGrams, bounded simplex, strictly causal Fixed-Share & Discounted-MWU online experts, CS transforms & preview blending) | Active (`tests/test_human_oracles.py`) |
| `pit_joins_oracle.py` | `alfars-data` (strict backward AsOf join, `ann_date` fundamental disclosure gating) | Planned (Phase 2 M2) |
| `cov_and_neutralize_oracle.py` | `alfars-risk` (pure-NumPy/stdlib dense outer-product & pairwise Ledoit-Wolf shrinkage, causal pairwise EWMA + diagonal shrinkage, complete-case sample & masked diagonal covariance, spectral PSD projection / condition number / effective rank, ex-ante risk attribution, discrete `lower`/`higher` winsorize + `ddof=1` z-score, and dynamic $K$-factor thin-QR WLS/OLS pure-style neutralization) | Active (`tests/test_human_oracles.py`) |
| `qp_optimizer_oracle.py` | `alfars-book` (pure-NumPy/stdlib offline analytical equality-constrained Markowitz KKT saddle-point solver, sorted-breakpoint KKT solver + turnover bisection, FISTA & scaled-ADMM linearly constrained convex QP + exact KKT optimality certificate, and Spinu log-barrier Newton ERC / hierarchical group risk budgets; zero `scipy`/`cvxpy`/`clarabel`) | Active (`tests/test_human_oracles.py`) |
| `portfolio_rebalance_oracle.py` | `alfars-portfolio` (pure-NumPy/stdlib offline vectorized `np.searchsorted` + `datetime.timezone` multi-sleeve blending & `1e-12` long-only projection, MTM valuation & contract multipliers, weight-level deadzone + `1e-12` mandatory full-exit bypass, exact-rational `fractions.Fraction` lot/cap headroom & half-away-from-zero quantization, end-to-end rebalance planning & T+1 `TieredAccountSnapshot` netting; zero `scipy`/`pandas`/`sklearn`/`cvxpy`/`clarabel`/`lightgbm`) | Active (`tests/test_human_oracles.py`) |
| `t1_backtest_oracle.py` | `alfars-executor` (T+1 settlement, lot rounding, limit lockup, suspension freeze) | Planned (Phase 2 M4 / ADR-015) |

Existing specialized reference oracles (`daily_styles_reference.py`, `controlled_opt_reference.py`, `pure_style_portfolios_reference.py`, `suspended_positions_reference.py`, `zero_liquidity_reference.py`, etc.) cover targeted regression invariants across `alfars-risk`, `alfars-book`, and `alfars-executor`.
