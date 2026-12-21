# Independent Python Mathematical Oracles (`tests/oracles/`)

This directory holds **independent, pure-Python mathematical reference implementations** used to gate the Rust engine (`alfars`) against first-principles formulas rather than self-referential tests.

## Oracle Contract

1. **Zero `alfars` imports**: Every `*_oracle.py` / `*_reference.py` module must depend only on independent scientific Python libraries (`numpy`, `scipy`, `pandas`, `cvxpy`, etc.).
2. **Explicit tolerances**:
   - Expression engine formulas (`ts_*`, `cs_*`, classic factors): `abs_tol = 1e-12` (exact IEEE-754 `f64` parity on finite cells + exact `NaN` mask agreement).
   - Risk & conic QP optimization (`Ledoit-Wolf`, WLS neutralization, Clarabel QP): `abs_tol = 1e-6` on weights & objective value, plus primal/dual KKT residual checks.
   - Cash-equity T+1 execution simulator (lot rounding, price limits, suspension freeze, sided fees): exact share integer match and `abs_tol = 1e-10` on NAV.
3. **Human-in-the-loop gate**: Tests in [`tests/test_human_oracles.py`](../test_human_oracles.py) run in CI on every push and PR.

## Fixed-book T2 reference for review

[`t2_backtest_oracle.py`](t2_backtest_oracle.py) is an AI-assisted NumPy reference
derived from the original fixed-notional research model. Its financial assumptions
are open for human review. All T2 examples and tests here use synthetic data.

```python
from tests.oracles.t2_backtest_oracle import oracle_t2_backtest

out = oracle_t2_backtest(
    weights=[[0.0], [1.0]], close=[[10.0], [13.0]],
    open_prices=[[10.0], [11.0]], vwap=[[10.0], [12.0]],
    booksize=110.0, sizing_price="open", execution="vwap",
)
# Buy 10 shares at 12. Cash is -10, inventory is 130, NAV is 120.
```

Pass **execution-date** weight fractions with a flat first row. Shift close-derived
signals once upstream. Each target value equals weight times fixed booksize.
The model allows fractional shares, shorts and negative cash without financing
charges. It assumes all prices share one adjustment basis.

| `sizing_price` | Allowed `execution` | Interpretation |
|---|---|---|
| `prev_close` | `open`, `vwap`, `close` | Size from the last closing mark before the session. |
| `open` (default) | `vwap` (default), `close` | Observe the open first. Use a subsequent trading window for VWAP. |
| `continuous` | `vwap` | Assume exact target amounts can be executed throughout the VWAP window. |

The caller supplies trading states available at the simulated decision point.
A suspended name keeps its shares and prior mark. A limit blocks one direction.
Locked exposure consumes the corresponding long or short budget before the
remaining targets are scaled proportionally. A skipped rebalance holds shares
and still marks them to market. An active zero target requests an exit.

The ledger debits trades and side-specific costs on actual fill notional.
Daily PnL is the change in cash plus the change in closing inventory value.
`ret` and two-sided `turnover` divide by the fixed book. NAV is in currency.
For partial-investment long-only T2 reports, compare currency PnL and NAV because
the reported daily return uses invested assets. Quantile series report normalized
NAV over the active period.

**Known budget edge case.** In `test_pinned_long_can_exhaust_budget_and_force_other_exit`,
60 of a 100 book is locked and the long target falls to 50. The reference and
signed kernel sell the other 40. At the time of review the long-only kernel with
`allow_cash=True` keeps it when its scale is nonpositive. A subsequent 10% gain
on that holding produces final NAVs of 100 and 104 respectively.

Run `python -m pytest tests/test_t2_backtest_oracle.py` from `py-alfars/` and
`cargo test -p alfars-executor --test t2_open_vwap` from the workspace root.
Both check the same [hand calculation](../../../crates/alfars-executor/tests/t2_open_vwap.json).
The optional [VectorBT test](../test_account_backtest_vectorbt.py) uses
[`requirements-vectorbt.txt`](../requirements-vectorbt.txt) and independently
converts target values into shares under ample cash. Absolute tolerances are
`1e-12` for shares and returns and up to `1e-10` for currency.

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
| `t1_backtest_oracle.py` | `alfars-executor` (pure-NumPy/stdlib offline T+1 two-leg NAV & suspension-freeze carry, CN A-share & CB PIT statutory fee schedules & board limit bands, continuous & integer-lot `floor`/`nearest`/`greedy_topup` compounding NAV settlement with `sell_before_buy`, exact 16-iteration brokerage-only `min_commission`, `sqrt_impact`, signed shorting & contract multipliers, plus snapshot sweep & price-time FIFO MBO `LimitOrderBook` replay; zero `scipy`/`pandas`/`sklearn`/`cvxpy`/`clarabel`/`lightgbm`/`vectorbt`) | Active (`tests/test_human_oracles.py`) |
| `diag_stats_oracle.py` | `alfars-diag` (pure-NumPy/stdlib offline 6-family ex-post diagnostics oracle: `-0.0`-safe average-tie Spearman Rank IC & Newey-West/Bartlett HAC, NaN-safe BH/BY step-up FDR, `math.erfc`/bisection Deflated Sharpe Ratio, exact `itertools.combinations` CSCV-PBO, multi-granularity PM tearsheet + underwater episodes + strictly causal expanding-quantile vol regimes, and quantile bucket assignment / decile geometry / Patton-Timmermann MR stationary bootstrap; zero `scipy`/`statsmodels`/`pandas`/`polars`/`sklearn`/`cvxpy`/`clarabel`/`lightgbm`/`alfars`) | Active (`tests/test_human_oracles.py` & `tests/test_diag_core.py`) |
| `audit_governance_oracle.py` | `alfars-audit` (stdlib-only offline 4-family L3 governance & audit oracle: post-trade gross plan-vs-fills reconciliation & fail-closed slippage bps, L1 `AFWAL001`/`WFRM` SHA-256 hash-chained WAL builder/verifier + tamper/torn-tail helpers, big-endian domain-separated SHA-256 `factor_decision`/`family_decision` digest & 1-based replay verifier matching all 6 FIPS golden vectors, plus UTC `covers(period, at)` boundary projection and F-14 dual-control exchange approval validation; zero `numpy`/`scipy`/`pandas`/`polars`/`alfars`) | Active (`tests/test_audit_core.py`) |
| `warehouse_registry_oracle.py` | `alfars-warehouse` (stdlib-only offline 4-family L3 passive research artifact registry oracle: big-endian SHA-256 `ArtifactClosureId` derivation with `materialized_cache_hint` exclusion & single-field tamper checks, 11-field `PromotionReceipt` digest & binding verification, L3 Mark reachable digest union + L1 Phase-1 `lstat` no-follow sweep & `<root>/staging/` isolation, plus 7 declarative catalog SHA-256 identity formulas, cumulative `M_cum` + NaN-safe BH/BY FDR, `math.erfc` statistical power, and 6-state lifecycle transitions; zero `numpy`/`scipy`/`pandas`/`polars`/`pyarrow`/`alfars`) | Active (`tests/test_warehouse_core.py`) |
| `mining_gp_oracle.py` | `alfars-mine` (stdlib-only offline 5-family L3 expression mining oracle: masked 64-bit `xorshift64*` with `0x9E37_79B9_7F4A_7C15` zero-state guard & `b"alfars.mine-gp-seed\0"` seed derivation, canonical `MineRunRequest` SHA-256 fingerprint & 5-stage overflow-checked peak-byte allocation model with exact-cap fixed-point check, independent recursive-descent expression grammar parser enforcing operator/field closure & depth precedence, two-pass `pearson_corr_opt` + 1-session lagged Rank IC + lexicographic `\|corr\| >= 0.95` numeric clustering & top-$K$ shortlist ranking/confidence tiering, plus IEEE-754 bit-exact recommendation resolution & 3-state CAS Provider V2 checkpoint protocol; zero `numpy`/`scipy`/`pandas`/`polars`/`pyarrow`/`alfars`) | Active (`tests/test_mine_core.py`) |
| `lab_orchestration_oracle.py` | `alfars-lab` (stdlib-only offline 4-family L3 session orchestrator oracle: `TrialLedger` conservative NaN-penalized BH/BY-FDR + pairwise date-aligned correlation + pure-Python cyclic Jacobi `n_eff_eigen`/`n_eff_corr` + Bailey-Lopez de Prado cumulative DSR + OOS firewall & irreversible `TestUnseal`, `FactorBoard` RFC 9112 `Host` DNS-rebinding allowlist + IPv6 bracket normalization + 16 KiB header framing & raw TCP security probe matrix, desensitized `ml_bundle` CS transforms + `SplitMix64` Fisher-Yates bijection + PIT `purge_gap >= horizon + 1` + `.npy` v1.0 codec + little-endian SHA-256 `bundle_id` + zero-PII/`0o600` & inverse-scatter de-anonymization, plus budget-aware factor chunk planning + canonical `PipelineSpec` JSON/SHA-256 + epoch cutoff/generation stain + zero-disk PIT truncation parity `tol = 0.0`; zero `numpy`/`scipy`/`pandas`/`polars`/`pyarrow`/`alfars`) | Active (`tests/test_lab_core.py`) |
| `distributed_coordination_oracle.py` | `alfars-distributed` (strictly stdlib-only offline 5-family L3 distributed coordination oracle: all 19 domain-separated canonical SHA-256 identity tags + 15-bound `DistributedTaskLimits` + worker compatibility policy + 43-byte canonical unpadded base64url credential & full-roster branchless constant-time auth, zero-`reqwest` loopback `http://` URI parser + $O(N)$ incremental `\r\n\r\n` header framing + exact endpoint allowlists + 19-code HTTP status matrix + live raw-TCP security probes against `CoordinatorServerHandle`, single-authority `coordinator_generation` reopen + monotonic lease expiration + 7-level fencing precedence + physical `FinalHoldout` isolation + worker `active -> draining -> offline` / re-registration FSM, mining wave lifecycle + checkpoint monotonicity/idempotency + `ResultReplay` vs. `nondeterministic_result`/`invalid_result` abort + CoW rollback, and fail-closed deterministic coordination audit replay across all 16 `ResearchCoordinationAuditKind` variants [10 unique / 6 repeatable] cross-checked against `alfars.replay_coordination_audit`; zero `numpy`/`scipy`/`pandas`/`polars`/`pyarrow`/`requests`/`httpx`/`alfars`) | Active (`tests/test_distributed_core.py`) |
| `alpha_zoo_oracle.py` | `alfars-expr` / `alfars-strat` / `alfars-book` / `alfars-executor` (independent recursive-descent parser & 120-digit `Decimal` + pure-NumPy evaluator covering all 450 Alpha158/Alpha101/Alpha191 factors, plus E2E equal-weight/rank-average synthesis, independent `clarabel`/pure-NumPy ADMM QP weights, and T+1 NAV compounding parity; zero `alfars` imports) | Active (`tests/test_alpha_zoo_parity.py` & `examples/03_akshare_alpha_zoo_e2e.py`) |
| `expr_parser_oracle.py` | `alfars-expr` (strictly stdlib-only independent recursive-descent lexer, parser, S-expression normalizer, closed-grammar validator, and SSA `let`-program inliner gating Rust's explicit-stack Pratt worklist parser across operator precedence/associativity, alias & infix↔call canonicalization, negative rejection matrices, metamorphic invariance, `let` evaluation parity, and multi-factor CSE batch parity; zero `alfars`/`numpy`/`scipy`/`pandas`/`polars`/`pyarrow`) | Active (`tests/test_expr_parser_oracle.py`) |

Existing specialized reference oracles cover targeted regression invariants across L2 crates: `daily_styles_reference.py`, `pure_style_portfolios_reference.py`, and `zero_liquidity_reference.py` (`alfars-risk`), `controlled_opt_reference.py` (`alfars-book`), `suspended_positions_reference.py` (`alfars-risk` / `alfars-book`), and `controlled_exchange_reference.py` (`alfars-executor` share-exchange conservation).
