# Expression Engine (`alfars-expr`)

`alfars-expr` is a pure-compute, I/O-free, `#![forbid(unsafe_code)]` expression compiler, numerical precision core, and rolling/cross-sectional kernel engine that compiles declarative factor formulas into checked, deduplicated DAGs and evaluates them deterministically over dense `(T × N)` instrument panels.

## Compilation Pipeline

1. **Checked Parsing & AST Normalization (`parser`, `ast`, `operator`)**:
   - Parses single expressions (`parse_checked_expression`) and multi-statement SSA-style programs (`parse_checked_program`) such as `r = ts_delta(1d:close, 20) / ts_delay(1d:close, 20); cs_zscore(r)`.
   - Validates operator arity, parameter domains (e.g., positive integer window lengths), scalar vs. vector channel separation, and frequency compatibility against `OperatorRegistry::platform()`.
   - Provides canonical AST-to-source rendering (`Expr::render_source()`) and deterministic structural keys (`FactorKey`).
2. **Warmup & Partition Analysis (`checked`, `eval::ScalarPartition`)**:
   - `CheckedExpr::warmup_requirements(&OperatorRegistry)` statically computes exact registry-driven lookback windows (`WarmupRequirements`: minimum valid observation index, recursive vs. finite-window classification) so downstream backtests and optimizers know exact valid start rows.
   - `ScalarPartition` slices non-recursive graphs along dates (with transitive lookback overlap) and pure-TS recursive graphs along instruments for bounded-memory execution with bit-exact equivalence to batch evaluation.
3. **Iterative CSE & Bounded-Memory Evaluation (`eval`)**:
   - Evaluates demanded nodes iteratively (zero AST recursion) with eager reference-counted slot release (`scalar_cache_slots`) so peak live matrices stay bounded by the active frontier.
   - Consumes read-only L1 `alfars-data` views (`Panel`, `PanelCore`, `VectorSlice`, `NeighborView`, `EventView`) with zero disk I/O.

## Kernel Families

- **Time-Series Rolling (`ts_*`)**: `ts_mean`, `ts_sum`, `ts_std`, `ts_min`, `ts_max`, `ts_delta`, `ts_delay`, `ts_rank`, `ts_corr`, `ts_cov`, `ts_decay_linear`/`ts_wma`, `ts_argmax`/`highday`, `ts_argmin`/`lowday`, `ts_product`, `ts_quantile`, `ts_mad`, `ts_slope`, `ts_rsquare`, `ts_resi`, `ts_ols_slope`, `ts_ols_intercept`, `ts_regbeta`, `ts_regresi`, `ts_mass_sum`, `ts_mass_selected`, `ts_skew`, `ts_kurt`, `ts_count`, `cumsum`, `returns`.
- **Exponential Moving (`ewm`)**: `sma`, `ts_ewm_mean`, `ts_ema_var` and recursive EWM decay kernels.
- **Cross-Sectional (`cs_*`) & Stateless CS Row Kernels**:
  - Panel operators: `cs_rank`, `cs_rank_desc`, `cs_rank_min_percentile`, `cs_count`, `cs_zscore`, `cs_scale`, `cs_winsor`, `cs_cap_neu`, `cs_mean`, `cs_sum`, `cs_min`, `cs_max`, `cs_median`, `cs_quantile`, `cs_ols_{slope,intercept,fitted,residual}`, `cs_regresi`, `cs_band`, `cs_top_k`.
  - Exact `u128` quantile binning: 0-based Rust API `cs_qcut` (`0..=bins-1`) and unified 1-based DSL operator `cs_qbucket(x, k)` (`1..=k`, delegating directly to `cs_qcut + 1`).
  - Stateless CS row transforms (`kernels::cs`): MAD/Sigma/Quantile winsorization, Frisch-Waugh-Lovell (FWL) weighted group + covariate orthogonalization, and ZScore/Rank/RankGauss standardization (using L0 `alfars_finmath::norm_inv_scalar`), shared across `alfars-expr`, `alfars-strat`, and `alfars-lab`.
- **Group Cross-Sectional (`group_*`)**: `group_mean`, `group_std`, `group_zscore`, `group_median`, `group_pct`, `group_rank`, and grouped cross-sectional regression residuals.
- **Microstructure, Peer Graph & Tail Econometrics**: intraday order-flow/microstructure transforms (`microstructure`), peer-network aggregations (`peer_graph`), and tail/drawdown/econometric rolling kernels (`tail_econ`).
- **Single-Panel Calendar Resampling (`calendar`)**: causal `1D → 1W/1M/1Q` resampling and exchange trading-day counts (`cal_trading_days_between`).
- **Financial Pricing Dispatch (`pricing`)**: delegates scalar option/bond/Merton pricing operators directly to L0 `alfars-finmath` solvers without duplicating math implementations.
- **Elementwise, String & Conditional**: arithmetic, `fma`, `log`, `log10`, `exp`, `sqrt`, `abs`, `sign`, `pow`/`power`, `normal_cdf`, `min`, `max`, comparisons/booleans, `if(cond, a, b)`, and evaluation-local category/symbol string ops (`startswith`, `endswith`, `contains_str`, `str_slice`).

## Numerical Precision Engines

Three dedicated internal precision engines (`numerics/`) back rolling and cross-sectional operators:

- **Exact Dyadic & Superaccumulator (`numerics::exact`)**: 35-limb IEEE-754 binary superaccumulator (`EXACT_SUM_LIMBS = 35`) and exact `BigInt` dyadic arithmetic with round-to-nearest-even for order-independent sums, means, variances, covariances, and products.
- **Certified 106-bit Double-Double (`numerics::dd`)**: certified Double-Double arithmetic with automatic exact `BigInt` fallback for near-one `log` (`[0.5, 2.0]`), small `exp` (`|x| <= 1/16`), and high-precision rolling moments.
- **Equilibrated Householder QR & Bareiss Exact OLS (`numerics::{qr, regression}`)**: column-equilibrated QR decomposition and Bareiss exact determinant solvers for univariate/multivariate rolling and cross-sectional regressions (singular or under-determined windows emit `NaN`, never silent ridge regularization).

## PIT Causality, Participation & Numerical Policy

- **Three-Stage Participation Masking**: Time-series operators run mask-free over full instrument history so new universe entrants retain valid lookback windows; cross-sectional and group operators evaluate strictly over each date's active PIT members (failing closed if valid members drop below `min_count`); output finalization marks non-members as `NaN` with `MissingReason::NotInUniverse` and records the mask fingerprint.
- **Causal Single-Session Lag**: `lag_factor_panel_once` shifts values and membership flags strictly from decision day `t - 1` to `t`, preventing day-`t` EOD membership or halt leakage.
- **Non-Causal Label-Mode Firewall**: Standard `parse_checked_expression` / `parse_checked_program` strictly reject forward-looking label operators (`100%` PIT-safe); forward-looking target labels are admitted exclusively through the explicit AST-backed label syntax guard in `parser` used by supervised training workflows.
- **Fail-Closed Hygiene**: No silent epsilon injection, no silent `±Inf` propagation (`±Inf` emitted by any operator fails closed with `FactorError::Numerical`), and explicit `NaN` / `Missing` propagation on out-of-domain operands (e.g., division by zero, `log(x <= 0)`).
- **Independent Verification**: Operators and precision kernels are verified offline in Rust (`alfars-expr --lib`, integration suites, `expr_operator_expansion`) and cross-checked against independent pure-Python NumPy/Pandas/SciPy oracles (`py-alfars/tests/test_expr_semantics.py`, `tests/oracles/`).
