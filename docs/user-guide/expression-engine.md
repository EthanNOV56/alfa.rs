# Expression Engine (`alfars-expr`)

`alfars-expr` compiles declarative factor strings into a checked, deduplicated DAG and evaluates them over dense `(T × N)` instrument panels.

## Compilation Pipeline

1. **Parsing & Type/Frequency Checking (`ast.rs`, `registry.rs`)**:
   - Parses multi-statement SSA-style or nested expressions (e.g. `cs_zscore(ts_delta(close, 20) / ts_delay(close, 20))`).
   - Validates operator arity, parameter bounds (window length `>= 1`), and input frequency compatibility against `OperatorRegistry::platform()`.
2. **Canonicalization & CSE (`eval.rs`)**:
   - Normalizes commutative/structural forms into a deterministic canonical key.
   - Deduplicates shared sub-expressions across a single formula and across multi-factor batch evaluations (`eval_many`), keeping intermediate allocation bounded by the active live-slot frontier.
3. **Warmup Analysis**:
   - Statically computes the minimum valid observation window (`minimum_observations`, recursive vs. finite) so downstream backtests and optimizers know exact valid start indices.

## Kernel Families (`kernels.rs`)

- **Time-Series Rolling (`ts_*`)**: `ts_mean`, `ts_std`, `ts_sum`, `ts_min`, `ts_max`, `ts_delta`, `ts_delay`, `ts_rank`, `ts_corr`, `ts_cov`, `ts_decay_linear`, `ts_ewm_mean`, `ts_argmax`, `ts_argmin`.
  - Uses O(1)-amortized ring/monotone-deque algorithms where numerically stable, with strict NaN/missing-mask propagation.
- **Cross-Sectional (`cs_*`)**: `cs_rank`, `cs_zscore`, `cs_demean`, `cs_winsorize`, `cs_ols_resid` (QR-based paired cross-sectional OLS).
  - Respects per-day **universe participation masks** so out-of-universe instruments never distort cross-sectional means, standard deviations, or ranks.
- **Elementwise & Conditional**: arithmetic, `log`, `abs`, `sign`, `pow`, `clip`, `min`, `max`, `if(cond, a, b)`.
- **Exact Summation (`kernels.rs`)**: 35-limb IEEE-754 binary superaccumulator (`EXACT_SUM_LIMBS = 35`) with round-to-nearest-even for order-independent reductions.

## Numerical Policy
- No silent epsilon injection into denominators unless explicitly requested by the formula.
- Division by zero or invalid domain inputs (e.g., `log(x <= 0)`) propagate `NaN` / explicit missingness rather than silently clamping.
- Operator outputs are cross-checked against independent pure-Python NumPy/SciPy reference oracles (`tests/oracles/`).
