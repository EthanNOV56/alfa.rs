# Expression Engine & Open-Source Alpha Zoo (`alfars-expr`)

`alfars-expr` compiles declarative factor formulas into validated, deduplicated execution DAGs and evaluates them deterministically over dense `(T × N)` instrument panels in Rust — with zero disk I/O, strict point-in-time (PIT) masking, and high-precision rolling/cross-sectional kernels.

## Quickstart: Custom Formulas & 450 Built-In Alpha Zoo Factors

Evaluate custom expressions or load canonical open-source catalogs (`"alpha158"`, `"alpha101"`, `"alpha101_pv"`, `"alpha191"`, `"alpha191_pv"`, or `"all"` for all **450** factors) through the cross-factor common-subexpression elimination (CSE) batch engine (`eval_many_raw` / `eval_many`):

```python
import numpy as np
import pandas as pd
import alfars as al
from alfars.alpha_zoo import get_catalog

# [SYNTHETIC] Daily OHLCV + group panel (12 assets x 90 business days)
rng = np.random.default_rng(7)
dates = pd.bdate_range("2024-01-02", periods=90).strftime("%Y-%m-%d").tolist()
codes = [f"SYN{i:03d}" for i in range(12)]
close = 10.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, size=(len(dates), len(codes))), axis=0))
open_ = close * np.exp(rng.normal(0.0, 0.004, size=close.shape))
high = np.maximum(open_, close) * 1.01
low = np.minimum(open_, close) * 0.99
vwap = 0.5 * (high + low)
volume = rng.lognormal(12.0, 0.4, size=close.shape)
industry = np.broadcast_to(np.array([(i % 3) + 1 for i in range(len(codes))], dtype=float), close.shape)

df = pd.DataFrame(
    {
        "trade_date": np.repeat(dates, len(codes)),
        "ts_code": np.tile(codes, len(dates)),
        "open": open_.ravel(),
        "high": high.ravel(),
        "low": low.ravel(),
        "close": close.ravel(),
        "vwap": vwap.ravel(),
        "volume": volume.ravel(),
        "industry": industry.ravel(),
    }
)

custom_exprs = {
    # [0, 1] centered rank vs (0, 1] pandas-aligned percentile rank
    "mom_rank_01": "cs_rank(ts_delta(close, 20) / ts_delay(close, 20))",
    "mom_rank_pct": "cs_rank_pct(ts_delta(close, 20) / ts_delay(close, 20))",
    # Exponential-decay moving average (Alpha191 WMA style)
    "ema_ret_10d": "ts_decay_exp(returns(close), 10, 0.85)",
    # 3-valued NaN-propagating comparison (safe against pre-IPO / suspended NaNs)
    "up_day_ratio_10d": "ts_cond_mean(1.0, lt3(open, close), 10)",
    # Within-industry neutralization
    "ind_neu_mom": "group_neutralize(returns(close), industry)",
}

with al.AlfarsLab.from_dataframe(df, cutoff=dates[-1], data_range=(dates[0], dates[-1])) as lab:
    # Single-pass cross-factor CSE evaluation returns raw (T, N) NumPy arrays
    raw = lab.factor.eval_many_raw(custom_exprs)
    print("Custom factors evaluated:", raw["succeeded"], "failed:", raw["failed"])

    # Evaluate all 158 Microsoft Qlib Alpha158 factors in one CSE batch
    a158 = lab.factor.eval_many_raw(get_catalog("alpha158"))
    print("Alpha158 evaluated:", a158["succeeded"], "shape:", a158["values"]["KMID"].shape)
```

> **Batch evaluation tip (`eval_many_raw` vs. `eval_many` vs. `Pipeline`)**: When evaluating dozens or hundreds of factors (such as Alpha158/101/191), pass them together in one dict to `lab.factor.eval_many_raw(...)`, `lab.factor.eval_many(...)`, or `al.Pipeline(factors=...)`. The cross-factor CSE DAG automatically deduplicates shared subtrees (such as `returns(close)`, `ts_delay(close, 1)`, or `ts_mean(volume, 20)`) across all expressions in a single pass.

## Critical Rank Semantics: `cs_rank` / `ts_rank` vs. `cs_rank_pct`

A frequent source of subtle discrepancies when translating formulas from Pandas or WorldQuant Alpha101 / Guotai Junan Alpha191 papers is the difference between `[0, 1]` min-max ranking and `(0, 1]` percentile ranking:

| Operator | Formula (over $N$ finite values, 1-based average tie rank $\bar{r}$) | Range ($N \ge 2$) | Singleton ($N = 1$) | Typical Use |
|---|---|---|---|---|
| `cs_rank(x)` / `ts_rank(x, w)` | $(\bar{r} - 1) / (N - 1)$ | **`[0.0, 1.0]`** | **`0.5`** | Symmetric cross-sectional / rolling ranking centered at `0.5` |
| `cs_rank_pct(x)` | $\bar{r} / N$ | **`(0.0, 1.0]`** | **`1.0`** | Matches `pandas.Series.rank(pct=True)` and Alpha101 / Alpha191 `rank(...)` |

- Ties always receive the exact **average rank** (e.g., two tied minimum values out of 4 get $\bar{r} = 1.5$, yielding `0.1667` under `cs_rank` and `0.375` under `cs_rank_pct`).
- For descending order, use `cs_rank_desc(x)`. For exact discrete quantile buckets (`1..=k`), use `cs_qbucket(x, k)`.

## Built-In Operator Families

- **Time-Series Rolling (`ts_*`)**:
  - Moments & deltas: `ts_mean`, `ts_sum`, `ts_std`, `ts_min`, `ts_max`, `ts_delta`, `ts_delay`, `ts_rank`, `ts_quantile`, `ts_mad`, `ts_skew`, `ts_kurt`, `ts_count`, `returns`.
  - Regression & dependence: `ts_corr`, `ts_cov`, `ts_slope`, `ts_rsquare`, `ts_resi`, `ts_ols_slope`, `ts_ols_intercept`, `ts_regbeta`, `ts_regresi`.
  - Decay & extremes: `ts_decay_linear`/`ts_wma`, **`ts_decay_exp(x, w, decay[, min_samples])`** (exponential decay `decay^k`), `ts_argmax`/`highday`, `ts_argmin`/`lowday`, `ts_product`, **`ts_cumprod`**, `ts_cummax`, `ts_cummin`, `cumsum`.
  - **Conditional rolling (`ts_cond_*`)**: `ts_cond_count`, `ts_cond_sum`, `ts_cond_mean`, `ts_cond_std`, `ts_cond_max`, `ts_cond_min` (aggregate `val` over rolling window `w` only on bars where `cond` is true, e.g., `ts_cond_mean(volume, close > open, 20)`).
- **Exponential Moving (`ewm`)**: `sma`, `ema`, `ts_ewm_mean`, `ts_ema_var`.
- **Cross-Sectional (`cs_*`)**: `cs_rank`, `cs_rank_pct`, `cs_rank_desc`, `cs_rank_min_percentile`, `cs_qbucket`, `cs_count`, `cs_zscore`, `cs_scale`, `cs_winsor`, `cs_cap_neu`, `cs_mean`, `cs_sum`, `cs_min`, `cs_max`, `cs_median`, `cs_quantile`, `cs_ols_{slope,intercept,fitted,residual}`, `cs_regresi`, `cs_band`, `cs_top_k`.
- **Group Cross-Sectional (`group_*` & `cs_orth`)**: **`group_neutralize`** (alias `group_demean`, computes `x - group_mean(x, group)`), `group_mean`, `group_std`, `group_zscore`, `group_median`, `group_pct`, `group_rank`, grouped cross-sectional regression residuals, and **variadic `cs_orth(y, group_key, x1, x2, ...)`** (Frisch-Waugh-Lovell within-group demeaning followed by two-pass weighted Modified Gram-Schmidt projection orthogonal to arbitrary covariates `x1..xk`, handling collinear covariates cleanly).
- **3-Valued PIT-Safe Comparisons (`lt3`, `le3`, `gt3`, `ge3`, `eq3`, `ne3`)**:
  - Standard 2-valued operators (`<`, `<=`, `>`, `>=`) emit `0.0` when an operand is `NaN` (matching IEEE boolean semantics). Inside an outer cross-sectional operator like `cs_rank_pct(...)` or a decay window, turning pre-IPO or suspended `NaN`s into `0.0` can leak future IPO cardinality into surviving stocks.
  - **Use `lt3(a, b)`, `le3(a, b)`, `gt3(a, b)`, `ge3(a, b)`, `eq3(a, b)`, `ne3(a, b)`** whenever you want `NaN` on either operand to propagate cleanly as `NaN` (used in `alpha062` and `alpha092` to guarantee `audit_truncation(..., tol=0.0)` zero drift on real IPOs).
- **Session-Isolated Multi-Level LOB OFI & Trade Imbalance (`alfars-expr::kernels::lob_ofi`)**: Exchange-agnostic multi-level Order Flow Imbalance (CKS 2014 / CCZ 2023), depth-normalized MLOFI, and trade imbalance over `SessionSegment` / `IntradayBarAxis` grids — isolating every session independently (zero cross-session deltas or jumps), filtering crossed/limit-locked L1 quotes (`bid1 > 0 && ask1 > 0 && ask1 > bid1`), sanitizing empty deep ask levels with `(+inf, 0.0)` so full depletion above the ceiling emits buy OFI `+Q_prev` rather than a spurious price drop to `0`, filtering `price > 0 && qty > 0` cancel ticks, and supporting exact compounded bar resampling (`LobOfiOutput::resample`) matching direct multi-bar returns to `< 1e-11`. Exposed end-to-end via `IntradayResearchLab`.
- **Elementwise, Conditional, Calendar, Microstructure & Pricing**: arithmetic, `fma`, `log`, `log10`, `exp`, `sqrt`, `abs`, `sign`, `pow`/`power`, `normal_cdf`, `min`, `max`, `where(cond, a, b)` / `if(cond, a, b)`, `fill_nan(x, fallback)`, string matching (`startswith`, `endswith`, `contains_str`, `str_slice`), causal `1D → 1W/1M/1Q` calendar resampling, peer-graph/microstructure transforms, and scalar option/bond/Merton pricing delegated to `alfars-finmath`.

## Built-In Open-Source Alpha Zoo (`alfars.alpha_zoo`)

`alfars.alpha_zoo` exposes **450** canonical open-source expressions mirrored string-for-string between Rust and Python:

| Catalog Key (`get_catalog(key)`) | Factors | Required Fields |
|---|---:|---|
| `"alpha158"` | 158 | `open`, `high`, `low`, `close`, `vwap`, `volume` |
| `"alpha101_pv"` (`"alpha101_price_volume"`) | 82 | OHLCV + `vwap`, `amount` |
| `"alpha101_industry"` | 19 | OHLCV + `vwap`, `industry`, `cap` |
| `"alpha101"` | 101 | All Alpha101 (`82` PV + `19` industry/cap) |
| `"alpha191_pv"` (`"alpha191_price_volume"`) | 186 | OHLCV + `vwap`, `amount` |
| `"alpha191_benchmark"` | 5 | OHLCV + `benchmark_open`, `benchmark_close` |
| `"alpha191"` | 191 | All Alpha191 (`186` PV + `5` benchmark) |
| `"all"` | 450 | All three families combined |

## PIT Participation, Causality & Numerical Guarantees

- **Three-Stage Participation Masking**: Time-series operators run mask-free over full instrument history so newly admitted universe entrants retain valid lookback windows; cross-sectional and group operators evaluate strictly over each date's active PIT members (failing closed if valid members fall below `min_count`); output finalization masks non-members to `NaN` (`MissingReason::NotInUniverse`).
- **Causal Single-Session Lag**: `lab.factor.eval(...)` and `Pipeline` automatically lag evaluated factors by one trading session (`t - 1 -> t`) before backtesting or optimization, preventing day-`t` close information from driving day-`t` open/VWAP fills. (Use `eval_raw` / `eval_many_raw` when inspecting unlagged raw factor matrices.)
- **Forward-Label Firewall**: Standard factor evaluation rejects forward-looking operators (`fwd_ret`, etc.); forward labels are permitted exclusively inside supervised modeling targets (`LinearSpec`, `LgbmSpec`, `OnlineExpertSpec`).
- **High-Precision Numerics & Fail-Closed Hygiene**: Rolling and cross-sectional sums, moments, and regressions are backed by exact superaccumulators, certified 106-bit Double-Double arithmetic, and equilibrated QR / exact OLS solvers — preventing catastrophic cancellation on flat-price ties without silent epsilon hacks or silent ridge regularization. Out-of-domain operations emit `NaN`, and unexpected `±Inf` fails closed.
- **Independent Verification**: All 450 Alpha Zoo factors and core operators are verified offline against independent zero-`alfars` pure-Python/Decimal reference oracles (`py-alfars/tests/test_expr_semantics.py`, `py-alfars/tests/test_alpha_zoo_parity.py`, `py-alfars/tests/oracles/alpha_zoo_oracle.py`).
