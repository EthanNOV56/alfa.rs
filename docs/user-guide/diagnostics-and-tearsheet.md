# Diagnostics, Multiple Testing, Factor Board & PM Tearsheet (`alfars-diag`)

`alfars-diag` is the workspace's read-only, pure-compute ex-post analytics engine. It evaluates realized factor predictive power, multiple-testing selection bias, quantile/decile geometry, and multi-granularity portfolio manager (PM) tearsheets with zero disk I/O and zero look-ahead leakage.

---

## 1. Cross-Sectional Rank IC & Newey-West HAC (`alfars.evaluate_rank_ic`)

`alfars.evaluate_rank_ic` evaluates cross-sectional Spearman Rank IC directly on 2D `(T, N)` (or single-session 1D `(N,)`) NumPy arrays or nested Python sequences without instantiating `AlfarsLab`:

```python
import numpy as np
import pandas as pd
import alfars as al

# [SYNTHETIC] 60 business days x 30 assets with planted positive IC
rng = np.random.default_rng(42)
T, N = 60, 30
factor = rng.normal(0.0, 1.0, size=(T, N))
fwd_ret = 0.008 * factor + rng.normal(0.0, 0.02, size=(T, N))
dates = pd.bdate_range("2024-01-02", periods=T).strftime("%Y-%m-%d").tolist()

res = al.evaluate_rank_ic(
    factor,
    fwd_ret,
    lag=4,           # Newey-West/Bartlett HAC truncation lag (>= 0)
    horizon=5,       # Holding horizon for ann_icir = (mean / std) * sqrt(252 / horizon)
    oos_start="2024-02-15",
    dates=dates,
)

print(res["mean_ic"], res["icir"], res["ann_icir"])
print(res["t_stat"], res["t_stat_hac"], res["hac_se"], res["hac_p_value"])
print(res["scored_days"], res["pos_rate"], res["rank_autocorr_lag1"])
print(res["is_summary"], res["oos_summary"])
```

Key statistical invariants:
- **Tie & signed-zero canonicalization**: `-0.0` and `+0.0` tie identically before 1-based exact average ranking; small-magnitude signals (down to `1e-14`) are scale-invariant.
- **Pairwise-finite filtering**: non-finite cells are dropped pairwise per row; rows with `< 2` valid pairs (or constant cross-sections) emit `NaN` in `daily_ic` and are excluded from `scored_days`.
- **Fail-closed asymptotic Newey-West/Bartlett HAC**: uses `1 / n` autocovariance normalization with Bartlett weights `w_k = 1 - k / (lag + 1)` and returns `hac_failure` (`"InsufficientObservations"`, `"ZeroStandardError"`, `"MaterialNegativeLongRunVariance"`, or `"InvalidInput"`) with `NaN` inference fields rather than silently reporting bogus significance.
- **Lag-1 rank autocorrelation**: `rank_autocorr_lag1` measures day-over-day cross-sectional signal persistence (a direct proxy for signal turnover).

### Batch Orthogonalized Rank IC (`lab.factor.orth_ic_batch` / `BatchOrthIcReport`)

To measure incremental factor IC strictly orthogonal to existing style or benchmark exposures across multiple horizons in one parallel pass:

- Builds a shared per-date Frisch-Waugh-Lovell (FWL) orthonormal basis $Q_t$ via two-pass Modified Gram-Schmidt (re-orthonormalizing on exact observed subsets $S_{t,k,h}$ when partial missingness occurs and discarding collinear noise at $\|v_{\text{orth}}\|_2 \le 10^{-11}\|v\|_2$).
- Enforces `lag_sessions == 1` fail-closed on every candidate and basis factor and aligns forward returns causally by execution timing (`close[t - 1 + h] / close[t - 1] - 1` for `"close"`; `P[t + h] / P[t] - 1` for post-decision fields such as `"open"` or `"vwap"`).
- Evaluates Rayon-parallel (`1T == NT` deterministic) multi-horizon Rank IC, Newey-West/Bartlett HAC inference, and Benjamini-Hochberg FDR $q$-values under `effective_cutoff <= lab.cutoff`.

### Econometric Attribution & Ex-Post Regression (`alfars-diag::regression`)

Five stateless, pure-Rust diagnostic primitives backed by `StatOxide 0.7.0` (`so-reg`, `so-panel`) run directly on NumPy arrays:

- **`alfars.evaluate_factor_attribution(returns, factor_returns, factor_names, hac_lags, annualization_factor)`**: Multivariate OLS regression (`returns = alpha + sum_j beta_j * factor_j + u`) with homoskedastic OLS and small-sample-corrected Bartlett Newey-West HAC standard errors (`sqrt(n / df_resid)` matching `statsmodels`), full-rank enforcement, and interior-NaN contiguity guard when `hac_lags > 0`.
- **`alfars.evaluate_r2_oos(y_true, y_pred, zero_benchmark=True)`**: Campbell-Thompson out-of-sample $R^2$ against either a zero benchmark or sample-mean benchmark.
- **`alfars.evaluate_within_fe_ols(x, y, group_ids, min_obs=2)`**: Absorbed one-way within-group fixed-effects OLS (`so_panel::FeOlsModel`) with exact $\text{df}_{\text{within}} = N_{\text{eff}} - G - 1$ Student-$t$ inference and per-group anchor-shifting for exact shift/scale invariance up to $10^{13}$ / $10^{-13}$.
- **`alfars.fit_binned_power_law(x, y, n_bins=10)`**: Quantile-binned log-log OLS slope, standard error, and $R^2$ (e.g., market-impact or volatility scaling laws).
- **`alfars.decompose_long_short_legs(long_returns, short_returns, hedge_returns=None, hedge_ratio=1.0)`**: Exact long-leg, short-leg, and hedge-basis return attribution.

---

## 2. Multiple-Testing Governance (`alfars.evaluate_multiple_testing` & `TrialLedgerConfig`)

Searching across many candidate factors or strategy variants inflates naive p-values and backtest Sharpe ratios. `alfars.evaluate_multiple_testing` provides three stateless, pure-Rust governance estimators in one entrypoint:

```python
import numpy as np
import alfars as al

# [SYNTHETIC] Multiple-testing governance demo
rng = np.random.default_rng(7)
raw_p = [0.001, float("nan"), 0.04, 0.03, 0.50]
strat_daily = rng.normal(0.001, 0.01, size=120)
# 2D (T, N) aligned periodic return matrix across N >= 2 candidate strategies
candidates = rng.normal(0.0002, 0.011, size=(64, 5))
candidates[:, 0] += 0.002

mt = al.evaluate_multiple_testing(
    pvalues=raw_p,
    method="by",                # "bh" (Benjamini-Hochberg) or "by" (Benjamini-Yekutieli)
    returns=strat_daily,
    n_trials=25,                # Effective trial count for DSR
    sr_trials_std_ann=0.8,      # Cross-trial annualized Sharpe dispersion (defaults to 1.0)
    periods_per_year=252.0,
    strategy_returns=candidates,
    n_subperiods=8,             # Even integer >= 2; requires T >= 2 * n_subperiods
    max_combos=2000,            # Exhaustive C(S, S/2) when <= max_combos, else seeded sample
    seed=42,
)

print("BY q-values:", mt["qvalues"])   # NaN slots preserved; p <= q_bh <= q_by <= 1
print("DSR:", mt["dsr"])               # dsr, sr_ann, sr_benchmark_ann, skew, excess_kurtosis
print("CSCV-PBO:", mt["pbo"])          # pbo, logit_median, logit_mean, n_combos
```

- **BH vs. BY Step-Up FDR**: BH controls False Discovery Rate under independence/PRDS; BY multiplies by the harmonic factor $H_m = \sum_{k=1}^{m} 1/k$ for arbitrary cross-factor dependence. Non-finite p-values remain `NaN` at their original indices.
- **Deflated Sharpe Ratio (DSR, Bailey & López de Prado 2014)**: adjusts observed Sharpe for non-normal skewness/excess kurtosis and the expected maximum null Sharpe $\text{SR}^*$ across `n_trials`.
- **CSCV-PBO (Bailey et al. 2015/2017)**: tail-aligns `strategy_returns` (`(T, N)`) into `n_subperiods` equal blocks, evaluates balanced in-sample / out-of-sample splits, and reports the probability that the in-sample winner ranks at or below the OOS median (`logit <= 0`).
- **Cross-session ledger governance (`TrialLedgerConfig`)**: attach `al.TrialLedgerConfig(store_dir=..., mode="record", asset_class="cn_ashare", is_val_max_date="2024-12-31")` to `AlfarsLab` to persist cumulative factor (`FactorLedgerReport`) and strategy (`StrategyLedgerReport`) trial counts (`m_cum`, `n_eff`, `bh_q_cum`, `by_q_cum`, `dsr_cum`) safely across concurrent research sessions. Failed/NaN trials still count toward the honest cumulative denominator $m_{\text{cum}}$, OOS writes past `is_val_max_date` fail closed with `LookaheadError`, and `record_test_unseal` writes irreversible audit entries without leaking Test metrics.

---

## 3. Declarative `FactorWarehouse` & Offline Factor Board (`python -m alfars board`)

Track factor hypotheses, cumulative FDR decisions, IC decay, peer correlations, and falsified graveyard entries in a local directory — then browse them in a **zero-CDN, read-only, Train-only** local web viewer:

```python
import alfars as al

# 1. Bind a warehouse directory inside a research session and evaluate candidates
lab.configure_factor_warehouse(
    "./.factor_warehouse",
    asset_class="cn_equity",
    is_val_max_date="2024-06-30",   # OOS firewall: prevents holdout metrics from entering the board
    fdr_method="bh",
    fdr_alpha=0.05,
    groups=5,
    ic_horizon=5,
)

report = lab.factor.test_batch(
    [
        al.FactorCandidate(
            "mom_20d",
            "cs_zscore(ts_delta(close, 20) / ts_delay(close, 20))",
            pillar="momentum",
            hypothesis="20-day cross-sectional price continuation",
            tags=["price", "momentum"],
        ),
        al.FactorCandidate(
            "low_vol_20d",
            "cs_zscore(-ts_std(returns(close), 20))",
            pillar="volatility",
            hypothesis="Low realized volatility defensive premium",
            tags=["volatility"],
        ),
    ]
)

# 2. Inspect offline without opening market data, or export a standalone Markdown / HTML report
wh = al.FactorWarehouse.open_readonly("./.factor_warehouse", asset_class="cn_equity")
print(wh.summary())
md_report = wh.export_catalog(format="markdown")
```

Launch the interactive read-only local Factor Board from the terminal (or programmatically via `al.FactorWarehouse.serve("./.factor_warehouse", port=8765, open_browser=True)`):

```sh
python -m alfars board --store-dir ./.factor_warehouse --port 8765 --open-browser
```

The Factor Board binds to `127.0.0.1` by default, serves read-only `GET`/`HEAD` requests only (rejecting mutations with `405`), groups factors by research pillar instead of an overfitted single-metric leaderboard, and enforces the Train-only OOS firewall.

---

## 4. Quantile & Decile Diagnostics (`QuantileReport` & `QuantileReportCollection`)

Evaluate cross-sectional monotonicity, turnover, and long-only top-quantile excess inside an `AlfarsLab` session:

```python
q_rep = lab.backtest_quantiles(
    factor,
    groups=5,
    min_obs_policy="skip_day",   # "raise" (default) or "skip_day" carry-forward
    mr_bootstrap_reps=500,       # Patton-Timmermann (2010) circular stationary MR bootstrap
    mr_block_len=5.0,
    mr_seed=42,
    return_series=True,
)
print(q_rep["decile_geometry"]["full"])
# Includes spearman_mono, linearity_r2, step_pos_rate, long_share, top_gap, mr_pvalue, mr_studentized_pvalue
sheet = q_rep.plot(title="Momentum 20d", invert="causal")

# Batch multi-factor scoreboard with directional or two-sided BH-FDR
q_coll = lab.backtest_quantiles_many(factors, groups=5)
scoreboard = q_coll.summary_table(sort_by="ann_icir", alternative="two-sided")
best_factor = q_coll.top(1, by="ann_icir")
```

- **Deterministic tie-breaking**: cross-sectional ties canonicalize `-0.0 -> +0.0` and break ties via an FNV-1a/SplitMix64 `(date, symbol)` hash rather than alphabetical ticker order.
- **7-variant `DecileRole` taxonomy**: factors are classified in strict precedence order into `inverted`, `weak`, `head_collapse`, `nonlinear`, `short_screen`, `long_alpha`, or `balanced` from `daily_icir`, `spread_gross_ann`, `top_gap`, `spearman_mono`, and `long_share`.

---

## 5. Institutional PM Tearsheet & Causal Volatility Regimes (`BacktestResult` & `BacktestComparison`)

Every `BacktestResult` (from `lab.backtest(...)`, `lab.benchmark(...)`, or direct construction `al.BacktestResult({...})`) exposes multi-granularity calendar tables, backward-looking rolling metrics, and a 4-layer PM tearsheet:

```python
# 1. Calendar periodic performance ("M" monthly, "W" ISO-weekly, "Y" yearly)
monthly_df = bt.periodic_table("M", benchmark=bm)
weekly_df = bt.periodic_table("W", benchmark=bm)

# 2. Year x Month compounded return matrix with YTD column
cal_matrix = bt.monthly_matrix()

# 3. Strictly backward-looking rolling metrics (window >= 2)
#    rf accepts an annualized scalar float, a per-period float sequence,
#    or a date-keyed Mapping[date | int | str, float] aligned by canonical YYYY-MM-DD date.
rf_by_date = {d: 0.02 / 252.0 for d in bt["dates"]}
rolling_df = bt.rolling_metrics(window=63, benchmark=bm, rf=rf_by_date)

# 4. 4-layer PM tearsheet:
#    Layer 1: win rates, worst month, max losing streak, top-3 drawdown episodes, Ulcer Index
#    Layer 2: ex-best-N CAGR/Sharpe, Sortino, population skew/excess kurtosis, CVaR-95/99, tail ratio, gain-to-pain
#    Layer 3: corr, beta, Jensen alpha, active CAGR, TE, IR, monthly/daily up & down capture,
#             strictly causal expanding-quantile vol regimes (RV_WINDOW=20, zero full-sample lookahead)
#    Layer 4: cash distribution, holdings min/mean/max, return & active return per turnover (bps)
ts = bt.tearsheet(benchmark=bm, rf=rf_by_date, ex_best_days=5, rolling_window=63)

# 5. Multi-strategy comparison table + CSCV-PBO
cmp = al.BacktestComparison.from_results({"s1": bt1, "s2": bt2, "s3": bt3}, benchmark=bm)
pm_table = cmp.summary_table(n_trials=3, rf=rf_by_date, detail="pm")
pbo = cmp.pbo(n_subperiods=8, max_combos=2000, seed=42, rf=rf_by_date)
```

> **Causal Volatility Regimes**: `vol_regime_active_ret` classifies each session `t` into `Low` / `Mid` / `High` volatility strictly using the trailing 20-session benchmark realized volatility and expanding `1/3` and `2/3` quantiles computed exclusively over `rv20[..=t]`. Mutating or shocking future returns beyond `t` leaves every historical regime label bit-identical.

---

## 6. Independent Numerical Verification

All six diagnostic families (Rank IC & dual HAC, BH/BY-FDR & power, DSR via `math.erfc` bisection/Newton inverse CDF, exhaustive/sampled CSCV-PBO, 4-layer PM tearsheet & causal regimes, and quantile bucketing / decile geometry / MR stationary bootstrap) are cross-checked in CI against an independent pure-NumPy/stdlib reference oracle ([`py-alfars/tests/oracles/diag_stats_oracle.py`](../../py-alfars/tests/oracles/diag_stats_oracle.py)) with zero `scipy`, `statsmodels`, `pandas`, `polars`, or `alfars` runtime imports:

```sh
uv run --project py-alfars --no-sync pytest py-alfars/tests/test_diag_core.py py-alfars/tests/test_human_oracles.py -q
```
