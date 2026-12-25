# Risk Modeling & Portfolio Optimization (`BookSpec`, `alfars-risk`, `alfars-book`)

Allocation flows unidirectionally from ex-ante risk modeling to single-sleeve book optimization, multi-sleeve rebalance planning, and execution:

`alfars-risk` → `alfars-book` → `alfars-portfolio` → `alfars-executor`

All risk and book engines are pure, stateless, and strictly **ex-ante**: every covariance matrix, style exposure, and optimizer weight on decision day `t` uses information strictly prior to `t`.

---

## 1. `BookSpec` Financial Semantics & Researcher Gotchas

Before tuning optimizer hyperparameters in `al.BookSpec(...)` or `lab.opt.optimize(...)`, keep these five financial conventions in mind — they account for almost every surprising optimizer result in practice:

### 1.1 QP Objective Scaling (`1/2` Factor) & Daily Return Variance Units

`solver="qp"` solves the linearly constrained convex quadratic program via Clarabel (strictly linear `ZeroConeT` / `NonnegativeConeT` cones — deterministic and reproducible):

$$\min_{w} \; \frac{\gamma_{\text{risk}}}{2}(w - \tilde{w}_b)^\top \Sigma (w - \tilde{w}_b) + \frac{\rho_2}{2}\|w - \tilde{w}_b\|_2^2 + \frac{\tau_2}{2}\|w - h_{\text{prev}}\|_2^2 - \alpha^\top w + \tau_1 \|w - h_{\text{prev}}\|_1$$

where $\gamma_{\text{risk}} = \text{risk\_aversion}$, $\rho_2 = \text{regularization\_l2}$, $\tau_2 = \text{turnover\_l2}$, $\tau_1 = \text{turnover\_l1}$, and $\tilde{w}_b$ is `benchmark_weights` when `active_risk=True` (else `0`).

- **Exact `1/2` scaling**: All quadratic terms carry the standard `1/2` factor, so `solver="qp"` with `covariance="none"` matches `solver="kkt"` identically when `regularization_l2 == gamma`.
- **`Sigma` is daily return covariance (NOT annualized!)**: Trailing equity daily return variances are typically around $2 \times 10^{-4}$ to $10^{-3}$ ($\sigma_{\text{daily}} \approx 1.5\%\text{–}3\%$, **not** multiplied by 252).
  - If your `alpha` is a cross-sectional z-score ($\sigma_\alpha \approx 1.0$) or rank in $[-0.5, +0.5]$, `risk_aversion=1.0` produces a variance term $\sim 10^{-4}$ that is dwarfed by $-\alpha^\top w \sim 1.0$. Either scale `risk_aversion` up (e.g., `500`–`5000` for z-scored alpha) or scale `alpha` into expected daily return units (e.g., $\sim 10^{-3}$).

### 1.2 `turnover_l1` Is Priced in Alpha Units

`turnover_l1` ($\tau_1$) multiplies the **two-sided** L1 trade vector $\|w - h_{\text{prev}}\|_1 = 2 \times \text{one-way turnover}$ directly in the same units as $\alpha^\top w$:

- If `alpha` is in **expected daily return** units ($\sim 10^{-3}$), `turnover_l1=0.0005` acts like a 5 bps one-way (10 bps round-trip) transaction cost hurdle.
- If `alpha` is **cross-sectionally z-scored** ($\sigma_\alpha \approx 1.0$), `turnover_l1=0.002` is almost negligible; use a proportionally larger value (e.g., `0.05`–`0.50`) or add a hard one-way turnover budget `max_turnover_1way=0.20` (where `0.20` means at most 20% of NAV bought and 20% sold on a rebalance day).

### 1.3 Covariance Models (`ledoit_wolf`, `ewma`, `factor_model`, `sample`, `diagonal`) & Automatic Low-Rank Speedup

Set `covariance=` in `BookSpec`:

- **`"ledoit_wolf"`** (shrinkage toward scaled identity $\mu I$, `cov_lookback=60`, `cov_min_obs=20`): Robust default for single-asset-class equity books where asset volatilities are broadly comparable.
- **`"ewma"`** (`cov_halflife=60.0`, `cov_diag_shrink=0.10`): Exponentially weighted moving covariance with **variance-preserving off-diagonal shrinkage** (`cov_diag_shrink` in `[0.0, 1.0]` shrinks off-diagonal correlations toward zero while keeping each asset's own variance untouched). Prefer `"ewma"` over `"ledoit_wolf"` for **multi-asset or risk-parity books** (e.g., bonds + equities + gold), where shrinking toward scaled identity $\mu I$ would artificially inflate low-volatility bond variance and under-allocate rates.
- **`"factor_model"`** (`factor_ridge_lambda=1e-2`, `factor_shrinkage=0.15`): Strictly causal structural factor risk model $\Sigma = B F B^\top + \operatorname{diag}(D)$ built daily from trailing `< t` returns and lagged style/group exposures using `StatOxide 0.7.0` `so_reg::RidgeModel` for active-set WLS cross-sectional factor returns, PSD-shrunk EWMA factor covariance, Winsorized idiosyncratic variance floors, and direct `LowRankCovariance` factorization ($U = B L_F$).
- **`"diagonal"` / `"sample"` / `"none"`**: Per-asset variance only, complete-case sample covariance (`ddof=1`), or no risk matrix (alpha + L2 regularization only).
- **Automatic Exact Low-Rank QP (`LowRank`)**: Whenever `covariance` is `"factor_model"`, `"ledoit_wolf"`, or `"sample"` on complete-case trailing windows with $K \ll N$, `alfa.rs` automatically factorizes $\Sigma = \operatorname{diag}(d) + B^\top B$ and solves the **mathematically identical** QP/SOCP via auxiliary variables $y = B w \in \mathbb{R}^K$ ($\max |w_{\text{lr}} - w_{\text{dense}}| \le 10^{-7}$), cutting Clarabel KKT cost from $O(N^3)$ to $O(NK^2)$ and enabling $O(N(K+M))$ Woodbury-ADMM iterations.

### 1.4 Drift-Band Rebalancing Hysteresis (`drift_band`, `max_hold_days`)

Beyond fixed calendar cadence (`rebalance_every`, `rebalance_anchor`), `BookSpec` supports threshold-based rebalancing:

- On each cadence date, the optimizer computes candidate weights $w^{\text{cand}}$ and compares them against the causally drifted reference weights $w^{\text{ref}}$.
- A trade is executed only if at least one condition holds: (1) first rebalance, (2) eligible universe membership changed, (3) $\max_i |w^{\text{cand}}_i - w^{\text{ref}}_i| \ge \text{drift\_band}$, or (4) `days_since_rebalance >= max_hold_days`.
- Off-rebalance hard risk exits (assets whose `max_weight` drops to `0.0`) still exit immediately without waiting for `drift_band` or the next cadence date.

### 1.5 Dual-Mask Entry / Hold Hysteresis Recipe

In equity and ETF sleeves, you often want a **stricter filter to enter** a new position (`U_entry`, e.g., high liquidity and clean signal) than to **keep holding** an existing position (`U_hold`, e.g., still tradable and not suspended/ST). Combine three `BookSpec` fields:

```python
lab.universe.register(
    al.UniverseSpec("U_entry", "volume > 1000000"),
    al.UniverseSpec("U_hold", "volume > 300000"),
)

book = al.BookSpec(
    solver="qp",
    mode="long_only",
    mask="U_entry",                           # Only U_entry names may enter or be increased
    disqualified_policy="hold",               # Incumbents leaving U_entry are held/trimmed, not dumped
    max_weight="where(U_hold, 0.15, 0.0)",    # Leaving U_hold sets cap=0.0 -> immediate hard exit
    turnover_l1=0.05,
    rebalance_every=5,
)
```

Registered `UniverseSpec` names resolve directly as causal `1.0 / 0.0` predicates inside `max_weight` (you can also write `where(in_universe('U_hold'), 0.15, 0.0)`). Existing positions outside `U_entry` but still inside `U_hold` stay bounded by their drifted weight and `cap`, while any position dropping out of `U_hold` is immediately liquidated to `0.0` — even on off-rebalance days.

---

## 2. Solver Modes (`kkt`, `qp`, `admm`, `erc`, `risk_budget`, and Heuristic Top-K)

| Solver / Mode | Best For | Key Options |
|---|---|---|
| **`solver="kkt"`** (default) | Fast box-constrained simplex QP with L1 turnover & optional group caps (zero Clarabel overhead) | `gamma`, `turnover_l1`, `max_weight`, `max_group_weight`, `max_turnover_1way`, `min_pos_weight`, `target_sum` |
| **`solver="qp"`** | Full Clarabel convex QP & gated **SOCP tracking-error** (`SecondOrderConeT`): covariance risk, style/group neutrality & active bands, off-benchmark caps, signed / market-neutral books | `mode="long_only" \| "market_neutral" \| "signed"`, `covariance`, `risk_aversion`, `regularization_l2`, `turnover_l1`, `turnover_l2`, `max_turnover_1way`, `group_neutral`, **`group_active_bound`**, **`max_off_benchmark_weight`**, **`max_ex_ante_te`**, `styles`, `style_neutral`, `style_bounds`, `benchmark_weights`, `active_risk`, `max_active_weight`, `net_bounds`, `gross_limit` |
| **`solver="admm"`** | Fast large-universe **Over-Relaxed Woodbury-ADMM** for low-rank/factor-model/diagonal QPs with warm-starting across rebalances and automatic Clarabel fallback | `covariance="factor_model" \| "ledoit_wolf" \| "diagonal" \| "none"`, **`admm_rho`**, **`admm_omega`** (`1.6`), **`admm_fallback_clarabel`** (`True`), `group_active_bound`, `max_off_benchmark_weight`, `turnover_l1`, `turnover_l2` |
| **`solver="erc"`** | Equal Risk Contribution (Spinu log-barrier Newton with Roncalli CCD fallback); works with `factors=None` | `covariance="ewma" \| "ledoit_wolf" \| "sample"`, `cov_lookback`, `cov_halflife`, `cov_diag_shrink`, `target_sum` |
| **`solver="risk_budget"`** | Custom per-asset or hierarchical group risk budgets; works with `factors=None` | `risk_budgets` (`"equal_group"`, field name, dict, or sequence), `group`, `group_risk_budgets={"rates": 0.5, "equity": 0.3, "gold": 0.2}` |
| **Heuristic Top-K** (`lab.backtest(sig, top_k=20)`) | Zero-solver equal-weight Top-$K$ screening with `top_hold` hysteresis & `min_score` floor | `top_k`, `top_hold`, `min_score`, `fallback`, `rebalance_every` |

> **Ex-ante Tracking Error & Active-Benchmark Controls**:
> - `max_ex_ante_te` (daily standard deviation units, e.g. `0.004` $\approx 6.3\%$ annualized) activates a Clarabel `SecondOrderConeT` constraint $\| \Sigma^{1/2}(w - w_{\text{ref}}) \|_2 \le \text{TE}_{\max}$ (`te_max == 0.0` routes to exact `ZeroConeT` equalities; when `None`, the linear-cone path is `0`-ULP unchanged).
> - `group_active_bound` bounds active group tilts $|\sum_{i \in g} (w_i - w_{b,i})| \le \delta$ in both `long_only` and `market_neutral` modes.
> - `max_off_benchmark_weight` caps total weight in non-benchmark constituents ($w_{b,i} \le 10^{-12}$); setting `0.0` tightens their box bounds directly to `0.0`.
> - `solver="admm"` equilibrates the objective internally for scale invariance across $10^{-4}..10^4$, solves a single $(K+M)\times(K+M)$ capacitance Cholesky per $\rho$-epoch, resets warm-start state automatically whenever the active-asset index set changes, and delegates unsupported cones (dense covariance, hard SOCP TE, hard 1-way turnover, signed gross epigraphs) cleanly to Clarabel when `admm_fallback_clarabel=True`.

### Runnable Example: QP + EWMA Drift Band & Hierarchical Group Risk Budgeting

```python
import numpy as np
import pandas as pd
import alfars as al

# [SYNTHETIC] Multi-asset daily panel: 2 low-vol bond sleeves + 2 equity sleeves + 1 gold sleeve
rng = np.random.default_rng(11)
dates = pd.bdate_range("2024-01-02", periods=140).strftime("%Y-%m-%d").tolist()
assets = [
    ("BOND_A", "rates", 0.0001, 0.0020),
    ("BOND_B", "rates", 0.0001, 0.0022),
    ("EQ_A", "equity", 0.0004, 0.0150),
    ("EQ_B", "equity", 0.0003, 0.0160),
    ("GOLD", "gold", 0.0002, 0.0090),
]
rows = []
for code, _grp, mu, vol in assets:
    px = 100.0 * np.exp(np.cumsum(rng.normal(mu, vol, size=len(dates))))
    for d, c in zip(dates, px, strict=True):
        rows.append(
            {"trade_date": d, "ts_code": code, "open": c, "high": c * 1.005, "low": c * 0.995, "close": c, "volume": 1e6}
        )
df = pd.DataFrame(rows)
group_map = {code: grp for code, grp, _, _ in assets}

with al.AlfarsLab.from_dataframe(df, cutoff=dates[-1], data_range=(dates[0], dates[-1])) as lab:
    # 1. Alpha-driven Clarabel QP with Ledoit-Wolf covariance (daily variance units!) + drift band
    qp_pipe = al.Pipeline(
        name="qp_lw_drift",
        factors={"mom_20d": "cs_zscore(ts_delta(close, 20) / ts_delay(close, 20))"},
        optimizer=al.BookSpec(
            solver="qp",
            mode="long_only",
            covariance="ledoit_wolf",
            cov_lookback=60,
            cov_min_obs=20,
            risk_aversion=200.0,       # scaled for z-scored alpha vs. daily return variance
            turnover_l1=0.05,          # priced in alpha (z-score) units
            max_weight=0.45,
            rebalance_every=5,
            drift_band=0.03,           # skip rebalance if max |w_cand - w_ref| < 3%
            max_hold_days=20,
        ),
        execution=al.ExecutionSpec(tier="t2", sizing="nav", execution="open", fee=0.0002, tradable=False),
    )
    qp_run = lab.run_pipeline(qp_pipe, inference_window=(dates[65], dates[-1]))
    print("QP Sharpe:", round(qp_run.backtest.sharpe, 2))

    # 2. Alpha-free hierarchical Risk-Budget sleeve (EWMA covariance preserves low bond vol!)
    rp_pipe = al.Pipeline(
        name="all_weather_group_rb",
        factors=None,                  # pure risk-allocation pipeline (no alpha factors required)
        optimizer=al.BookSpec(
            solver="risk_budget",
            mode="long_only",
            covariance="ewma",
            cov_lookback=60,
            cov_min_obs=20,
            cov_halflife=30.0,
            cov_diag_shrink=0.10,      # variance-preserving off-diagonal shrinkage
            group=group_map,
            group_risk_budgets={"rates": 0.50, "equity": 0.30, "gold": 0.20},
            # or use risk_budgets="equal_group" for equal 1/3 risk across all 3 buckets
            max_weight=1.0,
            target_sum=1.0,
            rebalance_every=5,
        ),
        execution=al.ExecutionSpec(tier="t2", sizing="nav", execution="open", fee=0.0002, tradable=False),
    )
    rp_run = lab.run_pipeline(rp_pipe, inference_window=(dates[65], dates[-1]))
    print("Final Risk-Budget weights:", {k: round(v, 3) for k, v in rp_run.opt.weights_at().items()})
```

---

## 3. Stateless Risk, PCA, Structural Factor Model & Solver Helpers

You can also invoke covariance, PCA, structural factor risk, KKT, and Woodbury-ADMM directly on NumPy arrays without instantiating `AlfarsLab`:

- **`alfars.estimate_covariance(returns, method="ledoit_wolf" | "ewma" | "sample" | "diagonal", min_obs=2, halflife=20.0, diag_shrink=0.0)`**: NaN-safe ex-ante covariance estimation over a 2D `(T, N)` daily return matrix with symmetric PSD flooring.
- **`alfars.estimate_structural_factor_risk(...)`**: Causal structural factor risk model returning `LowRankCovariance` ($\Sigma = B F B^\top + \operatorname{diag}(D)$) with active-set WLS Ridge factor returns, PSD-shrunk EWMA factor covariance, and Winsorized idiosyncratic variance floors.
- **`alfars.fit_pca_top_k(...)` & `alfars.rolling_pca_residuals(...)`**: Deterministic top-$K$ thin-SVD PCA (with sign anchoring, constant-column zeroing, optional L1 normalization) and strictly causal trailing `[t - W .. t)` PCA residualization returning zero-padded `(T, N, K)` orthonormal bases $Q_t$.
- **`alfars.solve_kkt(...)`**: Exact box-constrained L1-turnover simplex QP without Clarabel, supporting optional group caps, hard 1-way turnover ceilings, and iterative active-set minimum-position dust elimination.
- **`alfars.solve_admm_qp(...)`**: Direct Over-Relaxed Woodbury-ADMM solver with optional causal day-$t$ $\lambda_{\text{TE}}$ geometric bisection (`target_ex_ante_te`), warm-start state, and Clarabel fallback.
- **Cross-Sectional Style Factors (`lab.opt.daily_styles`, `lab.opt.pure_style_portfolios`)**: Configurable style descriptors (`Size`, `NonlinearSize`, `Beta`, `Momentum`, `ResidualVolatility`, `Liquidity`, `BookToPrice`, defaulting to the 7-factor `AsiaBarra7` slate) with order-statistic quantile winsorization, z-score standardization, and WLS-SVD industry-neutral unit-exposure pure-style diagnostic portfolios.

## 4. Independent Numerical Verification

Ledoit-Wolf / EWMA covariance, PSD spectral conditioning, style preprocessing, exact KKT dual bisection, Clarabel QP (dense & low-rank), and Spinu ERC / hierarchical group risk budgets are continuously cross-checked in CI against independent zero-`alfars` pure-Python/NumPy oracles (`py-alfars/tests/oracles/cov_and_neutralize_oracle.py`, `py-alfars/tests/oracles/qp_optimizer_oracle.py`).
