# Execution Simulation, Backtesting & Pseudo-Production (`ExecutionSpec`, `alfars-executor`)

`alfars-executor` models realistic trading friction, cash conservation, board lots, limit locks, and intraday matching so research backtests stay aligned with executable trading rules.

---

## 1. Execution Tiers: Tier-1 (`tier="t1"`) vs. Tier-2 (`tier="t2"`) vs. Intraday Replay

> **Terminology note**: `tier="t1"` and `tier="t2"` name **simulation fidelity tiers** (fast matrix screening vs. full compounding NAV account), **not** exchange settlement cycles such as CN A-share `T+1` sellability rules.

1. **Tier-1 (`tier="t1"`) — Fast Vectorized Matrix NAV Screen**:
   - Date-serial two-leg NAV recurrence (`compound` or `additive`) with sided buy/sell fees and slippage and exact suspension-freeze carry (suspended holdings keep zero $\Delta w$ at last valid close with 0% synthetic return until resumption; new entries during suspension remain in cash).
   - No explicit cash-conservation or integer board-lot state — ideal for rapid screening across hundreds of factors.
   - Optional CUDA GPU acceleration (`--features gpu`) for large batch daily T1 matrix screens.
2. **Tier-2 (`tier="t2"`) — Compounding NAV Account Engine (Default)**:
   - Tracks realized cash, share holdings, NAV, PnL, turnover, and transaction costs sequentially day by day with strict equity conservation and bankruptcy floor (`equity <= 0` freezes NAV at `0.0`).
   - Supports continuous-share and integer board-lot settlement (`lot_size`, `lot_rounding`), `sell_before_buy` ordering (sells-first or buys-first with wash-trade protection), flat and square-root market-impact slippage (`slippage_model="flat" | "sqrt_impact"`), brokerage-only minimum commission floors (`min_commission`), futures `contract_multiplier`, point-in-time CN A-share / convertible-bond statutory fee schedules (`fee_schedule="cn_ashare_pit" | "cn_cb_pit"`), and board price-limit / suspension tradability locks (`tradable=True`, `limit_rule`).
3. **Intraday Snapshot Sweep, FIFO MBO Limit Order Book & Intraday Microstructure Research (`matching="snapshot" | "lob"`, `IntradayResearchLab`)**:
   - Zero-I/O intraday replay invoked via `lab.run_pseudo_prod(..., matching="snapshot" | "lob", matching_source=...)`:
     - **`"snapshot"`**: L1/L2 multi-slice order-book sweeps (`"open"`, `"close"`, `"vwap"` across up to 8 slices with limit-price gates).
     - **`"lob"`**: Deterministic price-time FIFO Market-By-Order (`Add` / `Cancel` / `Modify` / `Trade`) queue-ahead matching, passive/aggressive order injection, worst-segment lot & min-commission trimming, two-leg futures rolls, and post-sell greedy lot top-up.
   - **Session-Segmented Intraday Microstructure Research (`IntradayResearchLab`)**: Loads standard Apache Parquet v2 RowGroup-per-key L2 bar files (`SessionSegment`, `IntradayBarAxis`), streams bounded-memory symbol chunks, computes multi-level LOB OFI / MLOFI / trade imbalance, runs causal cross-impact walk-forward evaluation (`r2_oos`), and simulates session-isolated intraday execution via `simulate_intraday_taker_bars` (non-overlapping `step = horizon_bars`, half-spread + fee net returns) and `simulate_passive_exec_skew` (signal-driven TWAP child-order deferral skew with explicit causal `+latency_bars`, zero cross-session bleed).

---

## 2. Declarative `ExecutionSpec` & Practical Friction Controls

Pass an `al.ExecutionSpec(...)` into `Pipeline(execution=...)`, `lab.backtest(..., exec=...)`, `lab.set_execution(...)`, or `lab.run_pseudo_prod(..., execution=...)`:

```python
import alfars as al

exec_spec = al.ExecutionSpec(
    tier="t2",                     # "t1" (fast matrix screen) or "t2" (compounding NAV account)
    sizing="nav",                  # "nav" (compound realized NAV) or "booksize" (fixed notional)
    execution="open",              # "open" | "vwap" | "close"
    fee=0.0005,                    # or sided buy_fee / sell_fee, or fee_schedule="cn_ashare_pit"
    slippage=0.0002,               # or slippage_model="sqrt_impact", impact_bps=10.0, adv_floor=100.0
    booksize=1_000_000.0,          # initial capital (NAV)
    tradable=True,                 # enforce suspension and price-limit locks
    limit_rule="auto",             # "auto" | "columns_only" | "cn_ashare_pit" | "cn_cb_pit" | "none"
    lot_size=100,                  # board lot size (e.g., 100 shares in CN A-shares)
    lot_rounding="greedy_topup",   # "floor" | "nearest" | "greedy_topup"
    min_commission=5.0,            # minimum brokerage fee per filled order (e.g., 5 CNY)
    min_trade_delta=0.005,         # weight deadzone suppressing tiny dust trades (full exits always bypass)
    contract_multiplier=None,      # float, column name, or dict[symbol, float] for futures contracts
)
```

Key practical controls for researchers:

- **`lot_rounding="greedy_topup"`**: Under `"floor"`, rounding every target position down to a 100-share board lot can leave 5%–15% unintended cash drag in smaller accounts or high-priced ETFs/stocks. `"greedy_topup"` first floors all buys, then deterministically allocates remaining spendable cash one board lot at a time to the most underweight buy candidates without breaching `max_weight` or cash limits.
- **`min_commission`**: Applies a brokerage-only minimum fee floor per order (e.g., 5 CNY on A-share tickets). When cash is tight or small orders would suffer prohibitive effective commission rates, the account engine solves cash scaling across fixed + variable fees and drops the smallest uneconomical buy orders cleanly.
- **`contract_multiplier`**: Scales contract notional and mark-to-market PnL for futures or derivatives (`float` scalar, panel field name, or per-symbol mapping such as `{"IF2406": 300.0, "IC2406": 200.0}`).

---

## 3. Critical Turnover Convention Difference (2× Factor!)

Always verify which turnover convention you are comparing — **`BacktestResult` reports two-sided turnover by default, while `PseudoProdResult` and `BookSpec.max_turnover_1way` use one-sided turnover (a 2× factor)**:

| Surface | Primary Field | Formula | Full 100% Portfolio Rotation |
|---|---|---|---|
| **`BacktestResult`** (`lab.backtest`, `run.backtest`, `evaluate_t1_nav`, `simulate_nav_backtest`) | `bt["turnover"]`, `bt.summary_dict()["avg_daily_turnover"]` (`bt["turnover_convention"] == "two_sided"`) | $\sum_i |\Delta w_i|$ (`traded_notional / prev_nav`, buys + sells) | **`2.0`** (`200%`) |
| **`PseudoProdResult`** (`lab.run_pseudo_prod`) | `pp.turnover_1way`, `pp.summary["avg_daily_turnover_1way"]` | $\frac{1}{2}\sum_i |\Delta w_i|$ (average of buys and sells) | **`1.0`** (`100%`) |
| **`BookSpec`** (`max_turnover_1way`) | `BookSpec(max_turnover_1way=0.20)` | $\frac{1}{2}\sum_i |w_i - h^{\text{prev}}_i| \le \tau_{\max}$ | **`1.0`** (`100%`) |

> **Apples-to-apples tip**: Both `BacktestResult.summary_dict()` / `to_pandas()` / `to_polars()` and `PseudoProdResult.to_pandas()` / `to_polars()` expose **explicit `turnover_1way` and `turnover_2way` columns** (and `avg_daily_turnover_1way` / `avg_daily_turnover_2way` summary keys). Always reference the explicit `_1way` or `_2way` field when comparing matrix backtests, pseudo-production replays, and optimizer caps.

---

## 4. Chronological Pseudo-Production Replay & Live Inference

Once a `Pipeline` passes research diagnostics and `audit_truncation(..., tol=0.0)`, validate day-by-day chronological execution and produce live next-session target weights using the exact same `Pipeline` object:

```python
# 1. Day-by-day chronological pseudo-production replay ("bar", "snapshot", or "lob")
pp = lab.run_pseudo_prod(
    pipe,
    window=("2024-03-01", "2024-05-20"),
    initial_cash=1_000_000.0,
    matching="bar",                # or "snapshot" / "lob" with matching_source=...
    lot_rounding="greedy_topup",
    sell_before_buy=True,
)
parity = pp.compare_matrix(run)    # verifies signal, weight, and NAV tracking-error parity
assert parity["passed"]

# 2. Live close-of-day inference for the next trading session (type-isolated, lag_sessions == 0)
live = lab.predict_live(
    pipe,
    as_of="2024-05-20",
    current_weights={"SYN000": 0.20, "SYN001": 0.30},
)
print(f"As of {live.as_of_date} -> execute on {live.for_execution_session}:")
print(live.to_pandas().head())
```

- **`LivePrediction` look-ahead firewall**: `predict_live` emits a type-isolated `LivePrediction` (`lag_sessions == 0`) intended strictly for next-session execution; accidentally passing it into historical `lab.backtest(...)`, `lab.backtest_quantiles(...)`, or `lab.opt.optimize(...)` fails closed with `LookaheadError`.
- **`lab.audit_parity(pipe, ...)`**: Runs both matrix `run_pipeline` and chronological `run_pseudo_prod` over the same window and returns a structured parity report confirming that batch research and sequential live execution agree.

---

## 5. Stateless Python Execution & Rebalance Helpers

You can also call the pure-Rust Tier-1 matrix engine, Tier-2 compounding NAV account engine, multi-sleeve blender, and rebalance planner directly on NumPy arrays without instantiating `AlfarsLab`:

```python
import numpy as np
import alfars as al

# [SYNTHETIC] 3-day x 2-asset weights and prices
weights = np.array([[0.5, 0.5], [0.2, 0.8], [0.0, 1.0]], dtype=np.float64)
exec_px = np.array([[10.0, 20.0], [10.5, 19.5], [11.0, 21.0]], dtype=np.float64)
close_px = np.array([[10.2, 19.8], [10.8, 20.0], [11.2, 21.5]], dtype=np.float64)

# 1. Fast Tier-1 two-leg matrix NAV (suspension-freeze carry, two-sided turnover, no cash state)
t1 = al.evaluate_t1_nav(
    weights,
    exec_px,
    close_px,
    nav_mode="compound",  # or "additive"
    capital=1.0,
    buy_fee=0.0005,
    sell_fee=0.0015,
    buy_slippage=0.001,
    sell_slippage=0.001,
)
# Returns {"ret": (T,), "nav": (T + 1,), "turnover": (T,), "freeze_events": list[dict]}

# 2. Tier-2 compounding NAV account backtest (cash conservation, lots, impact, min_commission)
bt = al.simulate_nav_backtest(
    weights,
    exec_px,
    close_px,
    booksize=1_000_000.0,
    buy_fee=0.0003,
    sell_fee=0.0008,
    buy_slippage=0.0005,
    sell_slippage=0.0005,
    lot_size=100,
    lot_rounding="greedy_topup",  # "floor" | "nearest" | "greedy_topup"
    slippage_model="flat",        # or "sqrt_impact" with impact_bps, adv_floor, adv
    min_commission=5.0,
    sell_before_buy=True,
    allow_short=False,
)
# Returns {"nav", "ret", "pnl", "turnover", "cost", "cash_ratio", "realized_weights", "active_holdings"}
```

### Weighted Benchmark (`lab.benchmark(..., weights=...)`)

In addition to `method="equal_weight"`, `lab.benchmark(mask=..., weights=...)` accepts a panel field name, `Factor`, or `(T, N)` weight matrix (cross-sectionally simplex-normalized per date into frictionless explicit-weight execution, failing closed on negative or non-finite weights while preserving `equal_weight` behavior verbatim when `weights=None`).

### Session-Segmented Intraday Execution Simulators (`alfars-executor::intraday::exec_skew`)

- **`alfars.simulate_intraday_taker_bars(...)`**: Evaluates causal taker bar strategies strictly within each `SessionSegment` (`step = horizon_bars`), accounting for half-spread and fee drag with zero cross-session jumps.
- **`alfars.simulate_passive_exec_skew(...)`**: Evaluates signal-driven passive TWAP child-order deferral skew with explicit causal `+latency_bars` lag against real top-of-book `ask1`/`bid1` quotes, reporting bps savings vs. baseline TWAP and strictly isolating each trading session.

### Multi-Sleeve Blending & Order Planning (`alfars-portfolio`)

- **`alfars.blend_sleeves`**: Causally aligns multiple chronological long-only sleeves onto their sorted union instrument axis using monotone step-hold carry-forward cursors (equal or fixed weights, optional `window` and `market_tz`).
- **`alfars.plan_portfolio_rebalance`**: Runs mark-to-market valuation (with optional `fallback_prices` for suspended holdings and futures `contract_multipliers`), weight-level deadzone filtering (always bypassing full liquidations `|w_target| <= 1e-12`), canonical lot rounding (`"floor"`, `"nearest"`, `"greedy_topup"`), and sells-first parent order intent generation.
- **Two-Stage Account Snapshot & Order Separation**: `Account::to_tiered_snapshot` exposes settled quantity, T+1 `sellable_qty`, and pending orders via L0 `TieredAccountSnapshot`; `alfars-portfolio` clamps sells to sellable quantity and checks buys strictly against spendable cash to emit `ParentTargetDelta`; `alfars-executor` then simulates child fills, board lots, and L0 `ShareExchangeTerms` corporate-action transitions without circular dependencies.

## 6. Performance Engineering Note

During profiling of the **Tier-1** matrix kernel (`t1_nav_flat_core`, which carries suspension-freeze state with no cash-conservation state) on dense 4,000-asset × 250-day panels (`crates/alfars/benches/executor_matrix_screen.rs`), a full-plane SIMD rewrite was benchmarked and **rejected** because materializing and re-reading $2 \times T \times N$ `f64` state planes (~16 MB round-trip) made the kernel memory-bandwidth bound and 2.4×–3.3× slower than the L1/L2-resident date-serial scalar kernel. `crates/alfars/benches/executor_matching.rs` independently benchmarks the Tier-2 `nav_account` (`SqrtImpact`, `GreedyTopup` + `min_commission`) and `intraday` (snapshot sweep & FIFO MBO `LimitOrderBook`) engines.
