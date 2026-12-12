# Execution Simulation & Backtesting (`alfars-executor`)

`alfars-executor` models realistic trading friction so factor diagnostics and portfolio backtests stay grounded in executable mechanics.

## Execution Tiers & Core Engines (`alfars-executor`)

Under [ADR-015](../developer/decisions/ADR-015-l2-pure-compute-execution-simulation-plane-decomposition.md), `alfars-executor` separates its zero-L1 pure-compute execution core (`error`, `tradability`, `cost`, `account`, `nav_account`, `intraday`, `t1`, and optional CUDA `gpu_t1`) from policy-quarantined `legacy/*` adapters:

1. **T1 — Vectorized Matrix NAV & Suspension-Freeze Kernel (`t1.rs`, optional `gpu_t1.rs`)**:
   - Date-serial two-leg NAV recurrence (`t1_nav` and panic-free `t1_nav_flat_core`) for fast cross-sectional factor screening with sided fees/slippage, `Compound` / `Additive` modes, and exact suspension-freeze carry (suspended instruments hold zero $\Delta w$, valued at last valid close with 0% synthetic return until resumption; new entries during suspension stay in cash; no cash-conservation state).
   - Optional CUDA kernel (`gpu_t1.rs`, `--features gpu`) accelerates batch daily T1 reductions on GPU.
2. **Compounding NAV Account T2/T3 (`nav_account.rs`, `cost.rs`, `tradability.rs`, `account.rs`)**:
   - Tracks realized cash, holdings, NAV, PnL, turnover, and transaction costs sequentially day by day with strict equity conservation and bankruptcy floor (`equity <= 0` freezes NAV at `0.0`).
   - Supports both continuous-share and integer board-lot settlement (`"floor"`, `"nearest"` half-away-from-zero, `"greedy_topup"`), `sell_before_buy` ordering (`True` sells-first or `False` buys-first with wash-trade protection), flat and square-root market-impact slippage (`"flat"`, `"sqrt_impact"`), brokerage-only `min_commission` floors (exact 16-iteration fixed/variable cash scaling + smallest-order drop), optional signed shorting & futures `contract_multipliers`, and point-in-time CN A-share / convertible-bond statutory fee schedules (`FeeSchedule`) & board price-limit rules (`LimitRule`, `TradableState`).
3. **Pure Intraday Snapshot Sweep & FIFO MBO `LimitOrderBook` (`intraday.rs`, `intraday/index.rs`)**:
   - Zero-I/O intraday replay engine (`IntradayMatchIndex`, `execute_intraday_rebalance_step_with_options`, `run_intraday_replay`) supporting both L1/L2 multi-slice snapshot sweeps (`"open"`, `"close"`, `"vwap"` up to 8 slices with limit-price gates) and deterministic price-time FIFO MBO `LimitOrderBook` matching (`Add`/`Cancel`/`Modify`/`Trade` queue-ahead tracking, passive/aggressive injection, worst-segment lot & min-commission trimming, two-leg futures contract rolls, and post-sell `GreedyTopup`).
4. **Quarantined Legacy Backtest Tiers (`legacy/*`)**:
   - **Legacy T2 Date-Serial Matrix (`legacy/serial_matrix.rs`)**: historical `FactorWeightMatrix` date-serial backtest & share-exchange / corporate-action absorption accounting.
   - **Legacy T3 Daily Account (`legacy/account_matrix.rs`)**: historical daily account matrix replay with `AccountMarketSnapshot` / `AccountRuleSnapshot` validation.
   - **Legacy T4 Multi-Sleeve Tick-LOB (`legacy/portfolio_t4.rs`)**: multi-sleeve tick/incremental LOB replay (note: experimental `legacy/lob_experiment.rs` was retired and deleted in [ADR-022](../developer/decisions/ADR-022-l4-facade-server-and-cli-decomposition.md) Stage 2; see [developer/reference/lob-experiment.md](../developer/reference/lob-experiment.md) for historical matching notes).

## Stateless Python Execution APIs (`alfars.evaluate_t1_nav` & `alfars.simulate_nav_backtest`)

You can invoke the pure-Rust T1 and Compounding NAV engines directly on NumPy arrays or nested Python sequences without instantiating `AlfarsLab`:

```python
import numpy as np
import alfars as al

weights = np.array([[0.5, 0.5], [0.2, 0.8], [0.0, 1.0]], dtype=np.float64)
exec_px = np.array([[10.0, 20.0], [10.5, 19.5], [11.0, 21.0]], dtype=np.float64)
close_px = np.array([[10.2, 19.8], [10.8, 20.0], [11.2, 21.5]], dtype=np.float64)

# 1. Fast T1 two-leg matrix NAV (suspension-freeze carry, bilateral costs, no cash state)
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

# 2. Compounding NAV account backtest (cash conservation, lots, impact, tradability)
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

## Multi-Sleeve Portfolio Blending & Stateless Rebalance Planning (`alfars-portfolio`)

Before execution simulation begins, L2 **`alfars-portfolio`** (pure-compute, zero-L1, zero-solver, `#![forbid(unsafe_code)]`) handles market-agnostic multi-sleeve alignment, mark-to-market valuation, weight-level deadzone filtering, canonical lot quantization, and parent order intent generation:

- **Multi-sleeve causal blending (`alfars.blend_sleeves`)**:
  - Aligns multiple chronological long-only sleeves onto their sorted union instrument axis using monotone step-hold carry-forward cursors (strictly causal: at each emitted instant `t`, each sleeve selects its latest book at or before `t`), projects numerical-zero solver dust through a fixed `1e-12` bridge without silent renormalization, and filters optional civil-date `window=(start, end)` in any explicit `market_tz` (`"UTC"`, `"Asia/Shanghai"`, or `"±HH:MM"`).
  - Supports `"equal"` (exact closing remainder for repeating fractions like $S = 3$) and explicit positive `Fixed` sleeve allocations.
- **Stateless dense rebalance planning (`alfars.plan_portfolio_rebalance`)**:
  - Runs the canonical Depth-2 planning pipeline in one call without requiring an `AlfarsLab` instance:
    1. **Mark-to-market valuation**: computes `nav`, `holdings_value`, `cash_ratio`, `active_holdings`, `position_values`, and `drifted_weights` with optional `fallback_prices` (for suspended holdings) and futures-style `contract_multipliers`, guarding zero/negative NAV cleanly.
    2. **Weight-level deadzone with unified `1e-12` mandatory full-exit bypass**: suppresses sub-`min_trade_delta` weight adjustments with bit-exact `position_values` retention (zero spurious orders even when `exec_prices != valuation_prices`), while always bypassing the deadzone on explicit full liquidations (`|w_target| <= 1e-12` when currently held).
    3. **Canonical lot quantization, cap headroom & sells-first parent intents**: applies `lot_rounding` (`"floor"`, `"nearest"` half-away-from-zero, `"greedy_topup"`), optional odd-lot full exit (`allow_odd_lot_full_exit=True`), guarded `max_position_values` caps (`1e-9` exact-multiple protection), `min_trade_notional`, and optional short selling (`allow_short`), emitting `intents` deterministically **sells before buys** and ascending `asset_index` within each side.

## Three-Tier Account Snapshot & Two-Stage Order Generation

To keep portfolio rebalancing strictly decoupled from execution mechanics without creating a circular dependency:

- **L0 `TieredAccountSnapshot` / `PositionTier` (`alfars_contracts::trading::account_snapshot`)**: `alfars-executor` exports live/simulated holdings via `Account::to_tiered_snapshot`, separating `settled_qty`, A-share T+1 `sellable_qty`, `pending_buy_qty`, and `pending_sell_qty`.
- **Stage 1 — `ParentTargetDelta` (`alfars_portfolio::plan_rebalance_from_snapshot`)**: Consumes target positions plus the L0 `TieredAccountSnapshot` to produce net parent trade deltas and a cash-checked `RebalancePlan` — clamping sells to `remaining_sellable_qty` under T+1 rules, netting against in-flight pending orders, and verifying buys strictly against spendable `cash_available + sell_proceeds` (never spending frozen `cash_reserved`) while keeping `alfars-portfolio` zero-dep on `alfars-data`, `alfars-book`, and `alfars-executor`.
- **Stage 2 — Corporate Actions & Child Execution (`alfars-executor`)**: Consumes shared L0 `ShareExchangeTerms` from `alfars_contracts::market::corporate_actions` (100% L0b across both `share_exchange.rs` and `share_exchange_result.rs`, while file-backed `ShareExchangeSnapshot` remains in `alfars_data::legacy::research`) alongside `ParentTargetDelta` to simulate fills, board lots, and accounting transitions.

## Performance Engineering Note
During profiling of the **T1** matrix kernel (`t1_nav_flat_core`, which carries suspension-freeze state with no cash-conservation state) on dense 4,000-asset × 250-day panels (`crates/alfars/benches/executor_matrix_screen.rs`), a full-plane SIMD rewrite was benchmarked and **rejected** because materializing and re-reading $2 \times T \times N$ `f64` state planes (`effective` and `last_close`, ~16 MB round-trip) made the kernel memory-bandwidth bound and caused 2.4×–3.3× slower wall time than the L1/L2-resident date-serial scalar kernel. The benchmark harness preserves this measurement as a documented engineering detour, while `crates/alfars/benches/executor_matching.rs` independently benchmarks the core `nav_account` (`SqrtImpact`, `GreedyTopup` + `min_commission`) and `intraday` (snapshot sweep & FIFO MBO `LimitOrderBook`) engines.
