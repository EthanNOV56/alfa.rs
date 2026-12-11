# Execution Simulation & Backtesting (`alfars-executor`)

`alfars-executor` models realistic trading friction so factor diagnostics and portfolio backtests stay grounded in executable mechanics.

## Execution Tiers

1. **T1 — Vectorized Signal Screening (`research.rs`)**:
   - Fast cross-sectional quantile / long-short return attribution for early-stage factor triage.
2. **T2 — Date-Serial Account & Weight Backtest (`serial_matrix.rs`, `account_matrix.rs`)**:
   - Tracks realized cash, holdings, NAV, turnover, and transaction costs sequentially day by day.
   - Enforces market microstructure constraints relevant to A-share and multi-asset cash equities:
     - **T+1 settlement** (shares bought on day `t` cannot be sold until day `t+1`).
     - **Board lot rounding** (e.g., 100-share lots with deterministic residual cash handling).
     - **Price-limit lockup** (cannot buy at limit-up or sell at limit-down).
     - **Suspension freeze** (suspended instruments hold zero $\Delta w$, valued at last valid price with 0% synthetic return until resumption; new entries during suspension stay in cash).
     - **Sided fees & slippage** (commission, stamp duty on sells, proportional slippage).
3. **Intraday Snapshot & LOB Replay (`lob_engine/`)**:
   - Replays L1/L2 snapshots and order/execution streams with FIFO queue priority, partial fills, and price-level sweeps. See [developer/reference/lob-experiment.md](../developer/reference/lob-experiment.md) for matching assumptions.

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
- **Stage 2 — Corporate Actions & Child Execution (`alfars-executor`)**: Consumes shared L0 `CorporateActionEvent` (`ShareExchangeTerms`) from `alfars_contracts::market::corporate_actions` alongside `ParentTargetDelta` to simulate fills, board lots, and accounting transitions.

## Performance Engineering Note
During profiling of the T2 kernel on dense 4,000-asset × 250-day panels (`crates/alfars/benches/executor_matrix_screen.rs`), a full-plane SIMD rewrite was benchmarked and **rejected** because cross-day state dependencies (suspension carry + cash conservation) caused 2.4×–3.3× slower wall time than the cache-friendly date-serial kernel. The benchmark harness preserves this measurement as a documented engineering detour.
