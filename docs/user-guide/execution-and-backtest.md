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
   - Replays L1/L2 snapshots and order/execution streams with FIFO queue priority, partial fills, and price-level sweeps. See [reference/lob-experiment.md](../reference/lob-experiment.md) for matching assumptions.

## Performance Engineering Note
During profiling of the T2 kernel on dense 4,000-asset × 250-day panels (`crates/alfars/benches/executor_matrix_screen.rs`), a full-plane SIMD rewrite was benchmarked and **rejected** because cross-day state dependencies (suspension carry + cash conservation) caused 2.4×–3.3× slower wall time than the cache-friendly date-serial kernel. The benchmark harness preserves this measurement as a documented engineering detour.
