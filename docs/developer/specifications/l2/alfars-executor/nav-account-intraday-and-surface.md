# `alfars-executor::{nav_account, intraday}` & Stage 3 Surface Specification

> Layer: **L2 Pure-Compute Execution Simulation, Settlement & Matching Plane (`alfars-executor` NAV Settlement, Intraday Matching, Benchmarks, Python Surface & Independent Oracle)** · Architecture: [alfars-executor.md](../../../architecture/modules/l2/alfars-executor.md) · Governing ADR: [ADR-015](../../../decisions/ADR-015-l2-pure-compute-execution-simulation-plane-decomposition.md)

This specification defines the public contracts for the two stateful pure-compute execution engines in `alfars-executor` — compounding NAV account settlement (`nav_account`) and pure intraday snapshot / FIFO MBO `LimitOrderBook` matching (`intraday`) — together with the Stage 2 `Replace-Don't-Append` absorption boundaries from L3 `alfars-lab`, the Stage 3 real Criterion benchmarks (`executor_matching.rs`, `executor_matrix_screen.rs`), the 3-place synchronized Python execution surface (`alfars.simulate_nav_backtest`, `alfars.evaluate_t1_nav`, and concrete repairs to existing execution classes), and the independent pure-NumPy/stdlib reference oracle (`py-alfars/tests/oracles/t1_backtest_oracle.py`).

## Compliance Baseline

- **Strict Acyclic Core DAG & Peer Orthogonality**:
  - `nav_account` depends strictly on `{error, cost, tradability}` + Depth-2 `alfars-portfolio` (`valuation`, `deadzone`, `rounding`).
  - `intraday` depends strictly on `{error, cost, tradability}` + Depth-2 `alfars-portfolio` (`valuation`, `deadzone`, `rounding`, `planning`).
  - Strictly `nav_account ⊥ intraday`, `account ⊥ {nav_account, intraday}`, and zero `core → legacy` back-edges.
- **Zero L1 / Zero Arrow / Zero Disk I/O**: Neither `nav_account` nor `intraday` may import `alfars-data`, `arrow`, `parquet`, `alfars-expr`, `alfars_contracts::legacy`, or `std::fs`. The Arrow/Parquet data loader `load_intraday_match_index` (`crates/alfars-lab/src/pseudo_prod_intraday.rs:338–1887`) remains strictly in L3 `alfars-lab` and constructs core `IntradayMatchIndex` via pure in-memory session constructors.
- **Vertical Absorption (`Replace-Don't-Append`)**: Stage 2 deletes all `~714` duplicated settlement prod LOC from `crates/alfars-lab/src/pipeline_runner.rs:2928–3641` and all `~2,563` prod + `192` test LOC of pure matching code from `crates/alfars-lab/src/pseudo_prod_intraday.rs:36–337, 1888–4341` in the same stage that introduces the unified core implementations.
- **Zero-Debt Safety & Lint Ratchet**: `#![deny(unsafe_code)]`, `0` `unsafe` blocks in `nav_account` and `intraday`, `0` production `.unwrap()` / `.expect()` / `unreachable!` / bare `#[allow]` / `unreachable_pub`, locked in `tools/policy.toml [strict_lint_ratchet]` (7/7 lints).

---

## 1. `nav_account` — Unified Compounding NAV Settlement Engine

`nav_account` (`crates/alfars-executor/src/nav_account.rs`) is the workspace's single authoritative owner of daily compounding account settlement (long-only and signed long/short, continuous and integer-lot, sells-first and buys-first, flat and `SqrtImpact` slippage, brokerage-only minimum commission floor, contract multipliers, and `GreedyTopup`).

It consumes Depth-2 `alfars-portfolio` primitives (`mark_to_market_into`, `apply_weight_deadzone_into`, `max_lots_for_cap`, `round_target_shares`, `LotRoundingPolicy`) and never duplicates valuation, deadzone, or lot-rounding math.

### 1.1 Public Types

```rust
use alfars_portfolio::{
    DeadzoneSummary, ValuationSummary, apply_weight_deadzone_into, mark_to_market_into,
    max_lots_for_cap, round_target_shares,
};

use crate::cost::{FeeSchedule, MatrixCostDecl, NavFeeParams, NavSlippageModel};
use crate::error::ExecError;
use crate::tradability::{LimitRule, TradableState, resolve_effective_limit_rule};

pub use alfars_portfolio::LotRoundingPolicy;

/// Weight-matrix rebalance cadence declaration shared by `nav_account` and `legacy::serial_matrix`.
/// Promoted to core to eliminate any `nav_account → legacy::serial_matrix` back-edge.
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub enum RebalanceSchedule {
    #[default]
    Daily,
    Sparse {
        threshold: f64,
    },
}

/// Configuration for the compounding NAV account execution kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct NavAccountConfig {
    pub booksize: f64,
    pub schedule: RebalanceSchedule,
    pub warmup_days: usize,
    pub allow_cash: bool,
    pub lot_size: Option<usize>,
    pub lot_rounding: LotRoundingPolicy,
    pub slippage_model: NavSlippageModel,
    pub min_trade_delta: f64,
    /// Optional per-day skip mask (length `n_dates`). When `true`, hold existing positions
    /// with `0.0` turnover and `0.0` transaction cost.
    pub skip_rebalance: Option<Vec<bool>>,
    /// Enable signed (long/short) stateful NAV account execution with EOD/intraday bankruptcy floor.
    pub allow_short: bool,
    /// When `true` (default), Phase 1 executes sells so net sell proceeds fund Phase 2 buys.
    /// When `false`, buys are funded strictly from pre-existing cash before sells settle.
    pub sell_before_buy: bool,
    /// Optional per-asset contract multipliers (length `n_assets`, finite `> 0.0`).
    /// `None` defaults to `1.0` for all assets.
    pub contract_multipliers: Option<Vec<f64>>,
    /// Per-fill brokerage-only minimum commission floor in account currency (default `0.0`).
    pub min_commission: f64,
    /// Optional explicit buy-side brokerage commission rate separated from statutory/slippage rates.
    pub buy_commission_rate: Option<f64>,
    /// Optional explicit sell-side brokerage commission rate separated from stamp/statutory/slippage rates.
    pub sell_commission_rate: Option<f64>,
}

impl Default for NavAccountConfig {
    fn default() -> Self {
        Self {
            booksize: 1.0,
            schedule: RebalanceSchedule::Daily,
            warmup_days: 1,
            allow_cash: true,
            lot_size: None,
            lot_rounding: LotRoundingPolicy::Floor,
            slippage_model: NavSlippageModel::Flat,
            min_trade_delta: 0.0,
            skip_rebalance: None,
            allow_short: false,
            sell_before_buy: true,
            contract_multipliers: None,
            min_commission: 0.0,
            buy_commission_rate: None,
            sell_commission_rate: None,
        }
    }
}

/// Output of the compounding NAV account kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct NavAccountOutput {
    pub ret: Vec<f64>,
    pub nav: Vec<f64>,
    pub pnl: Vec<f64>,
    /// Two-sided daily turnover (`traded_notional / prev_nav`).
    pub turnover: Vec<f64>,
    /// Total daily fee/slippage cost divided by `prev_nav`.
    pub cost: Vec<f64>,
    /// Daily EOD active holding count.
    pub n_holdings: Vec<usize>,
    /// Daily EOD cash ratio (`cash / nav`).
    pub cash_ratio: Vec<f64>,
    /// Row-major `(n_dates, n_assets)` EOD realized weights.
    pub realized_weights: Vec<f64>,
}

/// Two-phase continuous settlement result for one rebalance event.
#[derive(Debug, Clone, PartialEq)]
pub struct ContinuousSettlement {
    pub new_vals: Vec<f64>,
    pub new_cash: f64,
    pub total_traded: f64,
    pub total_fee: f64,
    pub sell_vals: Vec<f64>,
    pub buy_vals: Vec<f64>,
}

/// Settlement output for one integer-lot or signed rebalance step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LotSettlement {
    pub new_cash: f64,
    pub total_traded: f64,
    pub total_fee: f64,
}
```

### 1.2 Public Functions

```rust
/// Resolve `LimitRule::Auto` against a [`FeeSchedule`] (`CnCbPit → CnCbPit`,
/// `CnAsharePit → CnAsharePit`, `Constant → ColumnsOnly`) while keeping
/// `tradability ⊥ cost` in the core module DAG.
pub const fn resolve_limit_rule_for_schedule(rule: LimitRule, schedule: FeeSchedule) -> LimitRule {
    let default_rule = match schedule {
        FeeSchedule::CnCbPit => LimitRule::CnCbPit,
        FeeSchedule::CnAsharePit => LimitRule::CnAsharePit,
        FeeSchedule::Constant => LimitRule::ColumnsOnly,
    };
    resolve_effective_limit_rule(rule, default_rule)
}

/// Flat-rate sells-first long-only continuous settlement (thin wrapper over
/// [`settle_continuous_rebalance_with_fees`] with `sell_before_buy = true`).
#[allow(
    clippy::too_many_arguments,
    reason = "Direct step settlement contract across market, tradability, cash, and flat cost slices"
)]
pub fn settle_continuous_rebalance(
    old_vals: &[f64],
    target_vals: &[f64],
    can_buy: &[bool],
    can_sell: &[bool],
    cash: f64,
    buy_rate: f64,
    sell_rate: f64,
    adv_row: Option<&[f64]>,
    slippage_model: NavSlippageModel,
) -> ContinuousSettlement;

/// Unified long-only continuous settlement supporting `sell_before_buy: bool`, `SqrtImpact`,
/// and brokerage-only minimum commission floor via exact fixed-point cash scaling.
///
/// Replaces both `pipeline_runner.rs:2956` (`settle_continuous_buy_then_sell`) and
/// `pipeline_runner.rs:3224` (`settle_long_only_continuous_with_min_comm`).
#[allow(
    clippy::too_many_arguments,
    reason = "Unified long-only continuous settlement contract across slices, fee split, and sequencing flag"
)]
pub fn settle_continuous_rebalance_with_fees(
    old_vals: &[f64],
    target_vals: &[f64],
    can_buy: &[bool],
    can_sell: &[bool],
    cash: f64,
    fee_params: NavFeeParams,
    adv_row: Option<&[f64]>,
    sell_before_buy: bool,
) -> ContinuousSettlement;

/// Flat-rate sells-first long-only integer-lot settlement (thin wrapper over
/// [`settle_lot_rebalance_step_with_fees`] with `sell_before_buy = true`).
#[allow(
    clippy::too_many_arguments,
    reason = "Direct lot-step settlement contract across shares, prices, tradability, caps, and flat costs"
)]
pub fn settle_lot_rebalance_step(
    shares: &mut [f64],
    exec_px: &[f64],
    target_vals: &[f64],
    can_buy: &[bool],
    can_sell: &[bool],
    cash: f64,
    buy_rate: f64,
    sell_rate: f64,
    lot_size: usize,
    adv_row: Option<&[f64]>,
    slippage_model: NavSlippageModel,
    lot_rounding: LotRoundingPolicy,
    max_vals: Option<&[f64]>,
) -> LotSettlement;

/// Unified long-only integer-lot settlement supporting `sell_before_buy: bool`,
/// `LotRoundingPolicy::{Floor, Nearest, GreedyTopup}`, `max_vals` ceilings, `SqrtImpact`,
/// and brokerage-only minimum commission floors.
///
/// Replaces `pipeline_runner.rs:3343` (`settle_long_only_lot_with_min_comm`) and the
/// double-call buy-before-sell branch at `pipeline_runner.rs:5425–5457`.
#[allow(
    clippy::too_many_arguments,
    reason = "Unified long-only lot settlement contract across shares, prices, fee split, rounding, caps, and sequencing"
)]
pub fn settle_lot_rebalance_step_with_fees(
    shares: &mut [f64],
    exec_px: &[f64],
    target_vals: &[f64],
    can_buy: &[bool],
    can_sell: &[bool],
    cash: f64,
    fee_params: NavFeeParams,
    lot_size: usize,
    adv_row: Option<&[f64]>,
    lot_rounding: LotRoundingPolicy,
    max_vals: Option<&[f64]>,
    sell_before_buy: bool,
) -> LotSettlement;

/// Signed (long/short) continuous rebalance supporting limit-lock symmetry, contract multipliers
/// (`unit_px = exec_px * mult`), brokerage-only minimum commission, and `SqrtImpact` slippage.
///
/// Replaces `pipeline_runner.rs:3101` (`settle_signed_continuous_pp`).
#[allow(
    clippy::too_many_arguments,
    reason = "Signed continuous settlement contract across shares, unit prices, valuations, tradability, and fees"
)]
pub fn settle_signed_continuous_rebalance(
    shares: &mut [f64],
    unit_px: &[f64],
    old_vals: &[f64],
    target_vals: &[f64],
    can_buy: &[bool],
    can_sell: &[bool],
    cash: f64,
    fee_params: NavFeeParams,
    adv_row: Option<&[f64]>,
) -> LotSettlement;

/// Signed (long/short) integer-lot rebalance supporting limit-lock symmetry, contract multipliers,
/// `round_target_shares`, brokerage-only minimum commission, and `SqrtImpact` slippage.
///
/// Replaces `pipeline_runner.rs:3166` (`settle_signed_lot_pp`).
#[allow(
    clippy::too_many_arguments,
    reason = "Signed lot settlement contract across shares, unit prices, targets, tradability, fees, and rounding"
)]
pub fn settle_signed_lot_rebalance_step(
    shares: &mut [f64],
    unit_px: &[f64],
    target_vals: &[f64],
    can_buy: &[bool],
    can_sell: &[bool],
    cash: f64,
    fee_params: NavFeeParams,
    lot_size: usize,
    adv_row: Option<&[f64]>,
    lot_rounding: LotRoundingPolicy,
) -> LotSettlement;

/// Replay an explicit `(n_dates × n_assets)` weight matrix under compounding NAV sizing.
#[allow(
    clippy::too_many_arguments,
    reason = "Matrix replay entrypoint taking borrowed market planes, cost schedules, and NavAccountConfig"
)]
pub fn run_nav_account_weights(
    w: &[f64],
    close: &[f64],
    execution_price: &[f64],
    tradable_state: &[TradableState],
    adv: Option<&[f64]>,
    n_dates: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    daily_costs: Option<&[MatrixCostDecl]>,
    config: &NavAccountConfig,
) -> Result<NavAccountOutput, ExecError>;

/// Closed-loop compounding NAV execution kernel invoking `decide(t, h_prev, can_buy, can_sell, tot_eq)`
/// on every active non-skipped day `t >= config.warmup_days`.
#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "Closed-loop execution entrypoint taking borrowed market planes, cost schedules, config, and decision callback"
)]
pub fn run_nav_account_closed_loop<F>(
    close: &[f64],
    execution_price: &[f64],
    tradable_state: &[TradableState],
    adv: Option<&[f64]>,
    n_dates: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    daily_costs: Option<&[MatrixCostDecl]>,
    config: &NavAccountConfig,
    decide: &mut F,
) -> Result<NavAccountOutput, ExecError>
where
    F: FnMut(usize, &[f64], &[bool], &[bool], f64) -> Result<Option<Vec<f64>>, ExecError>;
```

### 1.3 Explicit Resolution of `pipeline_runner.rs:3286–3304` vs. `nav_account.rs:402–447` Divergence

During pre-ADR-015 convergence, two divergent minimum-commission buy-scaling implementations existed for long-only continuous settlement:

| Aspect | Retired Heuristic (`pipeline_runner.rs:3286–3304`) | Canonical Exact Solver (`nav_account.rs:402–447`, **Ratified**) |
|---|---|---|
| **Loop Iterations** | 6 iterations | **Up to 16 iterations** |
| **Scaling Formula** | `scale = (avail / total_out).clamp(0.0, 1.0) * 0.999999` (ad-hoc damping factor leaves unspent cash and mis-scales fixed-floor orders) | Partition active buys (`bv > 1e-12`) into fixed-floor (`bv * buy_comm_rate < min_commission` → add `min_commission` to `sum_fixed_min`, `bv * (1 + buy_extra_base + impact_r)` to `sum_var_need`) vs. proportional (`bv + fee_i` to `sum_var_need`); **`scale = ((avail_cash - sum_fixed_min) / sum_var_need).clamp(0.0, 1.0)`** (zero damping) |
| **Infeasible Floor Handling** | None during scaling; post-loop silently skips individual orders failing `bv + fee <= *cur_cash + 1e-6` (`L3309`) | When `avail_cash <= sum_fixed_min || sum_var_need <= 1e-12`, deterministically drops the smallest positive buy order (tie-break: lowest asset index) and continues iterating |
| **Cash Conservation** | Approximate (`1e-6` skip guard) | Exact: `sum(new_vals) + new_cash + total_fee == sum(old_vals) + cash` within `1e-10`, `new_cash >= 0.0` (snapping `|new_cash| < 1e-10` to `0.0`) |

**Ratified Contract**: `settle_continuous_rebalance_with_fees` uses the **exact 16-iteration `(avail_cash - sum_fixed_min) / sum_var_need` solver** unconditionally for **both** `sell_before_buy == true` (buys funded by `cash + sell_val_sum - sell_fee_sum`) and `sell_before_buy == false` (buys funded strictly by pre-existing `cash.max(0.0)`, after which sells execute without modifying bought positions and add `sell_val_sum - sell_fee_sum` to cash).

### 1.4 Sequencing Invariants (`sell_before_buy: bool`) & Stage 2 Replacement Map

1. **Integer-Lot Sequencing (`settle_lot_rebalance_step_with_fees`)**:
   - **`sell_before_buy == true`**: Phase 1 sells (`tgt_val <= 1e-12` liquidates full holding to clear odd-lot residuals; partial sells round `(cur_val - tgt_val) / (px * lot)` half-away-from-zero). Phase 2 buys skip any asset sold in Phase 1 when `lot_rounding != Floor` (`sold_in_phase1`). Phase 3 (`GreedyTopup`) allocates 1-lot increments to buyable assets ordered by descending positive weight deficit `tgt_val / total_eq - cur_val / total_eq` (tie-break: ascending asset index), enforcing `max_vals` (or 1-lot-above-floor ceiling when `max_vals == None`) and incremental minimum-commission cost `inc_fee = (fill_cost(bv_prev + lot_val) - bf_prev).max(0.0)`.
   - **`sell_before_buy == false`**: Phase 1 runs buys + optional Phase 3 `GreedyTopup` strictly against pre-existing `cash` (`avail_cash = cash`), recording `bought_in_phase[i] = after > before + 1e-12`. Phase 2 then runs sells skipping any asset with `bought_in_phase[i] == true` so an upward lot rounding (`Nearest` / `GreedyTopup`) is never immediately sold back on the same bar.
2. **Stage 2 L3 `pipeline_runner.rs` Deletion Map (`~714` Prod LOC Removed)**:

| Deleted Duplicate in `crates/alfars-lab/src/pipeline_runner.rs` | Lines Deleted | Replaced By in `alfars-executor` |
|---|---|---|
| `effective_pseudo_rate` | `L2928–2951` | `cost::NavSlippageModel::effective_rate` |
| `settle_continuous_buy_then_sell` | `L2956–3042` | `nav_account::settle_continuous_rebalance_with_fees(..., sell_before_buy: false)` |
| `PpFeeSplit` (`impact_rate`, `fill_cost`) | `L3046–3096` | `cost::NavFeeParams` (`from_commission_and_extra`) |
| `settle_signed_continuous_pp` | `L3101–3161` | `nav_account::settle_signed_continuous_rebalance` |
| `settle_signed_lot_pp` | `L3166–3220` | `nav_account::settle_signed_lot_rebalance_step` |
| `settle_long_only_continuous_with_min_comm` | `L3224–3338` | `nav_account::settle_continuous_rebalance_with_fees` |
| `settle_long_only_lot_with_min_comm` | `L3343–3641` | `nav_account::settle_lot_rebalance_step_with_fees` |

### 1.5 Caller Audit Table

| Symbol | Concrete Production / Contract Callers |
|---|---|
| `LotRoundingPolicy` (re-export), `RebalanceSchedule` | `crates/alfars-lab/src/{t2_weights.rs:31–32,2289, research_opt.rs:36,2772, pipeline_runner.rs:5327, records.rs:21,455}`, `crates/alfars-py/src/{lab_backtest.rs:160, factor.rs:229}`, `legacy::serial_matrix` |
| `NavAccountConfig`, `NavAccountOutput`, `run_nav_account_weights` | `crates/alfars-lab/src/t2_weights.rs:31–33,2575`, `crates/alfars-py` Stage 3 `simulate_nav_backtest`, `crates/alfars/benches/executor_matching.rs`, `crates/alfars-executor/tests/{executor_features.rs, nav_account_lot_rounding.rs}` |
| `run_nav_account_closed_loop` | `crates/alfars-lab/src/research_opt.rs:36,2887`, `run_nav_account_weights` |
| `resolve_limit_rule_for_schedule` | `crates/alfars-lab/src/t2_weights.rs:1319,2633,2689`, `crates/alfars-lab/src/pipeline_runner.rs:4330` |
| `ContinuousSettlement`, `settle_continuous_rebalance`, `settle_continuous_rebalance_with_fees` | `crates/alfars-lab/src/pipeline_runner.rs:5469–5508`, `run_nav_account_closed_loop`, `crates/alfars-executor/tests/public_api_contract.rs` |
| `LotSettlement`, `settle_lot_rebalance_step`, `settle_lot_rebalance_step_with_fees` | `crates/alfars-lab/src/pipeline_runner.rs:5390–5457`, `run_nav_account_closed_loop`, `crates/alfars-executor/tests/nav_account_lot_rounding.rs` |
| `settle_signed_continuous_rebalance`, `settle_signed_lot_rebalance_step` | `crates/alfars-lab/src/pipeline_runner.rs:5351–5384`, `run_nav_account_closed_loop` |

---

## 2. `intraday` — Pure Intraday Snapshot & FIFO MBO `LimitOrderBook` Engine

`intraday` (`crates/alfars-executor/src/intraday.rs`) absorbs the entire pure, zero-Arrow, zero-`alfars-data`, zero-FS intraday matching engine from `crates/alfars-lab/src/pseudo_prod_intraday.rs:36–337, 1888–4341` (`~2,563` prod + `192` test LOC).

**Strict L2 ↔ L3 Split**:
- **Moves to L2 `alfars-executor::intraday`**: All pure data types (`IntradayMatchMode`, `IntradayExecutionAttribution`, `PriceLevel`, `SnapshotBookEvent`, `BookSide`, `MboEventType`, `MboEvent`, `IntradayMatchIndex`, `IntradayDayExecutionRequest`, `IntradayDayExecutionResult`, `IntradayStepOptions`, `IntradayReplayConfig`, `IntradayReplayResult`), snapshot sweep matching, deterministic price-time FIFO MBO `LimitOrderBook`, fill trimming, Phase 0 two-leg futures roll, `GreedyTopup`, `merge_attribution`, `execute_intraday_rebalance_step`, `execute_intraday_rebalance_step_with_options`, `run_intraday_replay`, and all 192 LOC of pure unit tests.
- **Remains strictly in L3 `alfars-lab/src/pseudo_prod_intraday.rs`**: `load_intraday_match_index` (`L338–1887`, Arrow/Parquet table loading, Wind integer-price scaling, cross-midnight `SessionClock` projection, and schema validation), which constructs the L2 `IntradayMatchIndex` via `IntradayMatchIndex::from_snapshot_sessions` or `IntradayMatchIndex::from_mbo_sessions` and maps `ExecError::CutoffViolation → LabError::Lookahead` and other `ExecError` → `LabError::Internal`.

### 2.1 Public Types & Pure Index Constructors

```rust
use std::collections::BTreeMap;

use alfars_core::time::Date;
use alfars_portfolio::LotRoundingPolicy;

use crate::error::ExecError;

/// Intraday execution matching mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntradayMatchMode {
    /// Multi-level L1/L2 depth-book snapshot sweep matching.
    Snapshot,
    /// Full L2/L3 Market-By-Order (MBO) deterministic price-time FIFO queue replay.
    Lob,
}

/// Realized intraday execution attribution aggregated over orders & sessions.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct IntradayExecutionAttribution {
    pub total_intended_notional: f64,
    pub total_filled_notional: f64,
    pub fill_rate: f64,
    pub unfilled_ratio: f64,
    pub spread_cost_bps: f64,
    pub market_impact_bps: f64,
    pub total_slippage_bps: f64,
    pub total_orders: usize,
    pub filled_orders: usize,
    pub partial_fill_orders: usize,
    pub unfilled_orders: usize,
    pub matched_sessions: usize,
}

/// Single price-quantity level on an order book snapshot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PriceLevel {
    pub price: f64,
    pub qty: f64,
}

/// Canonical L1/L2 depth snapshot event within a trading session.
#[derive(Debug, Clone, PartialEq)]
pub struct SnapshotBookEvent {
    pub timestamp_us: i64,
    pub seq: usize,
    pub bids: Vec<PriceLevel>,
    pub asks: Vec<PriceLevel>,
    pub last_px: Option<f64>,
    pub limit_up: Option<f64>,
    pub limit_down: Option<f64>,
}

/// Order side in MBO / LOB replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BookSide {
    Buy,
    Sell,
}

/// Normalized MBO event kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MboEventType {
    Add,
    Cancel,
    Trade,
    Modify,
}

/// Canonical L2/L3 Market-By-Order event within a trading session.
#[derive(Debug, Clone, PartialEq)]
pub struct MboEvent {
    pub timestamp_us: i64,
    pub source_rank: u8,
    pub seq: usize,
    pub event_type: MboEventType,
    pub side: Option<BookSide>,
    pub price: f64,
    pub qty: f64,
    pub order_id: u64,
    pub bid_order_id: u64,
    pub ask_order_id: u64,
}

/// Immutable, cutoff-pruned intraday matching index keyed by `(trade_date_ymd, symbol)`.
#[derive(Debug, Clone)]
pub struct IntradayMatchIndex { /* private cutoff_ymd & MatchIndexPayload */ }

impl IntradayMatchIndex {
    /// Pure in-memory constructor for L1/L2 snapshot sessions (called by L3 `load_intraday_match_index`,
    /// benchmarks, and offline contract tests).
    pub fn from_snapshot_sessions(
        cutoff_ymd: i32,
        sessions: BTreeMap<(i32, String), Vec<SnapshotBookEvent>>,
    ) -> Self;

    /// Pure in-memory constructor for L2/L3 MBO sessions (called by L3 `load_intraday_match_index`,
    /// benchmarks, and offline contract tests).
    pub fn from_mbo_sessions(
        cutoff_ymd: i32,
        sessions: BTreeMap<(i32, String), Vec<MboEvent>>,
    ) -> Self;

    pub fn mode(&self) -> IntradayMatchMode;
    pub fn cutoff_ymd(&self) -> i32;
    pub fn session_count(&self) -> usize;
    pub fn event_count(&self) -> usize;
    pub fn has_session(&self, date: Date, symbol: &str) -> bool;
    pub fn snapshot_events(&self, date: Date, symbol: &str) -> Option<&[SnapshotBookEvent]>;
    pub fn mbo_events(&self, date: Date, symbol: &str) -> Option<&[MboEvent]>;
}

/// Single-day intraday rebalance execution request.
pub struct IntradayDayExecutionRequest<'a> {
    pub exec_date: Date,
    pub symbols: &'a [String],
    pub shares: &'a mut [f64],
    pub cash: f64,
    pub target_vals: &'a [f64],
    pub fallback_exec_px: &'a [f64],
    pub can_buy: &'a [bool],
    pub can_sell: &'a [bool],
    pub buy_fee_rate: f64,
    pub sell_fee_rate: f64,
    pub lot_size: Option<f64>,
    pub lot_rounding: LotRoundingPolicy,
    pub sell_before_buy: bool,
    pub max_vals: Option<&'a [f64]>,
    pub exec_field: &'a str,
}

/// Single-day intraday rebalance settlement & attribution result.
#[derive(Debug, Clone, PartialEq)]
pub struct IntradayDayExecutionResult {
    pub new_cash: f64,
    pub total_traded_notional: f64,
    pub attribution: IntradayExecutionAttribution,
}

/// Extended per-day intraday execution options (signed shorting, contract multipliers,
/// dominant-contract routing + two-leg rolls, and brokerage-only minimum commission).
pub struct IntradayStepOptions<'a> {
    pub allow_short: bool,
    pub contract_multipliers: Option<&'a [f64]>,
    pub min_commission: f64,
    pub buy_commission_rate: Option<f64>,
    pub sell_commission_rate: Option<f64>,
    pub buy_extra_rate: f64,
    pub sell_extra_rate: f64,
    pub routing_symbols: Option<&'a [Option<String>]>,
    pub held_contract: Option<&'a mut [Option<String>]>,
}

impl Default for IntradayStepOptions<'_> { /* all flags false / 0.0 / None */ }

/// Multi-day intraday replay configuration.
pub struct IntradayReplayConfig<'a> {
    pub dates: &'a [Date],
    pub symbols: &'a [String],
    pub close: &'a [f64],
    pub fallback_exec_px: &'a [f64],
    pub can_buy: &'a [bool],
    pub can_sell: &'a [bool],
    pub target_weights: &'a [f64],
    pub booksize: f64,
    pub warmup_days: usize,
    pub allow_short: bool,
    pub contract_multipliers: Option<&'a [f64]>,
    pub routing_symbols: Option<&'a [Option<String>]>,
    pub buy_commission_rates: &'a [f64],
    pub sell_commission_rates: &'a [f64],
    pub buy_extra_rates: &'a [f64],
    pub sell_extra_rates: &'a [f64],
    pub min_commission: f64,
    pub lot_size: Option<f64>,
    pub lot_rounding: LotRoundingPolicy,
    pub sell_before_buy: bool,
    pub exec_field: &'a str,
    pub min_trade_delta: f64,
    pub skip_rebalance: Option<&'a [bool]>,
}

/// Multi-day intraday replay output with signed realized weights and held-contract state.
#[derive(Debug, Clone, PartialEq)]
pub struct IntradayReplayResult {
    pub nav: Vec<f64>,
    pub returns: Vec<f64>,
    pub pnl: Vec<f64>,
    pub turnover: Vec<f64>,
    pub cash_ratio: Vec<f64>,
    pub n_holdings: Vec<usize>,
    pub realized_weights: Vec<f64>,
    pub held_contract: Vec<Option<String>>,
    pub attribution: IntradayExecutionAttribution,
}
```

### 2.2 Public Functions & Behavioral Guarantees

```rust
/// Aggregate a single-day attribution record into a running multi-day accumulator using
/// filled-notional weighted averages for `spread_cost_bps`, `market_impact_bps`, and `total_slippage_bps`.
pub fn merge_attribution(
    acc: &mut IntradayExecutionAttribution,
    day: &IntradayExecutionAttribution,
);

/// Execute one day's intraday rebalance with default [`IntradayStepOptions`].
pub fn execute_intraday_rebalance_step(
    index: &IntradayMatchIndex,
    req: IntradayDayExecutionRequest<'_>,
) -> Result<IntradayDayExecutionResult, ExecError>;

/// Execute one day's intraday rebalance with signed, multiplier, roll-day, and min-commission options.
pub fn execute_intraday_rebalance_step_with_options(
    index: &IntradayMatchIndex,
    req: IntradayDayExecutionRequest<'_>,
    opts: IntradayStepOptions<'_>,
) -> Result<IntradayDayExecutionResult, ExecError>;

/// Multi-day intraday replay engine consuming `alfars_portfolio::{mark_to_market_into, apply_weight_deadzone_into}`.
pub fn run_intraday_replay(
    index: &IntradayMatchIndex,
    cfg: &IntradayReplayConfig<'_>,
) -> Result<IntradayReplayResult, ExecError>;
```

#### Behavioral & Fail-Closed Guarantees

1. **Strict PIT Cutoff Gate**: If `exec_ymd > index.cutoff_ymd()`, returns `Err(ExecError::CutoffViolation)` before inspecting any order book or mutating `req.shares`.
2. **Fail-Closed Missing Sessions**: Any symbol lacking intraday events for `(exec_ymd, route_sym)` fills `0.0` shares and increments `unfilled_orders += 1` (never fabricates fills from daily bars).
3. **Snapshot Sweep Semantics (`IntradayMatchMode::Snapshot`)**:
   - `exec_field == "open"` sweeps usable snapshot `[0]`; `"close"` sweeps `[usable.len() - 1]`; all other values (`"vwap"`) sweep up to `MAX_VWAP_SLICES = 8` evenly spaced snapshots with unfilled carry-forward across slices.
   - Respects per-snapshot `limit_up` (skips ask levels `price > limit_up + 1e-9`) and `limit_down` (skips bid levels `price < limit_down - 1e-9`).
4. **Deterministic Price-Time FIFO `LimitOrderBook` Semantics (`IntradayMatchMode::Lob`)**:
   - Integer price ticks (`(price * 10_000.0).round() as i64`); synthetic strategy order tagged with `OUR_ORDER_ID = u64::MAX` (`is_ours = true`), never matched by our own sweeps.
   - `MboEventType::Modify` preserves FIFO queue priority **only** when side and price tick are unchanged and `ev.qty <= order.qty + 1e-12`; any price/side change or quantity increase moves the order to the tail of its price level.
   - `exec_field == "vwap"` injects passively at own-side touch (or sweeps opposite if own side is empty); `"open"` / `"close"` (`close` injects at `max(open_idx, 9 * len / 10)`) sweeps opposite touch aggressively first and rests any unfilled remainder passively behind `queue_ahead`.
   - Trade-through fills our resting order immediately; same-level trades consume `queue_ahead` front-to-back before filling our order.
5. **Lot & Minimum-Commission Cash Trimming**:
   - `trim_fills_to_lot` trims executed `(price, qty)` fill segments down to an integer multiple of `lot_size` by popping from the **last/worst** filled segment first.
   - `trim_buy_fills_to_cash_and_lot` additionally trims buy segments when `min_commission > 0.0` until `notional + compute_fill_cost(...) <= avail_cash + 1e-10`, guaranteeing strict non-negative cash in long-only mode.
6. **Phase 0 Two-Leg Futures Roll**:
   - Whenever `held_contract[i]` differs from today's active `routing_symbols[i]` and `|cur_shares| > 1e-12`, Leg 1 closes the expiring contract on its own intraday book (`lot_size = None` to avoid odd-lot residuals).
   - If Leg 1 leaves `|rem_shares| > 1e-12`, marks `roll_unclosed[i] = true`, retains `held_contract[i]`, and **skips** Leg 2 so overlapping positions never mix in one product slot.
7. **Bankruptcy Equity Floor (`run_intraday_replay`)**: If pre-rebalance or EOD `equity <= 0.0`, zeroes `shares`, `cash`, `held_contract`, and `realized_weights`, freezes `nav = 0.0` for all subsequent days, and emits `returns[t] = -1.0` (when `prev_nav > 1e-12`).

### 2.3 Caller Audit Table

| Symbol | Concrete Production / Contract Callers |
|---|---|
| `IntradayMatchMode`, `IntradayMatchIndex::{from_snapshot_sessions, from_mbo_sessions, mode, cutoff_ymd, session_count, event_count, has_session, snapshot_events, mbo_events}`, `PriceLevel`, `SnapshotBookEvent`, `BookSide`, `MboEventType`, `MboEvent` | `crates/alfars-lab/src/pseudo_prod_intraday.rs` (`load_intraday_match_index` L3 Arrow loader), `crates/alfars-lab/src/pipeline_runner.rs:5308`, `crates/alfars-lab/tests/pseudo_prod_intraday.rs`, `crates/alfars/benches/executor_matching.rs` |
| `IntradayExecutionAttribution`, `merge_attribution` | `crates/alfars-lab/src/pipeline_runner.rs:5346`, `crates/alfars-lab/src/reports.rs`, `run_intraday_replay` |
| `IntradayDayExecutionRequest`, `IntradayDayExecutionResult`, `IntradayStepOptions`, `execute_intraday_rebalance_step`, `execute_intraday_rebalance_step_with_options` | `crates/alfars-lab/src/pipeline_runner.rs:5313–5343`, `crates/alfars-lab/tests/pseudo_prod_intraday.rs`, `run_intraday_replay` |
| `IntradayReplayConfig`, `IntradayReplayResult`, `run_intraday_replay` | `crates/alfars-lab/tests/pseudo_prod_intraday.rs`, `crates/alfars/benches/executor_matching.rs`, `crates/alfars-executor/tests/public_api_contract.rs` |

---

## 3. Stage 3 Criterion Benchmarks (`crates/alfars/benches/`)

All benchmarks MUST run 100% offline using deterministic xorshift64* synthetic fixtures (zero external disk data, zero `rand` dependency) and pass `cargo bench --bench <name> -- --test`.

1. **`crates/alfars/benches/executor_matching.rs`** (replaces the 24-line no-op `MatchingDecl`/`BarPathDecl` stub):
   - Group `"executor_matching"` containing five real core execution benchmarks:
     1. `nav_account_continuous_250x500`: `run_nav_account_weights` continuous compounding (`250` days × `500` assets, `TradableState` with 2% limit-locks/suspensions).
     2. `nav_account_lot_greedy_topup_250x200`: `run_nav_account_weights` with `lot_size: Some(100)`, `LotRoundingPolicy::GreedyTopup`, `NavSlippageModel::SqrtImpact`, and `min_commission: 5.0`.
     3. `intraday_snapshot_replay_20x50`: `run_intraday_replay` in `IntradayMatchMode::Snapshot` (`20` days × `50` symbols × `10`-level depth snapshots, `"vwap"` 8-slice sweep).
     4. `intraday_lob_fifo_replay_10x20`: `run_intraday_replay` in `IntradayMatchMode::Lob` (`10` days × `20` symbols × `Add`/`Cancel`/`Modify`/`Trade` FIFO MBO streams).
     5. `t1_nav_flat_core_250x500`: `t1_nav_flat_core` with `1%` staggered suspension spans.
2. **`crates/alfars/benches/executor_matrix_screen.rs`**:
   - Migrate imports from `alfars::executor::research::{NavMode, T1CostDecl, t1_nav_flat_bench}` to `alfars::executor::t1::{NavMode, t1_nav_flat_core}` + `alfars::executor::cost::T1CostDecl`.
   - Retire `t1_nav_flat_bench` (and its production `.expect()`).
3. **`crates/alfars/benches/executor_matrix_screen_gpu.rs`**:
   - Update `T1CostDecl` import from `alfars::executor::research::T1CostDecl` to `alfars::executor::cost::T1CostDecl`; preserve hard-skip contract when CUDA/NVRTC is absent.

---

## 4. Stage 3 Synchronized 3-Place Python Execution Surface

Every addition and repair below MUST stay synchronized across all three files:
1. `crates/alfars-py/src/lib.rs` (plus module implementations in `crates/alfars-py/src/{backtest_records.rs, factor.rs, reports.rs, conversions.rs}`)
2. `py-alfars/alfars/__init__.py` (`from alfars._core import ...` and `__all__`)
3. `py-alfars/alfars/__init__.pyi` (complete type annotations & docstrings)

### 4.1 New Stateless Function: `alfars.simulate_nav_backtest`

Exposes core `nav_account::run_nav_account_weights` + `cost::resolve_daily_costs` directly to Python without requiring an `AlfarsLab` instance:

```python
def simulate_nav_backtest(
    weights: Sequence[Sequence[float]] | np.ndarray,
    close: Sequence[Sequence[float]] | np.ndarray,
    *,
    execution_price: Sequence[Sequence[float]] | np.ndarray | None = None,
    tradable_state: Sequence[Sequence[int]] | np.ndarray | None = None,
    adv: Sequence[Sequence[float]] | np.ndarray | None = None,
    dates: Sequence[date | datetime | int | str] | None = None,
    booksize: float = 1.0,
    schedule: Literal["daily", "sparse"] | str = "daily",
    rebalance_threshold: float = 0.0,
    warmup_days: int = 1,
    allow_cash: bool = True,
    allow_short: bool = False,
    sell_before_buy: bool = True,
    buy_fee: float = 0.0,
    sell_fee: float = 0.0,
    buy_slippage: float = 0.0,
    sell_slippage: float = 0.0,
    fee_schedule: Literal["constant", "cn_ashare_pit", "cn_cb_pit"] | str = "constant",
    lot_size: int | None = None,
    lot_rounding: Literal["floor", "nearest", "greedy_topup"] | str = "floor",
    slippage_model: Literal["flat", "sqrt_impact"] | str = "flat",
    impact_bps: float = 0.0,
    adv_floor: float = 100.0,
    min_trade_delta: float = 0.0,
    skip_rebalance: Sequence[bool] | None = None,
    contract_multipliers: Sequence[float] | None = None,
    min_commission: float = 0.0,
    buy_commission_rate: float | None = None,
    sell_commission_rate: float | None = None,
) -> dict[str, np.ndarray]: ...
```

- **Input Semantics & Validation**:
  - `weights` and `close` must be 2D numeric arrays of identical positive shape `(T, N)`; `execution_price` defaults to `close` when `None`.
  - `tradable_state`: `None` defaults to all `TradableState::Normal` (`0`); otherwise 2D integer codes in `0..=5` (`0=Normal`, `1=Suspended`, `2=LimitUp`, `3=LimitDown`, `4=OutsideParticipation`, `5=Delisted`; rejects `bool` and out-of-range codes with `ValueError`).
  - `fee_schedule`: `"constant"` (default) | `"cn_ashare_pit"` | `"cn_cb_pit"`. When `fee_schedule != "constant"`, `dates` is mandatory with length `T` (else `ValueError`) and expands daily costs via `cost::resolve_daily_costs`.
  - `schedule`: `"daily"` | `"sparse"` (with `rebalance_threshold >= 0.0` finite).
  - `lot_size`: `None` or integer `>= 1` (rejects `bool` and `<= 0` with `ValueError`).
  - `slippage_model`: `"flat"` | `"sqrt_impact"` (validates finite `impact_bps >= 0.0` and `adv_floor > 0.0`).
  - All rates (`buy_fee`, `sell_fee`, `buy_slippage`, `sell_slippage`, `min_commission`, `min_trade_delta`, optional commission overrides) must be finite `>= 0.0`; `booksize` must be finite `> 0.0`.
- **Return Dictionary Keys**:
  - `"ret"`: 1D `np.ndarray[float64]` shape `(T,)`
  - `"nav"`: 1D `np.ndarray[float64]` shape `(T,)`
  - `"pnl"`: 1D `np.ndarray[float64]` shape `(T,)`
  - `"turnover"`: 1D `np.ndarray[float64]` shape `(T,)`
  - `"cost"`: 1D `np.ndarray[float64]` shape `(T,)`
  - `"n_holdings"`: 1D `np.ndarray[int64]` shape `(T,)`
  - `"cash_ratio"`: 1D `np.ndarray[float64]` shape `(T,)`
  - `"realized_weights"`: 2D `np.ndarray[float64]` shape `(T, N)`

### 4.2 New Stateless Function: `alfars.evaluate_t1_nav`

Exposes core panic-free `t1::t1_nav_flat_core` directly to Python:

```python
def evaluate_t1_nav(
    weights: Sequence[Sequence[float]] | np.ndarray,
    close: Sequence[Sequence[float]] | np.ndarray,
    *,
    exec_price: Sequence[Sequence[float]] | np.ndarray | None = None,
    buy_fee: float = 0.0005,
    sell_fee: float = 0.0015,
    buy_slippage: float = 0.001,
    sell_slippage: float = 0.001,
    capital: float = 1.0,
    nav_mode: Literal["compound", "additive", "Compound", "Additive"] | str = "compound",
    prev_weights: Sequence[float] | np.ndarray | None = None,
    prev_closes: Sequence[float] | np.ndarray | None = None,
) -> dict[str, object]: ...
```

- **Input Semantics & Validation**:
  - `weights`, `close`, and optional `exec_price` (defaults to `close`) must be 2D `float64` arrays of identical shape `(T, N)` with `T >= 1, N >= 1`.
  - `nav_mode`: accepts `"compound" | "Compound"` → `NavMode::Compound` and `"additive" | "Additive"` → `NavMode::Additive` (else `ValueError`).
  - `capital` finite `> 0.0`; all four cost rates finite `>= 0.0`.
  - `prev_weights` / `prev_closes`, when provided, must be 1D arrays of length `N`.
- **Return Dictionary Keys**:
  - `"nav"`: 1D `np.ndarray[float64]` shape `(T + 1,)` (`nav[0] == capital`)
  - `"ret"`: 1D `np.ndarray[float64]` shape `(T,)`
  - `"freeze_events"`: `list[dict[str, int | None]]` — each entry carries `{"instrument": int, "start": int, "end": int | None, "days": int}`.

### 4.3 Python Error Mapper (`exec_err_to_py`)

Added to `crates/alfars-py/src/conversions.rs` and used by both stateless functions:
- `ExecError::CutoffViolation` → `LookaheadError`
- `ExecError::ResourceLimit(_)` → `PyMemoryError`
- `ExecError::Venue` → `PyRuntimeError`
- `ExecError::InvalidTarget | UnknownOrder | UnknownAccount | IdempotencyConflict | InsufficientFunds | InsufficientPosition | UnsupportedFormat(_) | OwnerMismatch(_) | InvalidCost(_) | Internal(_)` → `PyValueError`

### 4.4 Concrete Repairs to Existing Python Execution Classes

| Python Class | Implementation Location | Concrete Stage 3 Repairs |
|---|---|---|
| **`ExecutionSpec`** | `crates/alfars-py/src/reports.rs:286`, `__init__.pyi:3862` | Add construction-time AND `replace()`/`from_dict()` validation for `tier` (`"t1" \| "t2"`), `sizing` (`None \| "booksize" \| "nav"`), `execution` (`"vwap" \| "open" \| "close"`), `fee_schedule` (`None \| "constant" \| "cn_ashare_pit" \| "cn_cb_pit"`), `limit_rule` (`"auto" \| "columns_only" \| "cn_cb_pit" \| "cn_ashare_pit" \| "none"`), `slippage_model` (`"flat" \| "sqrt_impact"`), finite `booksize > 0.0`, `lot_size >= 1` (rejecting `bool`), finite non-negative `fee`/`slippage`/`buy_fee`/`sell_fee`/`buy_slippage`/`sell_slippage`/`impact_bps`/`min_trade_delta`, and finite `adv_floor > 0.0` when `sqrt_impact`; add `reason = "..."` to `#[allow(clippy::too_many_arguments)]` (`L319`); tighten `.pyi` fields to `Literal[...] \| str` unions and add concise `__repr__`. |
| **`ExecConfig`** | `crates/alfars-py/src/backtest_records.rs:415`, `__init__.pyi:3134` | Validate `capital.is_finite() && capital > 0.0` (rejecting `<= 0`, `NaN`, `inf`); add `capital` and `bar_form` read-only properties, `__repr__`, and class docstring; tighten `.pyi` `bar_form: Literal["matrix_screen", "faithful"] \| str`. |
| **`ReconcileConfig`** | `crates/alfars-py/src/backtest_records.rs:581`, `__init__.pyi:3277` | Validate `!plan_id.trim().is_empty()` (`ValueError` on blank string); add `plan_id` property, `__repr__`, and class docstring; sync `.pyi`. |
| **`BacktestConfig`** | `crates/alfars-py/src/backtest_records.rs:442`, `__init__.pyi:3247` | Add `reason = "..."` to `#[allow(clippy::too_many_arguments)]` (`L450`); add `__repr__` and class docstring; widen `.pyi` `impact` to `Literal["flat_bps", "square_root"] \| str`. |
| **`FactorScreenConfig`** | `crates/alfars-py/src/factor.rs:349`, `__init__.pyi:3521` | Add `reason = "..."` to `#[allow(clippy::too_many_arguments)]` (`L374`); add `__repr__`; tighten `.pyi` `nav_mode: Literal["Compound", "Additive"] \| str`. |
| **`FactorBacktestConfig`** | `crates/alfars-py/src/factor.rs:128`, `__init__.pyi` | Add `reason = "..."` to `#[allow(clippy::too_many_arguments)]` (`L161`); add `__repr__` and class docstring. |
| **`BacktestRunRecord`**, **`BacktestFill`**, **`BacktestDailySnapshot`**, **`BacktestResidual`**, **`Fill`** | `crates/alfars-py/src/backtest_records.rs:16–728`, `__init__.pyi:2975–3085,3760` | Add concise deterministic `__repr__` and class docstrings across all five read-only record classes; verify `.pyi` property types match Rust getters 1:1. |

---

## 5. Independent Pure-NumPy Reference Oracle (`t1_backtest_oracle.py`) & Offline CI Verification

Stage 3 delivers an independent pure-Python + NumPy reference oracle at **`py-alfars/tests/oracles/t1_backtest_oracle.py`** paired with offline contract & oracle test suites in **`py-alfars/tests/test_executor_core.py`** and **`py-alfars/tests/test_human_oracles.py`**.

### 5.1 Hermetic & Algorithmic Independence Contract

- **Zero Optional Dependencies**: `t1_backtest_oracle.py` MUST import strictly Python stdlib (`math`, `dataclasses`, `datetime`, `typing`, `collections`) and `numpy` — **zero `alfars`**, **zero `scipy`**, **zero `pandas`**, **zero `vectorbt`**, **zero `sklearn`**, **zero `clarabel`**, **zero `lightgbm`**.
- **CI Optional-Dependency Blocker Gate**: Both `test_executor_core.py` and the new execution oracle tests in `test_human_oracles.py` execute in `Makefile` and `.github/workflows/ci.yml` under the `sys.meta_path` optional-dependency blocker proving hermetic offline execution.
- **Explicit Synthetic Fixture Labeling**: All test panels, prices, and MBO streams used in unit tests and oracle cross-checks are explicitly labeled as synthetic mathematical verification fixtures (never presented as live market evidence).

### 5.2 Oracle Functions & Numerical Tolerances

| Oracle Function in `t1_backtest_oracle.py` | Independent Implementation Strategy | Rust / Python Target Cross-Checked | Required Parity Tolerance |
|---|---|---|---|
| `oracle_t1_nav(...)` | Pure NumPy / scalar two-leg recurrence with explicit suspension-freeze tracker (`effective`, `last_close`, open/closed freeze spans) and `Compound`/`Additive` accumulation | `alfars.evaluate_t1_nav` (`t1::t1_nav_flat_core`) | `max \|ret_rs - ret_py\| <= 1e-12`, `max \|nav_rs - nav_py\| <= 1e-12`, exact equality on `freeze_events` |
| `oracle_cn_ashare_pit_rates(d)` & `oracle_cn_cb_pit_rates(d)` | Independent date-table lookup across all 4 statutory regimes (`2015-08-01`, `2022-04-29`, `2023-08-28`) and CB `0.4 bps` exemption | `alfars.simulate_nav_backtest(..., fee_schedule=...)` & Rust `cost::cn_*_pit_*` | `<= 1e-13` on per-day cost rates and brokerage-only `min_commission` floor isolation |
| `oracle_simulate_nav_backtest(...)` | Independent daily cash/shares simulator implementing sells-first & buys-first continuous exact fixed-point min-commission scaling, integer-lot (`floor`, IEEE half-away-from-zero `nearest`, `greedy_topup`), `sqrt_impact`, signed shorting + multipliers + bankruptcy freeze, and strict equity conservation | `alfars.simulate_nav_backtest` (`nav_account::run_nav_account_weights`) | `<= 1e-11` single-step and flat multi-day; `<= 1e-10` multi-day geometric compounding with `sqrt_impact` + `min_commission`; exact `n_holdings` equality; cash conservation `<= 1e-9` and `new_cash >= -1e-12` |
| `oracle_snapshot_sweep(...)` & `oracle_lob_fifo_replay(...)` | Independent Python deque price-time FIFO book and multi-level snapshot sweeper validating queue-ahead consumption, modify priority loss vs. preservation, limit-price gates, and fill trimming | Rust `intraday` contract suite (`tests/public_api_contract.rs`) & standalone oracle unit invariants in `test_human_oracles.py` | `<= 1e-11` on filled quantity, fill VWAP, spread/impact bps, and cash conservation |
