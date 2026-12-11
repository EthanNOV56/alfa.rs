# `alfars-portfolio::{valuation, deadzone, rounding, planning}` & Stage 3 Surface Specification

> Layer: **L2 Pure-Compute Multi-Book Portfolio Construction & Rebalance Planning Plane (`alfars-portfolio` Absorbed Primitives, Planning & Python/Oracle Surface)** · Architecture: [alfars-portfolio.md](../../../architecture/modules/l2/alfars-portfolio.md) · Governing ADR: [ADR-014](../../../decisions/ADR-014-l2-pure-compute-portfolio-construction-plane-decomposition.md)

This specification defines the public and crate-internal contracts for the four pure Depth-2 portfolio math primitives absorbed vertically across `alfars-executor` and `alfars-lab` in Stage 2 (`Replace-Don't-Append`) — mark-to-market valuation and drifted weights (`valuation`), weight-level rebalance deadzone with mandatory full-exit bypass (`deadzone`), canonical lot quantization and single-asset cap headroom (`rounding`), and target-notional / T+1 `TieredAccountSnapshot` parent rebalance planning (`planning`) — together with the Stage 3 Python surface (`alfars.plan_portfolio_rebalance`, 8 `Portfolio*` class repairs) and independent pure-NumPy reference oracle (`portfolio_rebalance_oracle.py`).

## Compliance Baseline

- **Strict Acyclic Core DAG**: `valuation`, `deadzone`, and `rounding` depend strictly on `error` (peer-orthogonal: `valuation ⊥ deadzone ⊥ rounding`); `planning` depends strictly on `{error, target, rounding, valuation, deadzone}`. Zero `core → legacy` back-edges exist.
- **Replace-Don't-Append Absorption (`~591 LOC`, 17 Scattered Sites)**: Every primitive in §§1–4 deletes and replaces its duplicated ad-hoc implementations inside `alfars-executor` and `alfars-lab` in the same Stage 2 commit. Execution-settlement fees, slippage, limit-lock fill accounting, post-sell `GreedyTopup` allocation loops, intraday LOB matching, and L3 checkpoint I/O remain strictly outside `alfars-portfolio` (reserved for Depth-3 `alfars-executor` under ADR-015 or L3 `alfars-lab`).
- **Caller-First Public Surface**: Every `pub` struct, enum, field, constant, and function cites concrete live production callers (`crate/file:line`) verified in the codebase. Internal-only helpers (`resolve_mark_price`, `compute_parent_target_deltas`, `build_rebalance_plan`) remain `pub(crate)`.
- **Zero-Allocation Hot Paths**: Both `valuation::mark_to_market_into` and `deadzone::apply_weight_deadzone_into` write directly into caller-owned slices so daily and intraday replay loops (`nav_account.rs`, `pipeline_runner.rs`, `pseudo_prod_intraday.rs`) incur zero per-day heap allocations.

---

## 1. `valuation` — Mark-to-Market Valuation & Drifted Weights

`valuation` (`crates/alfars-portfolio/src/valuation.rs`) depends strictly on `error`. It replaces the four duplicated mark-to-market NAV and drifted-weight loops across `alfars-executor/src/{nav_account.rs, portfolio_t4.rs}` and `alfars-lab/src/{pipeline_runner.rs, pseudo_prod_intraday.rs}`.

### 1.1 Public Types & Functions

```rust
use crate::error::PortfolioError;

/// Position-dust threshold (`1e-12`) below which a share balance is treated as flat during MTM.
pub(crate) const POSITION_EPS: f64 = 1e-12;

/// Scalar summary returned by zero-allocation [`mark_to_market_into`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ValuationSummary {
    /// Net asset value: `cash + holdings_value`.
    pub nav: f64,
    /// Sum of marked position values: `sum_i (shares[i] * effective_price[i] * mult[i])`.
    pub holdings_value: f64,
    /// Count of assets with an active non-dust position and a positive finite mark price.
    pub active_holdings: usize,
    /// Cash share of NAV (`cash / nav` if `nav > 1e-12`, else `0.0`).
    pub cash_ratio: f64,
}

/// Owned mark-to-market valuation output returned by [`mark_to_market`].
#[derive(Debug, Clone, PartialEq)]
pub struct PortfolioValuation {
    /// Net asset value: `cash + holdings_value`.
    pub nav: f64,
    /// Sum of marked position values.
    pub holdings_value: f64,
    /// Per-asset marked position values (length `n`).
    pub position_values: Vec<f64>,
    /// Per-asset drifted weights `position_values[i] / nav` (`0.0` when `nav <= 1e-12`).
    pub drifted_weights: Vec<f64>,
    /// Count of active non-dust held assets with positive finite mark prices.
    pub active_holdings: usize,
    /// Cash share of NAV (`cash / nav` if `nav > 1e-12`, else `0.0`).
    pub cash_ratio: f64,
}

/// Resolve the effective positive finite mark price (`primary`, else `fallback`, else `0.0`).
#[inline]
pub(crate) fn resolve_mark_price(primary: f64, fallback: f64) -> f64;

/// Zero-allocation dense mark-to-market valuation and drifted-weight kernel.
///
/// Writes marked position values into `out_values` and drifted weights into `out_weights`.
/// Serves the hot daily/intraday replay loops in `nav_account.rs`, `pipeline_runner.rs`,
/// and `pseudo_prod_intraday.rs`.
#[allow(clippy::too_many_arguments, reason = "zero-allocation hot-path valuation kernel with explicit caller-owned output buffers")]
pub fn mark_to_market_into(
    cash: f64,
    shares: &[f64],
    prices: &[f64],
    fallback_prices: Option<&[f64]>,
    contract_multipliers: Option<&[f64]>,
    allow_short: bool,
    out_values: &mut [f64],
    out_weights: &mut [f64],
) -> Result<ValuationSummary, PortfolioError>;

/// Allocating convenience wrapper around [`mark_to_market_into`] returning an owned
/// [`PortfolioValuation`].
///
/// Consumed by `planning::plan_portfolio_rebalance` and Stage 3 Python
/// `alfars.plan_portfolio_rebalance`.
pub fn mark_to_market(
    cash: f64,
    shares: &[f64],
    prices: &[f64],
    fallback_prices: Option<&[f64]>,
    contract_multipliers: Option<&[f64]>,
    allow_short: bool,
) -> Result<PortfolioValuation, PortfolioError>;

/// Strict fail-closed scalar mark-to-market NAV over explicit `(quantity, unit_price)` slices.
///
/// Replaces `alfars-executor/src/portfolio_t4.rs::{marked_nav, activate_target NAV sum}`.
/// Rejects any non-finite cash, non-finite quantity, non-finite/non-positive unit price,
/// or non-finite / non-positive final NAV.
pub fn strict_marked_nav(
    cash: f64,
    quantities: &[f64],
    unit_prices: &[f64],
) -> Result<f64, PortfolioError>;
```

### 1.2 Preconditions, Edge Cases & Truth Table

| Condition | `mark_to_market_into` / `mark_to_market` | `strict_marked_nav` |
|---|---|---|
| `!cash.is_finite()` | `Err(PortfolioError::InvalidInput)` | `Err(PortfolioError::InvalidInput)` |
| Length mismatch (`shares`, `prices`, `fallback_prices`, `contract_multipliers`, `out_values`, `out_weights`) | `Err(PortfolioError::InvalidInput)` | `Err(PortfolioError::InvalidInput)` (`quantities.len() != unit_prices.len()`) |
| `contract_multipliers` contains `!m.is_finite() \|\| m <= 0.0` | `Err(PortfolioError::InvalidInput)` | N/A (`unit_prices` already carry unit notional per share/contract) |
| Any `shares[i]` is non-finite | `Err(PortfolioError::InvalidInput)` | `Err(PortfolioError::InvalidInput)` |
| Active position check | `allow_short == true`: `shares[i].abs() > 1e-12`; `allow_short == false`: `shares[i] > 1e-12` | Every element in `quantities` is valued strictly |
| Primary price non-finite or `<= 0.0` | Falls back to `fallback_prices[i]` if `Some` and finite `> 0.0`; otherwise `out_values[i] = 0.0`, `out_weights[i] = 0.0`, not counted in `active_holdings` | `Err(PortfolioError::PriceUnavailable)` (fail-closed) |
| `nav <= 1e-12` (including signed bankruptcy `nav <= 0.0`) | Returns raw `nav = cash + holdings_value` (so callers detect bankruptcy via `nav <= 0.0`); sets all `out_weights[i] = 0.0` and `cash_ratio = 0.0` (never divides by zero or negative equity) | `Err(PortfolioError::InvalidInput)` if `!nav.is_finite() \|\| nav <= 0.0` |
| `nav > 1e-12` | `out_weights[i] = out_values[i] / nav`, `cash_ratio = cash / nav` | `Ok(nav)` |

### 1.3 Concrete Production Callers (`valuation`)

| Symbol | Replaced Live Sites (`crate/file:line`) |
|---|---|
| `ValuationSummary`, `mark_to_market_into` | `crates/alfars-executor/src/nav_account.rs:1271-1306` (pre-trade valuation & drifted weights), `crates/alfars-executor/src/nav_account.rs:1437-1487` (EOD valuation, active count, cash ratio, realized weights), `crates/alfars-lab/src/pipeline_runner.rs:4910-4938,4969-4978,5250-5287` (pre-decision, pre-execution & EOD MTM), `crates/alfars-lab/src/pseudo_prod_intraday.rs:4140-4189,4253-4298` (pre-rebalance & EOD intraday MTM) |
| `PortfolioValuation`, `mark_to_market` | `planning::plan_portfolio_rebalance`, Stage 3 `crates/alfars-py/src/portfolio.rs::plan_portfolio_rebalance` |
| `strict_marked_nav` | `crates/alfars-executor/src/portfolio_t4.rs:1891-1906` (`activate_target` target-time NAV) and `crates/alfars-executor/src/portfolio_t4.rs:2657-2684` (`marked_nav`) |

---

## 2. `deadzone` — Weight-Level Rebalance Deadzone & Mandatory Full-Exit Bypass

`deadzone` (`crates/alfars-portfolio/src/deadzone.rs`) depends strictly on `error`. In Stage 1, the broken zero-caller legacy shell (`DeadZoneRule`, `UnadjustedDecl`, `filter_deadzone` coupled to `PriceView`) is deleted; in Stage 2, `deadzone` replaces all three scattered weight-deadzone filters across `alfars-executor/src/nav_account.rs:1317-1348`, `alfars-lab/src/pipeline_runner.rs:5274-5301`, and `alfars-lab/src/pseudo_prod_intraday.rs:4169-4206`, unifying their drifted full-exit threshold (`1e-9` vs. `1e-12`).

### 2.1 Unified Full-Exit Threshold (`1e-12`) & Compatibility Proof

Prior to ADR-014, the three live call sites diverged on the mandatory full-exit weight threshold:
- `alfars-lab/src/pipeline_runner.rs:5294` checked `tgt_w.abs() > 1e-12`.
- `alfars-lab/src/pseudo_prod_intraday.rs:4197` checked `tgt_w.abs() <= 1e-12 && cur_w.abs() > 1e-12` (`EPS = 1e-12`).
- `alfars-executor/src/nav_account.rs:1333,1335` checked `w_t.abs() <= 1e-9 && hp_i.abs() > 1e-9` (while `nav_account.rs:1340` already checked `dw > 1e-12` and `nav_account.rs:609` already checked `tgt_val.abs() <= 1e-12`).

`deadzone` unifies all three sites onto **`pub const FULL_EXIT_WEIGHT_EPS: f64 = 1e-12;`**, matching:
1. `blend::LONG_ONLY_ZERO_TOL` (`1e-12`), ensuring every weight zeroed by KKT/QP dust cleanup or `project_long_only_weights` triggers deterministic full liquidation;
2. `pipeline_runner.rs` and `pseudo_prod_intraday.rs` bit-for-bit;
3. `nav_account.rs`'s existing `dw > 1e-12` no-deadzone branch and all existing `nav_account` regression suites (where active targets are $\gg 10^{-9}$ and full-exit targets are exact `0.0`).

### 2.2 Public Constant, Struct & Functions

```rust
use crate::error::PortfolioError;

/// Unified weight-zero threshold (`1e-12`) governing mandatory full-exit liquidation bypass
/// and zero-deadzone dust suppression across daily and intraday runners.
pub const FULL_EXIT_WEIGHT_EPS: f64 = 1e-12;

/// Summary counts returned by [`apply_weight_deadzone_into`] and [`apply_weight_deadzone`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeadzoneSummary {
    /// `true` if at least one asset passed the deadzone or triggered mandatory full exit.
    pub any_trade: bool,
    /// Number of assets held at `current_values[i]` due to deadzone suppression.
    pub suppressed_count: usize,
    /// Number of assets bypassing `min_trade_delta` via mandatory full liquidation.
    pub full_exit_count: usize,
}

/// Apply the weight-level rebalance deadzone with mandatory full-exit bypass, writing
/// per-asset target notionals into `out_target_values` (zero inner-loop allocation).
///
/// Replaces `nav_account.rs:1317-1348`, `pipeline_runner.rs:5274-5301`, and
/// `pseudo_prod_intraday.rs:4169-4206`.
#[allow(clippy::too_many_arguments, reason = "zero-allocation hot-path deadzone kernel writing directly into caller buffer")]
pub fn apply_weight_deadzone_into(
    nav: f64,
    current_values: &[f64],
    current_weights: &[f64],
    target_weights: &[f64],
    min_trade_delta: f64,
    allow_short: bool,
    exec_prices: Option<&[f64]>,
    out_target_values: &mut [f64],
) -> Result<DeadzoneSummary, PortfolioError>;

/// Allocating convenience wrapper around [`apply_weight_deadzone_into`].
///
/// Consumed by `planning::plan_portfolio_rebalance` and Stage 3 Python
/// `alfars.plan_portfolio_rebalance`.
pub fn apply_weight_deadzone(
    nav: f64,
    current_values: &[f64],
    current_weights: &[f64],
    target_weights: &[f64],
    min_trade_delta: f64,
    allow_short: bool,
    exec_prices: Option<&[f64]>,
) -> Result<(Vec<f64>, DeadzoneSummary), PortfolioError>;
```

### 2.3 Per-Asset Decision Truth Table

Preconditions validated before iterating:
- `!nav.is_finite() || nav < 0.0` → `Err(PortfolioError::InvalidInput)`.
- `!min_trade_delta.is_finite() || min_trade_delta < 0.0` → `Err(PortfolioError::InvalidInput)`.
- Any slice length mismatch (`current_values`, `current_weights`, `target_weights`, `out_target_values`, or `exec_prices` when `Some`) → `Err(PortfolioError::InvalidInput)`.

For each asset `i`:
1. Sanitize `target_weights[i]` into `w_t`:
   - If `!target_weights[i].is_finite()` → `0.0`.
   - Else if `allow_short` → `target_weights[i]`.
   - Else → `target_weights[i].max(0.0)`.
2. Check optional execution price: `has_exec = exec_prices.is_none_or(|px| px[i].is_finite() && px[i] > 0.0)`.
3. Compute `cur_w = current_weights[i]` (treated as `0.0` if non-finite) and `dw = (w_t - cur_w).abs()`.
4. Compute `must_exit = w_t.abs() <= FULL_EXIT_WEIGHT_EPS && cur_w.abs() > FULL_EXIT_WEIGHT_EPS`.
5. Evaluate trade decision:

| `has_exec` | `min_trade_delta` | Condition | `out_target_values[i]` | Summary Counters |
|---|---|---|---|---|
| `false` | any | Unpriced / non-tradable | `current_values[i]` (hold) | `suppressed_count += 0` (no price, not deadzone-suppressed) |
| `true` | `> 0.0` | `must_exit == true` | `w_t * nav` (trade; mandatory full-exit bypass) | `any_trade = true`, `full_exit_count += 1` |
| `true` | `> 0.0` | `!must_exit && dw >= min_trade_delta` | `w_t * nav` (trade) | `any_trade = true` |
| `true` | `> 0.0` | `!must_exit && dw < min_trade_delta` | `current_values[i]` (hold; suppressed) | `suppressed_count += 1` (when `dw > FULL_EXIT_WEIGHT_EPS`) |
| `true` | `== 0.0` | `dw > FULL_EXIT_WEIGHT_EPS \|\| must_exit` | `w_t * nav` (trade) | `any_trade = true`, `full_exit_count += usize::from(must_exit)` |
| `true` | `== 0.0` | `dw <= FULL_EXIT_WEIGHT_EPS && !must_exit` | `current_values[i]` (hold) | no counter increment |

### 2.4 Concrete Production Callers (`deadzone`)

| Symbol | Replaced Live Sites (`crate/file:line`) |
|---|---|
| `FULL_EXIT_WEIGHT_EPS`, `DeadzoneSummary`, `apply_weight_deadzone_into` | `crates/alfars-executor/src/nav_account.rs:1317-1348`, `crates/alfars-lab/src/pipeline_runner.rs:5274-5301`, `crates/alfars-lab/src/pseudo_prod_intraday.rs:4169-4206` |
| `apply_weight_deadzone` | `planning::plan_portfolio_rebalance`, Stage 3 `crates/alfars-py/src/portfolio.rs::plan_portfolio_rebalance` |

---

## 3. `rounding` — Canonical Lot Quantization & Single-Asset Cap Headroom

`rounding` (`crates/alfars-portfolio/src/rounding.rs`) depends strictly on `error`, L0b `alfars_contracts::trading::exec::OrderSide`, and `serde`. It replaces all six scattered rounding and cap-headroom implementations across `alfars-executor/src/{nav_account.rs, account_matrix.rs, portfolio_t4.rs, matching.rs}` and `alfars-lab/src/{pipeline_runner.rs, pseudo_prod_intraday.rs}`.

### 3.1 Public Enum & Functions

```rust
use alfars_contracts::trading::exec::OrderSide;

use crate::error::PortfolioError;

/// Integer-lot rounding policy for order and position lot quantization.
///
/// Preserves the exact `snake_case` serde wire representation (`"floor"`, `"nearest"`,
/// `"greedy_topup"`) previously defined in `alfars-executor/src/nav_account.rs:23-33`.
/// `alfars-executor/src/nav_account.rs` re-exports `pub use alfars_portfolio::LotRoundingPolicy;`
/// for zero-breakage downstream compatibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LotRoundingPolicy {
    /// Floor non-negative order sizes (or truncate signed target positions toward zero)
    /// to integer multiples of `lot_size`.
    #[default]
    Floor,
    /// Round to the nearest integer multiple of `lot_size`.
    Nearest,
    /// Floor initial buy orders and signal downstream execution settlement to allocate
    /// residual cash in 1-lot increments by descending positive weight deficit.
    GreedyTopup,
}

/// Maximum additional buy lots permitted without breaching an optional single-asset notional cap.
///
/// Replaces both `alfars-executor/src/nav_account.rs:663-680` (`max_lots_for_cap`) and
/// its verbatim duplicate `alfars-lab/src/pipeline_runner.rs:3345-3362` (`max_lots_for_cap_pp`).
///
/// - `cap == None` or `cap == Some(+inf)` → `None` (unbounded).
/// - Non-finite `cap` (`NaN`, `-inf`), invalid `cur_shares` / `unit_price <= 0.0` / `lot_size <= 0.0`,
///   or non-positive headroom `cap + 1e-9 - cur_shares * unit_price <= 0.0` → `Some(0.0)`.
/// - Otherwise computes `max_lots = (headroom / (unit_price * lot_size)).floor()`,
///   decrements by `1.0` if `(cur_shares + max_lots * lot_size) * unit_price > cap + 1e-9`,
///   and returns `Some(max_lots.max(0.0))`.
#[must_use]
pub fn max_lots_for_cap(
    cur_shares: f64,
    unit_price: f64,
    lot_size: f64,
    cap: Option<f64>,
) -> Option<f64>;

/// Quantize a non-negative order quantity to an integer multiple of `lot_size`, clamped to
/// `[0.0, max_qty]`, with explicit odd-lot full-exit bypass.
///
/// Replaces `alfars-lab/src/pseudo_prod_intraday.rs:3120-3136` (`round_order_qty`).
///
/// - When `odd_lot_full_exit` is `true`, returns `max_qty.max(0.0)` directly (clearing odd-lot
///   residuals cleanly on full liquidation).
/// - When `lot_size` is `None` or non-finite / `<= 1e-12`, returns `raw_qty.clamp(0.0, max_qty.max(0.0))`.
/// - Otherwise computes `clamped = raw_qty.clamp(0.0, max_qty.max(0.0))`, rounds `clamped / lot`
///   via `policy` (`Floor | GreedyTopup => floor`, `Nearest => round`), clamps to
///   `max_lots = ((max_qty.max(0.0) + 1e-9) / lot).floor()`, and returns `lots.clamp(0.0, max_lots) * lot`.
#[must_use]
pub fn round_order_qty(
    raw_qty: f64,
    lot_size: Option<f64>,
    policy: LotRoundingPolicy,
    max_qty: f64,
    odd_lot_full_exit: bool,
) -> f64;

/// Quantize a signed target notional into a lot-aligned target share balance at `unit_price`.
///
/// Replaces the four duplicated signed target-share lot-rounding blocks across
/// `alfars-executor/src/nav_account.rs:609-620`, `alfars-lab/src/pipeline_runner.rs:3189-3198`,
/// and `alfars-lab/src/pseudo_prod_intraday.rs:3359-3372,3419-3431`.
///
/// - Returns `0.0` when `!target_value.is_finite() || target_value.abs() <= 1e-12` (full exit
///   clears odd-lot residuals for both longs and shorts) or when `!unit_price.is_finite() || unit_price <= 1e-12`.
/// - When `lot_size` is `None` or `<= 1e-12`, returns `target_value / unit_price`.
/// - Otherwise rounds `raw_lots = target_value / (unit_price * lot)` using `trunc`
///   (`Floor | GreedyTopup`, never overshooting gross target) or `round` (`Nearest`),
///   returning `rounded_lots * lot`.
#[must_use]
pub fn round_target_shares(
    target_value: f64,
    unit_price: f64,
    lot_size: Option<f64>,
    policy: LotRoundingPolicy,
) -> f64;

/// Floor a non-negative share quantity to `minimum + k * increment` (`k >= 0`).
///
/// Replaces `alfars-executor/src/account_matrix.rs:1331-1339` (`floor_quantity`, e.g.,
/// China STAR Market `minimum = 200.0`, `increment = 1.0`, or Main Board `100.0` / `100.0`).
///
/// - Returns `0.0` when any input is non-finite, `minimum < 0.0`, `increment <= 0.0`,
///   or `quantity + 1e-12 < minimum`.
/// - Otherwise returns `minimum + ((quantity - minimum) / increment).floor().max(0.0) * increment`.
#[must_use]
pub fn floor_quantity(quantity: f64, minimum: f64, increment: f64) -> f64;

/// Floor an unsigned integer share quantity to an exact multiple of `increment`
/// (`quantity / increment * increment`).
///
/// Replaces `alfars-executor/src/portfolio_t4.rs:1702,1927,2212,2222`.
/// Rejects `increment == 0` with `PortfolioError::InvalidInput`.
pub fn floor_integer_lots(quantity: u64, increment: u64) -> Result<u64, PortfolioError>;

/// Round a non-negative share quantity to `board_lot` with side-aware direction:
/// `OrderSide::Buy` floors (conservative, no over-buy); `OrderSide::Sell` ceils
/// (full target reduction).
///
/// Replaces `alfars-executor/src/matching.rs:810-819` (`round_to_board_lot`, which
/// re-exports this function). Returns `qty` unchanged when `!board_lot.is_finite() || board_lot <= 0.0 || !qty.is_finite()`.
#[must_use]
pub fn round_to_board_lot(qty: f64, board_lot: f64, side: OrderSide) -> f64;
```

### 3.2 Concrete Production Callers (`rounding`)

| Symbol | Replaced Live Sites (`crate/file:line`) |
|---|---|
| `LotRoundingPolicy` | `crates/alfars-executor/src/nav_account.rs:25` (re-exported via `pub use alfars_portfolio::LotRoundingPolicy;` and `crates/alfars-executor/src/lib.rs:60`), `crates/alfars-lab/src/{pipeline_runner.rs:38,543, pseudo_prod_intraday.rs:20,188,274}`, `planning` |
| `max_lots_for_cap` | `crates/alfars-executor/src/nav_account.rs:663-680,860`, `crates/alfars-lab/src/pipeline_runner.rs:3345-3362,3518` (deletes verbatim `max_lots_for_cap_pp`) |
| `round_order_qty` | `crates/alfars-lab/src/pseudo_prod_intraday.rs:3120-3136,3381,3442`, `planning::plan_order_intent` |
| `round_target_shares` | `crates/alfars-executor/src/nav_account.rs:609-620`, `crates/alfars-lab/src/pipeline_runner.rs:3189-3198`, `planning::plan_order_intent` (replacing `pseudo_prod_intraday.rs:3359-3372,3419-3431`) |
| `floor_quantity` | `crates/alfars-executor/src/account_matrix.rs:1331-1339,1626,1706,1710,1713,1764` |
| `floor_integer_lots` | `crates/alfars-executor/src/portfolio_t4.rs:1702,1927,2212,2222`, `planning::plan_integer_parent_intents` |
| `round_to_board_lot` | `crates/alfars-executor/src/matching.rs:193,734,810-819` (re-exported from `alfars-portfolio`) |

---

## 4. `planning` — Target-Notional, Integer-Parent & T+1 Snapshot Rebalance Planning

`planning` (`crates/alfars-portfolio/src/planning.rs`) depends strictly on `{error, target, rounding, valuation, deadzone}` plus L0a `alfars_core` and L0b `alfars_contracts::trading::{account_snapshot::TieredAccountSnapshot, exec::OrderSide}`. It replaces all four scattered parent trade-intent planning sites (`pseudo_prod_intraday.rs::plan_rebalance_order`, `portfolio_t4.rs::activate_target`, `alfars-lab/src/lib.rs::refresh`, `alfars-lab/src/scheduler.rs::run_backtest`) and absorbs `delta.rs` + `plan.rs::plan_rebalance` into one unified Depth-2 planning module.

### 4.1 Single-Asset & Dense Portfolio Rebalance Intent Planning

```rust
use std::collections::BTreeMap;

use alfars_contracts::trading::account_snapshot::TieredAccountSnapshot;
use alfars_contracts::trading::exec::OrderSide;
use alfars_core::ids::InstrumentId;
use alfars_core::time::Timestamp;

use crate::deadzone::DeadzoneSummary;
use crate::error::PortfolioError;
use crate::rounding::LotRoundingPolicy;
use crate::semantics::PositionSemantics;
use crate::target::{RebalancePlan, TargetPosition};
use crate::valuation::PortfolioValuation;

/// Inputs for planning one asset's parent buy/sell order intent from a target notional.
///
/// Replaces the 15-argument free function `alfars-lab/src/pseudo_prod_intraday.rs:3324-3461`
/// (`plan_rebalance_order`) and powers [`plan_portfolio_rebalance`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrderIntentInput {
    /// Reference share/contract price (positive finite; non-positive/non-finite yields `Ok(None)`).
    pub reference_price: f64,
    /// Per-share/contract notional multiplier (`1.0` for cash equities; must be finite `> 0.0`).
    pub contract_multiplier: f64,
    /// Current signed share/contract position.
    pub current_shares: f64,
    /// Target signed position notional (post-deadzone).
    pub target_value: f64,
    /// Optional single-asset maximum long notional cap applied on buys.
    pub cap_value: Option<f64>,
    /// Buy tradability permission (e.g., not suspended / not limit-up).
    pub can_buy: bool,
    /// Sell tradability permission (e.g., not suspended / not limit-down).
    pub can_sell: bool,
    /// Whether negative target/current share positions are permitted.
    pub allow_short: bool,
    /// Optional lot size (`None` = continuous share quantity).
    pub lot_size: Option<f64>,
    /// Lot quantization policy (`Floor`, `Nearest`, `GreedyTopup`).
    pub lot_rounding: LotRoundingPolicy,
    /// Minimum absolute notional delta required to emit an order (floored internally at `1e-9`).
    pub min_trade_notional: f64,
}

/// Planned parent order intent emitted for one asset.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlannedOrderIntent {
    /// Index of the asset in the caller's dense slice (`0` for standalone [`plan_order_intent`]).
    pub asset_index: usize,
    pub side: OrderSide,
    /// Positive order share/contract quantity (`> 1e-12`).
    pub quantity: f64,
    /// Effective target notional after applying any buy-side `cap_value`.
    pub effective_target_value: f64,
    /// Pre-trade marked notional `current_shares * reference_price * contract_multiplier`.
    pub current_value: f64,
    /// `true` when this order liquidates the position to zero (triggering odd-lot full-exit).
    pub is_full_close: bool,
}

/// Plan a single asset's parent buy/sell order intent from target notional, tradability flags,
/// cap ceiling, and lot rounding rules.
///
/// Replaces `alfars-lab/src/pseudo_prod_intraday.rs:3324-3461` (`plan_rebalance_order`).
/// Rejects non-finite `current_shares`, non-finite `target_value`, non-finite/non-positive
/// `contract_multiplier`, or non-finite/negative `min_trade_notional` with `PortfolioError::InvalidInput`.
pub fn plan_order_intent(input: &OrderIntentInput) -> Result<Option<PlannedOrderIntent>, PortfolioError>;

/// End-to-end dense portfolio rebalance planning configuration combining
/// `valuation` → `deadzone` → `rounding` → `planning`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PortfolioRebalanceConfig {
    pub min_trade_delta: f64,
    pub min_trade_notional: f64,
    pub allow_short: bool,
    pub lot_size: Option<f64>,
    pub lot_rounding: LotRoundingPolicy,
}

/// Complete output of [`plan_portfolio_rebalance`], consumed by Stage 3 Python
/// `alfars.plan_portfolio_rebalance` and cross-checked by `portfolio_rebalance_oracle.py`.
#[derive(Debug, Clone, PartialEq)]
pub struct PortfolioRebalanceOutput {
    pub valuation: PortfolioValuation,
    pub target_values: Vec<f64>,
    pub deadzone: DeadzoneSummary,
    /// Planned parent order intents ordered deterministically sells-first, then buys,
    /// ascending `asset_index` within each side.
    pub orders: Vec<PlannedOrderIntent>,
}

/// Run the full stateless Depth-2 rebalance planning pipeline (`mark_to_market` →
/// `apply_weight_deadzone` → per-asset `plan_order_intent`, ordered sells-first then buys).
///
/// Consumed directly by Stage 3 `crates/alfars-py/src/portfolio.rs::plan_portfolio_rebalance`.
#[allow(clippy::too_many_arguments, reason = "stateless portfolio rebalance planner accepting explicit borrowed dense market slices")]
pub fn plan_portfolio_rebalance(
    cash: f64,
    shares: &[f64],
    prices: &[f64],
    target_weights: &[f64],
    fallback_prices: Option<&[f64]>,
    contract_multipliers: Option<&[f64]>,
    can_buy: Option<&[bool]>,
    can_sell: Option<&[bool]>,
    max_values: Option<&[f64]>,
    config: &PortfolioRebalanceConfig,
) -> Result<PortfolioRebalanceOutput, PortfolioError>;
```

#### Behavioral Contract for `plan_order_intent`

- Let `unit_px = input.reference_price * input.contract_multiplier`. If `!unit_px.is_finite() || unit_px <= 1e-12`, returns `Ok(None)`.
- Let `cur_val = input.current_shares * unit_px`, `delta_val = input.target_value - cur_val`, and `notional_eps = input.min_trade_notional.max(1e-9)`.
- If `delta_val.abs() <= notional_eps`, returns `Ok(None)`.
- **Sell path (`delta_val < 0.0`)**:
  - Returns `Ok(None)` if `!input.can_sell` or (`!input.allow_short && input.current_shares <= 1e-12`).
  - When `input.allow_short`:
    - If `input.target_value.abs() <= 1e-9`: `(qty, is_full_close) = (input.current_shares.max(0.0), true)`.
    - Else if `input.lot_size.is_some_and(|l| l.is_finite() && l > 1e-12)`: `tgt_shares = round_target_shares(input.target_value, unit_px, input.lot_size, input.lot_rounding)`, `qty = (input.current_shares - tgt_shares).max(0.0)`, `is_full_close = tgt_shares.abs() <= 1e-12`.
    - Else: `(qty, is_full_close) = (-delta_val / unit_px, false)`.
  - When `!input.allow_short` (long-only):
    - If `input.target_value <= 1e-9`: `(qty, is_full_close) = (round_order_qty(input.current_shares, input.lot_size, input.lot_rounding, input.current_shares, true), true)` (equals `input.current_shares`).
    - Else: `raw_qty = (-delta_val / unit_px).min(input.current_shares)`, `(qty, is_full_close) = (round_order_qty(raw_qty, input.lot_size, input.lot_rounding, input.current_shares, false), false)`.
  - Emits `Ok(Some(PlannedOrderIntent { side: OrderSide::Sell, .. }))` iff `qty > 1e-12`.
- **Buy path (`delta_val > 0.0`)**:
  - Returns `Ok(None)` if `!input.can_buy`.
  - Applies `cap_value`: `eff_tgt_val = match input.cap_value { Some(cap) => if input.allow_short { input.target_value.min(cap) } else { input.target_value.min(cap.max(0.0)) }, None => input.target_value }`.
  - Let `eff_delta_val = eff_tgt_val - cur_val`. If `eff_delta_val <= notional_eps`, returns `Ok(None)`.
  - When `input.allow_short`:
    - If `eff_tgt_val.abs() <= 1e-9 && input.current_shares < -1e-12`: `(qty, is_full_close) = (-input.current_shares, true)`.
    - Else if `input.lot_size.is_some_and(|l| l.is_finite() && l > 1e-12)`: `tgt_shares = round_target_shares(eff_tgt_val, unit_px, input.lot_size, input.lot_rounding)`, `qty = (tgt_shares - input.current_shares).max(0.0)`, `is_full_close = tgt_shares.abs() <= 1e-12`.
    - Else: `(qty, is_full_close) = (eff_delta_val / unit_px, false)`.
  - When `!input.allow_short` (long-only):
    - `max_buy_qty = match input.cap_value { Some(cap) => ((cap.max(0.0) + 1e-9 - cur_val).max(0.0)) / unit_px, None => f64::INFINITY }`.
    - `qty = round_order_qty(eff_delta_val / unit_px, input.lot_size, input.lot_rounding, max_buy_qty, false)`, `is_full_close = false`.
  - Emits `Ok(Some(PlannedOrderIntent { side: OrderSide::Buy, effective_target_value: eff_tgt_val, .. }))` iff `qty > 1e-12`.

---

### 4.2 Integer-Share Target & Parent-Intent Planning (`portfolio_t4.rs::activate_target`)

```rust
/// Integer-share parent trade intent produced by [`plan_integer_parent_intents`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntegerParentIntent {
    /// Asset ordinal matching the caller's sorted `instruments` slice.
    pub instrument_ordinal: usize,
    pub instrument: InstrumentId,
    pub side: OrderSide,
    /// Positive integer share delta (`> 0`).
    pub quantity: u64,
    /// `true` iff `side == OrderSide::Sell && desired_quantity == 0 && odd_lot_sell_only_full_exit[i]`.
    pub odd_lot_full_exit: bool,
}

/// Complete integer-share sizing and parent-intent output for one target activation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntegerTargetPlan {
    /// Lot-floored desired total share count per instrument (aligned 1-to-1 with `instruments`).
    pub desired_quantities: Vec<u64>,
    /// Non-zero parent trade intents sorted sells-first, then buys, ascending `instrument`.
    pub intents: Vec<IntegerParentIntent>,
}

/// Convert positive NAV and long-only target weights into increment-floored integer target
/// share counts and sell-first parent trade intents.
///
/// Replaces the sizing, increment flooring, delta calculation, odd-lot full-exit detection,
/// and sell-first sorting inside `alfars-executor/src/portfolio_t4.rs:1909-1985` (`activate_target`).
///
/// - Rejects `!nav.is_finite() || nav <= 0.0`, mismatched slice lengths, any `!w.is_finite() || w < 0.0`,
///   any `!unit_price.is_finite() || unit_price <= 0.0` (`PriceUnavailable`), any `increment == 0`
///   (`InvalidInput`), or raw quantity `> u64::MAX as f64` (`ResourceLimit`).
/// - Floors each raw share count via `rounding::floor_integer_lots(raw_qty.floor() as u64, increment)?`.
pub fn plan_integer_parent_intents(
    nav: f64,
    instruments: &[InstrumentId],
    target_weights: &[f64],
    held_quantities: &[u64],
    unit_prices: &[f64],
    quantity_increments: &[u64],
    odd_lot_sell_only_full_exit: &[bool],
) -> Result<IntegerTargetPlan, PortfolioError>;
```

---

### 4.3 Target Weights to `TargetPosition` Conversion (`lib.rs::refresh` & `scheduler.rs::run_backtest`)

```rust
/// Convert target weights at a rebalance instant into validated [`TargetPosition`] records
/// using explicit `capital`, positive finite reference `prices`, and [`PositionSemantics`].
///
/// Replaces both `alfars-lab/src/lib.rs:2995-3018` (`AlfarsLab::refresh`) and
/// `alfars-lab/src/scheduler.rs:4712-4738` (`run_backtest`).
///
/// - Rejects empty inputs, mismatched lengths, `!capital.is_finite() || capital <= 0.0`,
///   or non-finite `weights[i]` (`InvalidInput`).
/// - Rejects any `!prices[i].is_finite() || prices[i] <= 0.0` (`PriceUnavailable`).
/// - Sets `quantity = weights[i] * capital / prices[i]`.
/// - Sets `value`:
///   - `SemanticsKind::Weight` → `weights[i]` (preserving `ResearchMode` `MatrixScreen` weight reading at `crates/alfars-executor/src/research.rs:1253`);
///   - `SemanticsKind::Amount | SemanticsKind::Shares` → `weights[i] * capital` (preserving `AlfarsLab::refresh` amount-caliber storage at `crates/alfars-lab/src/lib.rs:3010-3017`).
pub fn weights_to_target_positions(
    instruments: &[InstrumentId],
    weights: &[f64],
    prices: &[f64],
    capital: f64,
    at: Timestamp,
    semantics: PositionSemantics,
) -> Result<Vec<TargetPosition>, PortfolioError>;
```

---

### 4.4 T+1 `TieredAccountSnapshot` Parent Delta & Rebalance Planning (Absorbed from `delta.rs`)

```rust
/// Executable parent-order delta for one instrument computed against an L0
/// `TieredAccountSnapshot`.
#[derive(Debug, Clone, PartialEq)]
pub struct ParentTargetDelta {
    pub instrument: InstrumentId,
    pub target_qty: f64,
    /// `settled_qty + pending_buy_qty - pending_sell_qty` from `snapshot.net_effective_qty`.
    pub effective_qty: f64,
    /// `target_qty - effective_qty`.
    pub raw_delta: f64,
    /// Clamped executable share delta (`0.0` when `|delta| <= 1e-12`).
    pub executable_delta: f64,
    /// `true` iff `enforce_t1_sell_cap` clamped a sell below `-raw_delta`.
    pub sell_capped_by_t1: bool,
    pub reference_price: f64,
    /// Signed notional `executable_delta * reference_price`.
    pub estimated_notional: f64,
}

/// Crate-internal parent delta calculator (0 external callers — demoted from `pub` in Stage 1).
pub(crate) fn compute_parent_target_deltas(
    targets: &[TargetPosition],
    snapshot: &TieredAccountSnapshot,
    prices: Option<&BTreeMap<InstrumentId, f64>>,
    enforce_t1_sell_cap: bool,
) -> Result<Vec<ParentTargetDelta>, PortfolioError>;

/// Crate-internal cash-checked rebalance plan builder (0 external callers — demoted from `pub`).
///
/// Orders `plan.sequence` deterministically **sells-first, then buys**, ascending
/// `InstrumentId` within each side, and checks `buy_total <= current_cash + sell_total + 1e-8`
/// (`BudgetMismatch` if exceeded).
pub(crate) fn build_rebalance_plan(
    targets: &[TargetPosition],
    current_cash: f64,
) -> Result<RebalancePlan, PortfolioError>;

/// Compute T+1-capped parent target deltas against a validated three-tier
/// `TieredAccountSnapshot` and build a cash-checked [`RebalancePlan`] using strictly
/// `snapshot.cash_available` (never `cash_reserved`).
///
/// Preserves exact behavioral compatibility with `crates/alfars-executor/tests/wave5_contracts.rs:275-322`.
pub fn plan_rebalance_from_snapshot(
    targets: &[TargetPosition],
    snapshot: &TieredAccountSnapshot,
    prices: Option<&BTreeMap<InstrumentId, f64>>,
    enforce_t1_sell_cap: bool,
) -> Result<(Vec<ParentTargetDelta>, RebalancePlan), PortfolioError>;
```

#### Behavioral Invariants for `plan_rebalance_from_snapshot`

1. Validates `snapshot.validate()` (`InvalidInput` on failure), rejects duplicate instruments in `targets` (`DuplicateInstrument`), and rejects non-finite `quantity`/`value` (`InvalidInput`).
2. Resolves `reference_price` per instrument in priority order: explicit `prices` map entry (must be finite `> 0.0`, else `PriceUnavailable`), else `target.value / target.quantity()` when `|target.quantity()| > 1e-12` (must be finite `> 0.0`), else `0.0` when `|raw_delta| <= 1e-12`, else `Err(PortfolioError::PriceUnavailable)` (mandatory explicit price map for full liquidation to zero).
3. Computes `effective_qty = snapshot.net_effective_qty(inst)` and `raw_delta = target_qty - effective_qty`. When `enforce_t1_sell_cap && raw_delta < -1e-12`, clamps `-raw_delta` against `snapshot.remaining_sellable_qty(inst)` and sets `sell_capped_by_t1 = true` whenever clamping occurs.
4. Sorts returned `Vec<ParentTargetDelta>` by ascending `instrument.as_u64()` and sorts `RebalancePlan.sequence` **sells-first, then buys**, ascending `instrument.as_u64()` within each side.
5. Records total sell proceeds in `RebalancePlan.cash_chain` (single `SettlementTiming::T0` cash event at the earliest target timestamp) and enforces `buy_total <= snapshot.cash_available + sell_total + 1e-8` (`BudgetMismatch` otherwise, ensuring frozen `cash_reserved` is never spent).

### 4.5 Concrete Production Callers (`planning`)

| Symbol | Concrete Production / Contract Callers |
|---|---|
| `OrderIntentInput`, `PlannedOrderIntent`, `plan_order_intent` | `crates/alfars-lab/src/pseudo_prod_intraday.rs:3324-3461,3757` (replaces `plan_rebalance_order`), `planning::plan_portfolio_rebalance` |
| `PortfolioRebalanceConfig`, `PortfolioRebalanceOutput`, `plan_portfolio_rebalance` | Stage 3 `crates/alfars-py/src/portfolio.rs::plan_portfolio_rebalance` |
| `IntegerParentIntent`, `IntegerTargetPlan`, `plan_integer_parent_intents` | `crates/alfars-executor/src/portfolio_t4.rs:1909-1985` (`activate_target`) |
| `weights_to_target_positions` | `crates/alfars-lab/src/lib.rs:2995-3018` (`refresh`), `crates/alfars-lab/src/scheduler.rs:4712-4738` (`run_backtest`) |
| `ParentTargetDelta`, `plan_rebalance_from_snapshot` | `crates/alfars-executor/tests/wave5_contracts.rs:36,275-322`, `crates/alfars-portfolio/tests/public_api_contract.rs` |

---

## 5. Stage 3 Python Surface, 8 `Portfolio*` Class Repairs & Independent Pure-NumPy Oracle

All Python surface changes MUST stay synchronized across all three locations:
1. `crates/alfars-py/src/{lib.rs, portfolio.rs, conversions.rs}`
2. `py-alfars/alfars/__init__.py` (imports + `__all__`)
3. `py-alfars/alfars/__init__.pyi` (type stubs + `__all__`)

### 5.1 Stateless `alfars.plan_portfolio_rebalance`

```python
def plan_portfolio_rebalance(
    cash: float,
    shares: object,
    prices: object,
    target_weights: object,
    *,
    fallback_prices: object | None = None,
    contract_multipliers: object | None = None,
    can_buy: object | None = None,
    can_sell: object | None = None,
    max_values: object | None = None,
    min_trade_delta: float = 0.0,
    min_trade_notional: float = 1e-9,
    allow_short: bool = False,
    lot_size: float | None = None,
    lot_rounding: Literal["floor", "nearest", "greedy_topup"] = "floor",
) -> dict[str, object]: ...
```

- **Input Extraction**: Accepts 1D Python sequences or NumPy arrays for `shares`, `prices`, `target_weights`, and optional `fallback_prices`, `contract_multipliers`, `can_buy`, `can_sell`, `max_values`; parses `lot_rounding` (`"floor"` / `"nearest"` / `"greedy_topup"`, `ValueError` otherwise).
- **Direct Delegation**: Calls `alfars_portfolio::plan_portfolio_rebalance` without requiring an `AlfarsLab` instance, mapping core `PortfolioError` deterministically (`ValueError` / `MemoryError` / `RuntimeError`).
- **Return Dictionary**:
  - `"nav"`: `float`
  - `"holdings_value"`: `float`
  - `"cash_ratio"`: `float`
  - `"active_holdings"`: `int`
  - `"position_values"`: `NDArray[np.float64]` (shape `(N,)`)
  - `"drifted_weights"`: `NDArray[np.float64]` (shape `(N,)`)
  - `"target_values"`: `NDArray[np.float64]` (shape `(N,)`)
  - `"any_trade"`: `bool`
  - `"suppressed_count"`: `int`
  - `"full_exit_count"`: `int`
  - `"orders"`: `list[dict[str, object]]` (sells-first, then buys, ascending `asset_index`), each entry containing `{"asset_index": int, "side": "buy" | "sell", "quantity": float, "effective_target_value": float, "current_value": float, "is_full_close": bool}`.

### 5.2 Repair Contract for All 8 Existing `Portfolio*` Python Classes

Baseline `crates/alfars-py/src/portfolio.rs` and `py-alfars/alfars/__init__.pyi:2789-2947` contain zero docstrings, zero `__repr__` implementations, incomplete `.pyi` unions/literals, and a `YYYYMMDD` `int` vs. `str`/`date` cutoff validation asymmetry on `PortfolioConfig`. Stage 3 repairs all 8 classes while preserving the exact public property roster checked by `py-alfars/tests/test_portfolio_t4.py:277-334` and `py-alfars/tests/test_lib_surface.py:901-915`:

| # | Python Class (`crates/alfars-py/src/portfolio.rs`) | Required Docstring & `__repr__` Format | Required `.pyi` & Validation Repairs |
|---|---|---|---|
| **1** | `PortfolioSleeve` (`L82`) | Class docstring + `PortfolioSleeve(name='...', n_books=...)` | Docstring parity; constructor rejects non-owner `Book` and invalid sleeve inputs |
| **2** | `PortfolioReconstructionSegment` (`L110`) | Class docstring + `PortfolioReconstructionSegment(window=('YYYY-MM-DD', 'YYYY-MM-DD'), mode='...')` | `.pyi:2795`: `window: tuple[date \| datetime \| int \| str, date \| datetime \| int \| str]` (adds missing `str`) |
| **3** | `PortfolioMatchingConfig` (`L151`) | Class docstring + `PortfolioMatchingConfig(participation_ratio=..., deadline_policy='...', n_sessions=...)` | Existing `Literal` enums retained |
| **4** | `PortfolioConfig` (`L355`) | Class docstring + `PortfolioConfig(n_sleeves=..., window=('YYYY-MM-DD', 'YYYY-MM-DD'), initial_cash=...)` | `.pyi:2815`: `window` adds `str`; `.pyi:2816`: `research_cutoff: date \| datetime \| int \| str` (adds `str`); **eliminates `YYYYMMDD` `int` asymmetry (`portfolio.rs:415-426`)** (see §5.2.1); adds `reason = "..."` to `#[allow(clippy::too_many_arguments)]` at `portfolio.rs:365` |
| **5** | `PortfolioOrder` (`L558`) | Class docstring + `PortfolioOrder(id='...', instrument=..., side='...', qty=..., filled=..., disposition='...')` | `.pyi:2867`: `side -> Literal["buy", "sell"]`; `.pyi:2869`: `disposition -> Literal["pending", "filled", "partially_filled", "canceled", "expired", "replaced", "rejected"]` |
| **6** | `PortfolioFill` (`L645`) | Class docstring + `PortfolioFill(id='...', order_id='...', instrument=..., side='...', qty=..., price_ticks=...)` | `.pyi:2895`: `side -> Literal["buy", "sell"]` |
| **7** | `PortfolioDailySnapshot` (`L704`) | Class docstring + `PortfolioDailySnapshot(date='YYYY-MM-DD', cash_cny=..., nav_cny=..., n_positions=...)` | Docstring + `__repr__` only (preserves exact property set) |
| **8** | `Portfolio` (`L760`) | Class docstring + `Portfolio(id='...', target_id='...', execution_id='...')` | Docstring + `__repr__` only (preserves exact property set) |

#### 5.2.1 Exact Fix for `PortfolioConfig` `YYYYMMDD` `int` vs. `str`/`date` Cutoff Asymmetry (`portfolio.rs:415-426`)

In baseline `crates/alfars-py/src/portfolio.rs:415-426`, `research_cutoff.extract::<u64>().is_ok()` routed `YYYYMMDD` integers (e.g., `20240520`) into `ts_from_py`, which converted them to `00:00:00.000000 UTC` (midnight), whereas `date(2024, 5, 20)` and `"2024-05-20"` entered the `else` branch and converted to `23:59:59.999999 UTC` (inclusive end-of-day). Consequently, passing `window=(20240520, 20240520)` with `research_cutoff=20240520` failed with `"research cutoff precedes the request window end"` while `research_cutoff="2024-05-20"` and `research_cutoff=date(2024, 5, 20)` succeeded.

Stage 3 unifies civil-date cutoff handling as follows:
1. Reject `PyBool` immediately with `PyTypeError` (`bool` is never a valid date or timestamp).
2. If `research_cutoff.hasattr("timestamp")?` (i.e., `datetime.datetime`): parse exact instant via `ts_from_py`.
3. Else if `research_cutoff` extracts as `u64` AND is **outside** the `YYYYMMDD` range `(10_000_000..=99_999_999)`: treat as raw epoch microseconds via `Timestamp::from_micros(val)`.
4. Otherwise (`datetime.date`, `"YYYY-MM-DD"` / `"YYYYMMDD"` `str`, OR `YYYYMMDD` `int` in `10_000_000..=99_999_999`): parse civil `Date` via `date_from_py` and map to inclusive UTC end-of-day `(date.days() + 1) * 86_400_000_000 - 1` microseconds.

### 5.3 Offline Python Portfolio Suite & Independent Pure-NumPy Oracle (`portfolio_rebalance_oracle.py`)

- **Offline Python Portfolio Unit Tests (`py-alfars/tests/test_portfolio_core.py`)**: Wired into `Makefile` (`test-py`) and `.github/workflows/ci.yml` with zero private-lake or network requirements. Covers `alfars.blend_sleeves` (multiple `MarketTz` offsets, window filtering, carry-forward schedules, numerical-zero dust projection, invalid/misaligned sleeve errors), `alfars.plan_portfolio_rebalance` (MTM + multipliers, deadzone + mandatory full-exit bypass at `1e-12`, `Floor`/`Nearest`/`GreedyTopup`, single-asset caps, shorting, tradability masks), and offline validation/docstrings/`__repr__`/`YYYYMMDD` parity for the constructible `Portfolio*` classes (`PortfolioReconstructionSegment`, `PortfolioMatchingConfig`, and error paths).
- **Independent Pure-NumPy/Stdlib Reference Oracle (`py-alfars/tests/oracles/portfolio_rebalance_oracle.py`)**:
  - **Strict Dependency Isolation**: Pure `numpy` + Python standard library **only** — **zero** `scipy`, **zero** `pandas`, **zero** `vectorbt`, **zero** `alfars` runtime imports.
  - **Required Reference Families & Alignment Tolerances (Gated in `py-alfars/tests/test_human_oracles.py` & CI)**:

| # | Independent Pure-NumPy Oracle Family | Target Under Test | Required Tolerance |
|---|---|---|---|
| **1** | **Multi-Sleeve Temporal Carry-Forward Blending & Long-Only Projection Oracle**: independent union-axis assembly, `MarketTz` offset window filtering, step-hold cursor indexing, fixed-order weighted accumulation, and `1e-12` negative-dust bridge | `alfars.blend_sleeves(...)` | `atol = 1e-14` weights & allocations; exact integer match on `instruments`, `dates`, `active_book_indices` |
| **2** | **Mark-to-Market Valuation & Drifted Weights Oracle**: independent `cash + sum(shares * eff_px * mult)` with fallback price resolution, position-dust gating, and zero/bankrupt NAV guards | `alfars.plan_portfolio_rebalance(...)` (`nav`, `holdings_value`, `cash_ratio`, `active_holdings`, `position_values`, `drifted_weights`) | `atol = 1e-12` (relative `rtol = 1e-12`) |
| **3** | **Weight-Level Deadzone & Unified `1e-12` Mandatory Full-Exit Oracle**: verifies dust suppression for `|w_t - cur_w| < min_trade_delta`, mandatory full-exit bypass when `|w_t| <= 1e-12` & `|cur_w| > 1e-12` (both long-only and signed short), and non-finite target sanitization | `alfars.plan_portfolio_rebalance(...)` (`target_values`, `any_trade`, `suppressed_count`, `full_exit_count`) | `atol = 1e-12` notionals; exact match on counts & `any_trade` |
| **4** | **Integer-Lot Quantization, Cap Headroom & Parent Trade-Intent Oracle**: verifies `Floor` / `Nearest` / `GreedyTopup` rounding, odd-lot full-exit liquidation, single-asset cap clamping (`cap + 1e-9`), buy/sell tradability masks, and deterministic sell-first ascending-index ordering | `alfars.plan_portfolio_rebalance(...)` (`orders`) | `atol = 1e-12` quantities & target notionals; exact match on `asset_index`, `side`, `is_full_close`, and order sequence |
| **5** | **T+1 `TieredAccountSnapshot` Netting & Cash-Budget Invariant Oracle**: independent reference checking `net_effective_qty`, `remaining_sellable_qty` clamping, explicit liquidation price requirement, and spendable `cash_available` conservation (ignoring `cash_reserved`) | Golden contract fixtures mirroring `crates/alfars-portfolio/tests/public_api_contract.rs` & `wave5_contracts.rs` | `atol = 1e-12` deltas & cash-chain proceeds |

---

## 6. Future Extensions (Do Not Implement Yet)

- **Multi-Currency FX Translation in `valuation`**: Converting foreign-denominated position legs through explicit FX rate tables (`fx_rates: &[f64]`) is deferred until multi-currency portfolio accounts exist in L2/L3; callers currently model single-currency unit multipliers via `contract_multipliers`.
- **Direct Python `alfars.plan_rebalance_from_snapshot` Wrapper**: Exposing the three-tier T+1 `TieredAccountSnapshot` planner directly to Python is deferred until `TieredAccountSnapshot` has a Python PyO3 binding; until then, T+1 snapshot planning is exercised in Rust (`wave5_contracts.rs`, `public_api_contract.rs`) and cross-checked mathematically in `portfolio_rebalance_oracle.py`.
- **Execution-Coupled Fee/Slippage & Post-Sell `GreedyTopup` Loops**: Fee-aware buy scaling, brokerage minimum commission floors, and post-sell greedy 1-lot residual cash top-up loops belong strictly to Depth-3 `alfars-executor` (ADR-015) and MUST NOT be added to `alfars-portfolio`.
