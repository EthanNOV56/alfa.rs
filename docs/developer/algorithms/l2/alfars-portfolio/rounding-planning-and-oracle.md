# `alfars-portfolio` Canonical Lot Rounding, Parent Rebalance Planning & Pure-NumPy Oracle Contract

> Layer: **L2 Pure-Compute Multi-Book Portfolio Construction & Rebalance Planning Plane (`alfars-portfolio`, Depth 2 Allocation Pipeline)** · Governing ADR: [ADR-014](../../../decisions/ADR-014-l2-pure-compute-portfolio-construction-plane-decomposition.md) · Architecture: [alfars-portfolio.md](../../../architecture/modules/l2/alfars-portfolio.md)

This document specifies (1) canonical integer-lot, board-lot, minimum-order + increment quantization, odd-lot full-exit bypass, and guarded single-asset position-cap headroom (`rounding`: `LotRoundingPolicy`, `max_lots_for_cap`, `round_order_qty`, `round_target_shares`, `floor_quantity`, `floor_integer_lots`, `round_to_board_lot`, absorbed vertically from 6 scattered sites across `alfars-executor` and `alfars-lab`); (2) unified target-notional, integer-parent, weight-to-target, and T+1 `TieredAccountSnapshot` parent rebalance planning (`planning`: `plan_order_intent`, `plan_portfolio_rebalance`, `plan_integer_parent_intents`, `weights_to_target_positions`, `plan_rebalance_from_snapshot`); and (3) the independent offline pure-NumPy/stdlib reference oracle contract (`py-alfars/tests/oracles/portfolio_rebalance_oracle.py`). Companion blending, valuation, and deadzone algorithms live in [blending-valuation-and-deadzone.md](blending-valuation-and-deadzone.md).

---

## 1. Canonical Lot Quantization & Single-Asset Cap Headroom (`rounding`)

Under ADR-014 Stage 2, six ad-hoc rounding and position-cap helpers (~120 LOC across `alfars-executor/src/{nav_account.rs, account_matrix.rs, portfolio_t4.rs, matching.rs}` and `alfars-lab/src/{pipeline_runner.rs, pseudo_prod_intraday.rs}`, including the character-for-character duplicate `max_lots_for_cap_pp`) converge into a single audited quantization module `alfars-portfolio::rounding`.

### 1.1 Wire-Compatible `LotRoundingPolicy` & Quantization Semantics

`alfars-portfolio::rounding::LotRoundingPolicy` preserves the exact 3-variant `snake_case` serde wire representation (`"floor"`, `"nearest"`, `"greedy_topup"`, `#[default] Floor`) previously defined in `alfars-executor/src/nav_account.rs:23-33` (which re-exports `pub use alfars_portfolio::LotRoundingPolicy;` for zero-breakage compatibility):

| `LotRoundingPolicy` Variant | Non-Negative Order Qty (`round_order_qty`) | Signed Target Shares (`round_target_shares`) | Live Call Sites Absorbed |
|---|---|---|---|
| `Floor` (`#[default]`) | $\lfloor \text{clamped} / L \rfloor \cdot L$ | $\operatorname{trunc}(V_{\text{target}} / (p_{\text{unit}} L)) \cdot L$ (rounds **toward zero** so neither longs nor shorts overshoot target gross exposure) | `nav_account.rs:616,855`, `pipeline_runner.rs:3192,3513`, `pseudo_prod_intraday.rs:3131,3365,3425` |
| `Nearest` | $\operatorname{round}_{\text{half-away}}(\text{clamped} / L) \cdot L$ | $\operatorname{round}_{\text{half-away}}(V_{\text{target}} / (p_{\text{unit}} L)) \cdot L$ (minimizes lot-rounding tracking error) | `nav_account.rs:617,783,857`, `pipeline_runner.rs:3194,3441,3515`, `pseudo_prod_intraday.rs:3132,3367,3427` |
| `GreedyTopup` | Same Phase 2 floor quantization as `Floor` | Same toward-zero truncation as `Floor` | Signals Depth-3 `alfars-executor` (ADR-015) to run its fee-coupled Phase 3 iterative 1-lot cash-allocation loop |

> **IEEE-754 half-tie note**: Rust `f64::round()` implements **round-half-away-from-zero** (`+2.5 -> +3.0`, `-2.5 -> -3.0`), whereas Python `round()` and NumPy `np.round()` / `np.rint()` implement **round-half-to-even** (banker's rounding, `2.5 -> 2.0`). The reference oracle (§3) explicitly implements half-away-from-zero (`np.sign(r) * np.floor(np.abs(r) + 0.5)`) so half-lot boundaries agree with zero off-by-1 discrepancy.

### 1.2 Odd-Lot Full-Exit Bypass & Signed Target Rounding (`round_order_qty`, `round_target_shares`)

Corporate actions (bonus shares, rights issues), partial fills, or transitions from continuous weights can leave odd-lot positions that are not multiples of `lot_size` or fall below `minimum_order_quantity` (e.g., `137` CN Main Board shares with $L = 100$, or `150` Shanghai STAR shares with $M = 200, I = 1$). Rounding a full-liquidation sell to multiples of $L$ (or rejecting $< M$) would permanently strand unsellable dust.

1. **Bounded non-negative order quantization (`round_order_qty`)** — replaces `pseudo_prod_intraday.rs:3120-3136`:
   Signature: `round_order_qty(raw_qty: f64, lot_size: Option<f64>, policy: LotRoundingPolicy, max_qty: f64, odd_lot_full_exit: bool) -> f64`.
   - **Odd-lot full-exit bypass**: When `odd_lot_full_exit == true`, return `max_qty.max(0.0)` directly, clearing any odd-lot residual cleanly to `0.0`.
   - **Continuous fallback**: When `lot_size` is `None` or non-finite / `<= 1e-12`, return `raw_qty.clamp(0.0, max_qty.max(0.0))`.
   - **Lot-aligned bounded rounding**: Let `clamped = raw_qty.clamp(0.0, max_qty.max(0.0))`:
     $$k_{\text{raw}} = \begin{cases} \lfloor \text{clamped} / L \rfloor & \text{if } \texttt{Floor} \mid \texttt{GreedyTopup} \\ \operatorname{round}_{\text{half-away}}(\text{clamped} / L) & \text{if } \texttt{Nearest} \end{cases}, \qquad k_{\max} = \left\lfloor \frac{\max(\text{max\_qty}, 0.0) + 10^{-9}}{L} \right\rfloor$$
     $$\text{qty} = \operatorname{clamp}(k_{\text{raw}}, 0.0, k_{\max}) \cdot L$$
     The `+ 1e-9` guard inside $k_{\max}$ prevents an exact cap `max_qty = k * L` (such as `cur_shares = 300.0` or `headroom / unit_price`) from dropping a lot under division roundoff.

2. **Signed target-share lot quantization (`round_target_shares`)** — replaces `nav_account.rs:609-620`, `pipeline_runner.rs:3189-3198`, and `pseudo_prod_intraday.rs:3359-3372,3419-3431`:
   Signature: `round_target_shares(target_value: f64, unit_price: f64, lot_size: Option<f64>, policy: LotRoundingPolicy) -> f64`.
   - If `!target_value.is_finite() || target_value.abs() <= 1e-12` (full exit clearing odd-lot residuals cleanly for both longs and shorts) or `!unit_price.is_finite() || unit_price <= 1e-12`: return `0.0`.
   - If `lot_size` is `None` or non-finite / `<= 1e-12`: return `target_value / unit_price`.
   - Otherwise let $r = \text{target\_value} / (\text{unit\_price} \cdot L)$ and return `r.trunc() * L` (`Floor | GreedyTopup`) or `r.round() * L` (`Nearest`).

### 1.3 Side-Aware Board-Lot Rounding (`round_to_board_lot`)

Replaces `alfars-executor/src/matching.rs:810-819` (re-exported by `matching.rs`). This is the **sole** rounding routine that applies ceiling rounding (strictly on `OrderSide::Sell`):

$$\operatorname{round\_to\_board\_lot}(q, L, \text{side}) = \begin{cases} q & \text{if } \neg L.\text{is\_finite}() \vee L \le 0 \vee \neg q.\text{is\_finite}() \\ \lfloor q / L \rfloor \cdot L & \text{if } \text{side} = \texttt{OrderSide::Buy} \quad (\text{conservative: no over-buy}) \\ \lceil q / L \rceil \cdot L & \text{if } \text{side} = \texttt{OrderSide::Sell} \quad (\text{full target reduction}) \end{cases}$$

### 1.4 Minimum-Order + Increment Flooring (`floor_quantity` & `floor_integer_lots`)

1. **Floating-point min+increment floor (`floor_quantity`)** — replaces `alfars-executor/src/account_matrix.rs:1331-1339`:
   Covers venues whose minimum initial order size $M \ge 0$ differs from their step increment $I > 0$ (e.g., CN Main Board $M = 100, I = 100$; Shanghai STAR Market $M = 200, I = 1$). For inputs `(quantity, minimum, increment)`:
   $$\operatorname{floor\_quantity}(q, M, I) = \begin{cases} 0.0 & \text{if any input non-finite} \vee M < 0 \vee I \le 0 \vee (q + 10^{-12} < M) \\ M + \max\!\left(\left\lfloor \dfrac{q - M}{I} \right\rfloor,\; 0.0\right) \cdot I & \text{otherwise} \end{cases}$$
   When $q$ lands within $10^{-12}$ below $M$ (e.g., `199.99999999999997` for $M = 200$), `q + 1e-12 >= M` admits the order and `.max(0.0)` clamps the negative fractional floor `-1.0` cleanly to `0.0`, returning exact `M` while still mapping `199.0` to `0.0` (preserving bit-exact parity with `account_matrix.rs`).

2. **Exact integer increment floor (`floor_integer_lots`)** — replaces `alfars-executor/src/portfolio_t4.rs:1702,1927,2212,2222`:
   Signature: `floor_integer_lots(quantity: u64, increment: u64) -> Result<u64, PortfolioError>`.
   Rejects `increment == 0` with `Err(PortfolioError::InvalidInput)` and computes exact integer division `(quantity / increment) * increment` with zero floating-point rounding drift.

### 1.5 Guarded Single-Asset Position-Cap Headroom (`max_lots_for_cap`)

Replaces both `alfars-executor/src/nav_account.rs:663-680` and its character-for-character duplicate `alfars-lab/src/pipeline_runner.rs:3345-3362` (`max_lots_for_cap_pp`) with `CAP_EPS = 1e-9`.

Given `(cur_shares, unit_price, lot_size, cap: Option<f64>) -> Option<f64>` (where `unit_price = price * contract_multiplier`):

1. **Unbounded & fail-closed checks**:
   - `cap = None` or `cap = Some(+∞)` $\implies$ `None` (unbounded buy headroom).
   - `cap = Some(v)` with `!v.is_finite()` (`NaN` or `-∞`), or `!cur_shares.is_finite()`, or `!unit_price.is_finite() || unit_price <= 0.0`, or `!lot_size.is_finite() || lot_size <= 0.0` $\implies$ `Some(0.0)` (fail-closed zero buy headroom).
2. **Guarded headroom calculation (`CAP_EPS = 1e-9`)**:
   $$H = \text{cap\_val} + 10^{-9} - q_{\text{cur}} \cdot p_{\text{unit}}$$
   If $H \le 0.0$, return `Some(0.0)`.
3. **Floor + two-step overshoot verification**:
   $$k_0 = \left\lfloor \frac{H}{p_{\text{unit}} \cdot L} \right\rfloor$$
   $$k = \begin{cases} k_0 - 1 & \text{if } k_0 \ge 1 \;\wedge\; (q_{\text{cur}} + k_0 \cdot L) \cdot p_{\text{unit}} > \text{cap\_val} + 10^{-9} \\ k_0 & \text{otherwise} \end{cases}$$
   Return `Some(k.max(0.0))`.

**Why both the `+ 1e-9` additive guard and the post-floor check are mathematically necessary**:
- *Preventing false off-by-1 underflow*: On exact multiples such as `cap_val = 100.0 * 10.0 = 1000.0` or `cap_val = 0.03 * 100_000.0 = 3000.0` with `p = 0.3, L = 100` (where binary representation of `cur_shares * unit_price` or `unit_price * lot_size` drifts by 1–2 ULP), unguarded `(cap_val - cur_shares * unit_price) / (unit_price * lot_size)` evaluates to `9.999999999999998`, causing raw `.floor()` to drop from `10` lots to `9`. Adding `CAP_EPS = 1e-9` recovers the exact multiple cleanly.
- *Preventing cap overshoot*: Conversely, adding `+ 1e-9` before dividing by $p_{\text{unit}} \cdot L$ can push a tight sub-multiple across a lot boundary when $p_{\text{unit}} \cdot L$ is small. The post-floor verification step decrements $k_0$ by `1` whenever `(cur_shares + k_0 * L) * unit_price > cap_val + 1e-9`, proving:
  $$(q_{\text{cur}} + k \cdot L) \cdot p_{\text{unit}} \le \text{cap\_val} + 10^{-9}$$
  with **zero off-by-1 integer lot mismatch**.

---

## 2. Parent Trade-Intent & T+1 Snapshot Rebalance Planning (`planning`)

`alfars-portfolio::planning` is the top-level core DAG module (`planning -> {error, target, rounding, valuation, deadzone}`). It consolidates all four scattered parent-intent sites (`pseudo_prod_intraday.rs::plan_rebalance_order`, `portfolio_t4.rs::activate_target`, `alfars-lab/src/lib.rs::refresh`, `alfars-lab/src/scheduler.rs::run_backtest`) together with `delta.rs` + `plan.rs::plan_rebalance` into five cohesive entrypoints.

### 2.1 Single-Asset & Dense Portfolio Rebalance Planning (`plan_order_intent`, `plan_portfolio_rebalance`)

```mermaid
flowchart LR
    I["Inputs: Weights, Shares, Cash, Valuation/Exec/Fallback Prices, Multipliers, Caps, Rules"] --> V["1. valuation::mark_to_market_into"]
    V --> D["2. deadzone::apply_weight_deadzone_into (FULL_EXIT_WEIGHT_EPS = 1e-12)"]
    D --> P["3. Per-Asset plan_order_intent (Cap via max_lots_for_cap, Tradability, rounding, Odd-Lot Full Close)"]
    P --> O["4. Deterministic Sells-Before-Buys Sort (ascending asset_index)"]
    O --> E["PortfolioRebalanceOutput (Hands Off to ADR-015 Executor)"]
```

#### Single-Asset Intent Planner (`plan_order_intent`)
Replaces the 15-argument `alfars-lab/src/pseudo_prod_intraday.rs:3324-3461` (`plan_rebalance_order`). Accepts `OrderIntentInput { reference_price, contract_multiplier, current_shares, target_value, cap_value, can_buy, can_sell, allow_short, lot_size, lot_rounding, min_trade_notional }` and returns `Result<Option<PlannedOrderIntent>, PortfolioError>`:

1. **Validation**: Reject non-finite `current_shares`, non-finite `target_value`, `!contract_multiplier.is_finite() || contract_multiplier <= 0.0`, or `!min_trade_notional.is_finite() || min_trade_notional < 0.0` with `PortfolioError::InvalidInput`.
2. **Unit price & notional delta gate**: Let `unit_px = reference_price * contract_multiplier` (`Ok(None)` if `!unit_px.is_finite() || unit_px <= 1e-12`), `cur_val = current_shares * unit_px`, `delta_val = target_value - cur_val`, and `notional_eps = min_trade_notional.max(1e-9)`. If `delta_val.abs() <= notional_eps`, return `Ok(None)`.
3. **Sell path (`delta_val < 0.0`)**:
   - Return `Ok(None)` if `!can_sell` or (`!allow_short && current_shares <= 1e-12`).
   - *Signed (`allow_short == true`)*:
     - If `target_value.abs() <= 1e-9`: `(qty, is_full_close) = (current_shares.max(0.0), true)` (odd-lot long exit).
     - Else if valid `lot_size` (`> 1e-12`): `tgt_shares = round_target_shares(target_value, unit_px, lot_size, lot_rounding)`, `qty = (current_shares - tgt_shares).max(0.0)`, `is_full_close = tgt_shares.abs() <= 1e-12`.
     - Else: `(qty, is_full_close) = (-delta_val / unit_px, false)`.
   - *Long-only (`allow_short == false`)*:
     - If `target_value <= 1e-9`: `qty = round_order_qty(current_shares, lot_size, lot_rounding, current_shares, true)` (`== current_shares`), `is_full_close = true`.
     - Else: `raw_qty = (-delta_val / unit_px).min(current_shares)`, `qty = round_order_qty(raw_qty, lot_size, lot_rounding, current_shares, false)`, `is_full_close = false`.
   - Emit `Ok(Some(PlannedOrderIntent { side: OrderSide::Sell, .. }))` iff `qty > 1e-12`.
4. **Buy path (`delta_val > 0.0`)**:
   - Return `Ok(None)` if `!can_buy`.
   - Apply optional `cap_value`: `eff_tgt_val = min(target_value, cap)` (`allow_short`) or `min(target_value, cap.max(0.0))` (long-only). Let `eff_delta_val = eff_tgt_val - cur_val`; return `Ok(None)` if `eff_delta_val <= notional_eps`.
   - *Signed (`allow_short == true`)*:
     - If `eff_tgt_val.abs() <= 1e-9 && current_shares < -1e-12`: `(qty, is_full_close) = (-current_shares, true)` (odd-lot short cover).
     - Else if valid `lot_size` (`> 1e-12`): `tgt_shares = round_target_shares(eff_tgt_val, unit_px, lot_size, lot_rounding)`, `qty = (tgt_shares - current_shares).max(0.0)`, `is_full_close = tgt_shares.abs() <= 1e-12`.
     - Else: `(qty, is_full_close) = (eff_delta_val / unit_px, false)`.
   - *Long-only (`allow_short == false`)*:
     - `max_buy_qty = match cap_value { Some(cap) => ((cap.max(0.0) + 1e-9 - cur_val).max(0.0)) / unit_px, None => f64::INFINITY }`.
     - `qty = round_order_qty(eff_delta_val / unit_px, lot_size, lot_rounding, max_buy_qty, false)`, `is_full_close = false`.
   - Emit `Ok(Some(PlannedOrderIntent { side: OrderSide::Buy, effective_target_value: eff_tgt_val, .. }))` iff `qty > 1e-12`.

#### Stateless Dense Rebalance Pipeline (`plan_portfolio_rebalance`)
Accepts `(cash, current_shares, target_weights, valuation_prices, exec_prices, fallback_prices, contract_multipliers, max_position_values, can_buy, can_sell, &PortfolioRebalanceConfig)` and returns `Result<PortfolioRebalanceOutput, PortfolioError>`:
1. Run `valuation::mark_to_market_into` $\to$ `(ValuationSummary, position_values, drifted_weights)`. If `valuation.nav <= 1e-12`, return empty `intents` and zero `target_values` cleanly without dividing by non-positive equity.
2. Run `deadzone::apply_weight_deadzone_with_mask` (backing `apply_weight_deadzone_into`) with `config.min_trade_delta`, `config.allow_short`, and `Some(exec_prices.unwrap_or(valuation_prices))` $\to$ `(target_values, traded_mask, DeadzoneSummary)`.
3. For each asset `i` where `traded_mask[i] == true`, invoke `plan_order_intent` (setting `asset_index = i`, `reference_price = active_exec_prices[i]`, `allow_odd_lot_full_exit = config.allow_odd_lot_full_exit`, `max_lots_for_cap` buy-side cap headroom, default `can_buy = true`, `can_sell = true`). Suppressed or unpriced assets never emit spurious orders even when `exec_prices[i] != valuation_prices[i]`.
4. Sort `intents: Vec<PlannedOrderIntent>` deterministically **sells-first (`OrderSide::Sell`), then buys (`OrderSide::Buy`), ascending `asset_index` within each side**.

### 2.2 Integer-Parent Target Activation & Weight-to-Target Conversion

1. **Integer-share parent intents (`plan_integer_parent_intents`)** — replaces `alfars-executor/src/portfolio_t4.rs:1909-1985` (`activate_target`):
   - Validates positive finite `nav`, matching slice lengths, finite non-negative `target_weights[i]` (`InvalidInput`), positive finite `unit_prices[i]` (`PriceUnavailable`), non-zero `quantity_increments[i]` (`InvalidInput`), and `raw_qty = nav * w_i / unit_prices[i] <= u64::MAX as f64` (`ResourceLimit`).
   - Floors each target via `rounding::floor_integer_lots(raw_qty.floor() as u64, increment)?` into `desired_quantities[i]`.
   - Diffs against `held_quantities[i]` (`desired > held` $\implies$ `OrderSide::Buy`, `held > desired` $\implies$ `OrderSide::Sell`), flags `odd_lot_full_exit = (side == OrderSide::Sell && desired == 0 && odd_lot_sell_only_full_exit[i])`, and sorts `IntegerTargetPlan.intents` **sells-first, then buys, ascending `instrument`**.

2. **Target weights to `TargetPosition` records (`weights_to_target_positions`)** — replaces `alfars-lab/src/lib.rs:2995-3018` (`refresh`) and `alfars-lab/src/scheduler.rs:4712-4738` (`run_backtest`):
   - Validates non-empty equal-length slices, positive finite `capital`, finite `weights[i]` (`InvalidInput`), and positive finite `prices[i]` (`PriceUnavailable`).
   - Computes `quantity = weights[i] * capital / prices[i]` and sets `value = weights[i]` for `SemanticsKind::Weight` or `weights[i] * capital` for `SemanticsKind::Amount | SemanticsKind::Shares`.

#### Explicit Depth-2 vs. Depth-3 Separation Boundary (ADR-014 vs. ADR-015)

| Responsibility | Owned By | Explicitly Excluded Here |
|---|---|---|
| Valuation, deadzone, cap-headroom, lot/increment quantization, signed & integer parent intents, T+1 snapshot netting, frictionless `cash_available` budget check | **Depth-2 `alfars-portfolio`** (ADR-014) | Zero fee rates, zero minimum-commission floor, zero slippage/impact, zero LOB matching, zero limit-lock rejection |
| Brokerage min-commission floors, square-root impact slippage, post-fee pro-rata cash scaling, Phase 3 `GreedyTopup` 1-lot loops, limit-up/down lockup, intraday LOB queue replay, T+1 lot settlement | **Depth-3 `alfars-executor`** (ADR-015) | Consumes parent intents from `alfars-portfolio` strictly downstream |

### 2.3 T+1 `TieredAccountSnapshot` Parent Delta & Cash-Chain Planner (`plan_rebalance_from_snapshot`)

Absorbed from `crates/alfars-portfolio/src/{delta.rs, plan.rs}` into `planning` (with zero-external-caller helpers `pub(crate) compute_parent_target_deltas` and `pub(crate) build_rebalance_plan`), operating strictly against L0b `alfars_contracts::trading::account_snapshot::TieredAccountSnapshot`:

1. **Snapshot validation**: Call `snapshot.validate()` (`PortfolioError::InvalidInput` on any non-finite field, negative `cash_available`/`cash_reserved`, negative pending quantity, or T+1 violation `sellable_qty < 0 || sellable_qty > settled_qty.max(0.0)`).
2. **Duplicate-instrument rejection & deterministic sort (`compute_parent_target_deltas`)**:
   - Insert each target's `InstrumentId` into `BTreeSet<InstrumentId>`; duplicates return `Err(PortfolioError::DuplicateInstrument { instrument })` (bridged to `T4PortfolioError::MergeConflict` inside `legacy::t4`).
   - Reject non-finite `target.quantity()` or `target.value` (`InvalidInput`).
   - Sort targets ascending by `instrument.as_u64()` ($O(M \log M)$).
3. **Three-tier in-flight netting**:
   $$q_i^{\text{eff}} = q_i^{\text{settled}} + q_i^{\text{pending\_buy}} - q_i^{\text{pending\_sell}}, \qquad \Delta q_i^{\text{raw}} = q_i^{\text{target}} - q_i^{\text{eff}}$$
   Prevents duplicate parent orders while prior child orders remain in flight.
4. **Reference-price resolution (`resolve_reference_price`)**:
   - *Priority 1 (explicit map)*: If `prices: Option<&BTreeMap<InstrumentId, f64>>` contains `inst`, require finite $p > 0.0$ (else `Err(PortfolioError::PriceUnavailable)`).
   - *Priority 2 (derived from target)*: Else if $|q_i^{\text{target}}| > 10^{-12}$, compute $p = \text{target.value} / q_i^{\text{target}}$; require finite $p > 0.0$ (else `Err(PortfolioError::PriceUnavailable)`).
   - *Priority 3 (zero-target liquidation)*: Else ($|q_i^{\text{target}}| \le 10^{-12}$): return $p = 0.0$ if $|\Delta q_i^{\text{raw}}| \le 10^{-12}$, otherwise fail closed with `Err(PortfolioError::PriceUnavailable)` because $0 / 0$ cannot price a liquidation without an explicit `prices` entry.
5. **Optional T+1 sellable-inventory clamping (`enforce_t1_sell_cap`)**:
   Compute legally remaining unlocked sellable quantity:
   $$q_i^{\text{sell\_rem}} = \max\!\big(q_i^{\text{sellable}} - q_i^{\text{pending\_sell}},\; 0.0\big)$$
   When `enforce_t1_sell_cap == true` and $\Delta q_i^{\text{raw}} < -10^{-12}$:
   - Let $d_{\text{sell}} = -\Delta q_i^{\text{raw}}$.
   - If $d_{\text{sell}} > q_i^{\text{sell\_rem}} + 10^{-12}$: set `sell_capped_by_t1 = true` and
     $$\Delta q_i^{\text{exec}} = \begin{cases} 0.0 & \text{if } q_i^{\text{sell\_rem}} \le 10^{-12} \\ -q_i^{\text{sell\_rem}} & \text{otherwise} \end{cases}$$
   - Else: $\Delta q_i^{\text{exec}} = \Delta q_i^{\text{raw}}$, `sell_capped_by_t1 = false`.
   - Snap tiny residual $|\Delta q_i^{\text{exec}}| \le 10^{-12} \mapsto 0.0$, and compute signed notional $V_i^{\text{est}} = \Delta q_i^{\text{exec}} \cdot p_i^{\text{ref}}$.
6. **Cash-chain & `cash_available`-only budget conservation (`build_rebalance_plan`)**:
   - Emit `RebalancePlan.sequence` (`ExecutionStep { instrument, side, quantity: |Δq_exec| }`) sorted **sells-first, then buys**, ascending `instrument.as_u64()` within each side.
   - Accumulate `sell_total = sum(-V_est for sells)` and `buy_total = sum(+V_est for buys)`, emitting one `CashEvent { at, amount: sell_total, available_at: SettlementTiming::T0 }` at the earliest target timestamp.
   - **Strict `cash_available` conservation (never spends `cash_reserved`)**:
     $$\text{buy\_total} \le \text{snapshot.cash\_available} + \text{sell\_total} + 10^{-8}$$
     Violations return `Err(PortfolioError::BudgetMismatch)`, ensuring frozen cash (`snapshot.cash_reserved`) earmarked for pending buy orders is never double-allocated.

---

## 3. Independent Offline Pure-NumPy Reference Oracle Contract (`portfolio_rebalance_oracle.py`)

Under ADR-014 Stage 3, `py-alfars/tests/oracles/portfolio_rebalance_oracle.py` closes the independent verification gate for `alfars-portfolio` in `py-alfars/tests/test_human_oracles.py` and CI (see [verification-and-oracles.md](../../../architecture/verification-and-oracles.md)).

### 3.1 Hard Independence & Zero-Optional-Dependency Rules

- **Permitted imports strictly**: `numpy` and Python standard library (`math`, `fractions`, `datetime`, `dataclasses`, `typing`, `collections.abc`) only.
- **Strictly forbidden**: `scipy`, `pandas`, `vectorbt`, `cvxpy`, `clarabel`, `sklearn`, `lightgbm`, and any `alfars` runtime import — verified hermetically under minimal CI environments with optional packages absent or blocked.
- **Algorithmic independence**: Each oracle component uses a mathematically or structurally distinct reference formulation from Rust's implementation (vectorized `np.searchsorted` vs. stateful cursors; `datetime.timezone` civil-date projection vs. L0 `MarketTz`; exact rational `fractions.Fraction` lot bounds vs. IEEE-754 `f64` guarded floor).

### 3.2 Five Independent Oracle Components

```mermaid
flowchart LR
    C1["1. project_long_only_weights & blend_sleeves (np.searchsorted + datetime.timezone)"] --> G["test_human_oracles.py & CI Gate"]
    C2["2. mtm_valuation_oracle (Vectorized Dot Product & Strict Scalar NAV)"] --> G
    C3["3. deadzone_filter_oracle (Boolean Masking + 1e-12 Exit Bypass)"] --> G
    C4["4. lot_rounding_and_cap_oracle (Exact Rational Fraction Ground Truth)"] --> G
    C5["5. plan_portfolio_rebalance_oracle (End-to-End Pipeline & T+1 Snapshot Netting)"] --> G
```

#### Component 1 — Long-Only Simplex Bridge & Multi-Sleeve Blending (`project_long_only_weights_oracle`, `blend_sleeves_oracle`)
- Implements `project_long_only_weights_oracle` using sequential left-to-right float accumulation, enforcing `w >= -1e-12`, aggregate `projected_negative_mass <= 1e-12`, canonical `+0.0` clamping, and `|sum - 1.0| <= 1e-12`.
- Implements `blend_sleeves_oracle` via **vectorized `np.searchsorted(sleeve_timestamps, output_timestamps, side="right") - 1`** (algorithmically distinct from Rust's monotone stateful cursor loop) paired with Python stdlib `datetime.datetime.fromtimestamp(us / 1e6, tz=datetime.timezone(datetime.timedelta(minutes=offset_min))).date()` for `MarketTz` civil-date window filtering.
- Cross-checks `SleeveAllocation::{Equal, Fixed}` (including repeating fractions like $S = 3$), staggered rebalance cadences, pre-window carryover books, UTC vs. `AsiaShanghai` (`+480 min`) vs. negative `FixedOffsetMinutes` midnight boundary windowing, sorted union instrument alignment, `active_book_indices`, and post-blend weight conservation (`|sum - 1.0| <= 1e-12`).

#### Component 2 — Mark-to-Market Valuation & Drifted Weights (`mtm_valuation_oracle`)
- Vectorized NumPy evaluation matching `mark_to_market_into` and an independent strict scalar sum matching `strict_marked_nav`.
- Resolves `eff_px = np.where(valid(px), px, np.where(valid(fb), fb, 0.0))`, masks active holdings (`np.abs(q) > 1e-12` if `allow_short` else `q > 1e-12`), computes `pos_val = np.where(active & (eff_px > 0), q * eff_px * mult, 0.0)`, `nav = cash + float(np.sum(pos_val))`, `drifted_w = np.where(nav > 1e-12, pos_val / nav, 0.0)`, and `cash_ratio = cash / nav if nav > 1e-12 else 0.0`.
- Cross-checks unit and futures-style contract multipliers ($m_i \in \{1, 10, 300\}$), suspended fallback prices vs. strict `strict_marked_nav` rejection, signed short positions, zero/negative NAV insolvency, and exact partition identity `cash_ratio + sum(drifted_w) == 1.0`.

#### Component 3 — Weight-Level Deadzone & Unified Full-Exit Bypass (`deadzone_filter_oracle`)
- Independent vectorized NumPy boolean masking matching `apply_weight_deadzone_into` and `DeadzoneSummary`:
  - `w_t = np.where(np.isfinite(target_w), target_w if allow_short else np.maximum(target_w, 0.0), 0.0)`
  - `must_exit = (np.abs(w_t) <= 1e-12) & (np.abs(cur_w) > 1e-12)`
  - `trade = has_exec & (must_exit | (np.abs(w_t - cur_w) >= min_trade_delta))` when `min_trade_delta > 0`, else `has_exec & (must_exit | (np.abs(w_t - cur_w) > 1e-12))`.
- Cross-checks zero-trade fixed points, mandatory full-exit bypass on sub-deadzone holdings ($0 < |\text{cur\_w}| < \text{min\_trade\_delta}$, long and short), exact `current_values` retention on suppressed names (zero round-trip drift), non-finite target sanitization, `suppressed_count` / `full_exit_count`, and boundary cases in $(10^{-12}, 10^{-9})$ verifying `FULL_EXIT_WEIGHT_EPS = 1e-12`.

#### Component 4 — Canonical Lot Quantization, Min+Increment & Exact-Rational Cap Headroom (`lot_rounding_and_cap_oracle`)
- Uses Python stdlib **`fractions.Fraction`** to compute exact rational ground truth for `max_lots_for_cap`, `floor_quantity`, `floor_integer_lots`, and `round_to_board_lot` on tricky binary/decimal boundaries (`100.0 * 10.0`, `0.3 * 100.0`, `10.1 * 100.0`, STAR `M = 200 / I = 1`, Main Board `M = 100 / I = 100`), verifying that Rust's guarded `f64` kernels produce **zero off-by-1 integer lot mismatches**.
- Implements explicit half-away-from-zero nearest rounding (`math.copysign(math.floor(abs(r) + 0.5), r)`) for `LotRoundingPolicy::Nearest` alongside `Floor` / `GreedyTopup` (`math.trunc` / `math.floor`), side-aware `round_to_board_lot` (`Buy => floor`, `Sell => ceil`), `round_order_qty` (including `odd_lot_full_exit = True`), and `round_target_shares`.

#### Component 5 — End-to-End Rebalance Planning & T+1 Snapshot Netting (`plan_portfolio_rebalance_oracle`)
- Composes Components 2–4 end-to-end (`mark_to_market_into` $\to$ `apply_weight_deadzone_into` $\to$ `plan_order_intent` $\to$ sells-before-buys sort) matching `plan_portfolio_rebalance` across long-only, signed short, continuous, integer-lot (`Floor`, `Nearest`, `GreedyTopup`), odd-lot full-close, single-asset cap, and `min_trade_notional` scenarios, plus `plan_integer_parent_intents` and `weights_to_target_positions`.
- Independently implements `plan_rebalance_from_snapshot_oracle`: three-tier netting (`effective = settled + pending_buy - pending_sell`), `remaining_sellable = max(sellable - pending_sell, 0)` clamping and `sell_capped_by_t1` flagging, zero-target liquidation reference-price enforcement, duplicate-instrument rejection, sells-before-buys `RebalancePlan.sequence` ordering, and strict `cash_available`-only budget verification (`buy_total <= cash_available + sell_total + 1e-8`, ignoring `cash_reserved`).

### 3.3 Exact Verification Matrix & Tolerance Table

| # | Oracle Component | Target Rust / Python Entry Points | Required Test Scenarios | Acceptance Tolerances |
|---|---|---|---|---|
| **1** | **`project_long_only_weights_oracle` & `blend_sleeves_oracle`** | `blend::{project_long_only_weights, blend_sleeves}`, `alfars.blend_sleeves` | Numerical-zero bridge `[-1e-12, 0]`, aggregate negative mass `> 1e-12` reject, `NaN`/non-unit reject, `SleeveAllocation::{Equal, Fixed}` ($S = 3$), staggered cadences, pre-window carryover, `MarketTz::{Utc, AsiaShanghai, FixedOffsetMinutes}` midnight boundaries | Weights **`atol = 1e-12`**, row sum **`\|sum - 1.0\| <= 1e-12`**, exact `dates`, `instruments`, and `active_book_indices` equality |
| **2** | **`mtm_valuation_oracle`** | `valuation::{mark_to_market_into, strict_marked_nav}` | Unit & non-unit contract multipliers, primary vs. fallback prices, `strict_marked_nav` missing-price reject, signed short positions, zero/negative NAV insolvency, equity partition | `nav`, `holdings_value`, `position_values`, `drifted_weights`, `cash_ratio`: **`atol = 1e-12`**, exact `active_holdings` equality |
| **3** | **`deadzone_filter_oracle`** | `deadzone::apply_weight_deadzone_into` | Zero-trade fixed point, mandatory full-exit bypass on $0 < \|\text{cur\_w}\| < \text{min\_trade\_delta}$ (long & short), $(10^{-12}, 10^{-9})$ threshold unification (`FULL_EXIT_WEIGHT_EPS = 1e-12`), `NaN` target sanitization, bit-exact `current_values` retention on suppressed entries | `target_values`: **`atol = 1e-12`** (`0.0` exact diff on suppressed entries), exact `DeadzoneSummary` (`any_trade`, `suppressed_count`, `full_exit_count`) match |
| **4** | **`lot_rounding_and_cap_oracle`** | `rounding::{max_lots_for_cap, round_order_qty, round_target_shares, floor_quantity, floor_integer_lots, round_to_board_lot}` | `LotRoundingPolicy::{Floor, Nearest, GreedyTopup}` (half-away-from-zero ties $\pm 2.5$), side-aware `round_to_board_lot` (`Buy => floor`, `Sell => ceil`), STAR `M=200/I=1` & Main `M=100/I=100` `floor_quantity`, `floor_integer_lots`, `odd_lot_full_exit`, exact-multiple `max_lots_for_cap` (`100.0 * 10.0`, `0.3 * 100.0`, `10.1 * 100.0`, `NaN`/`±∞` caps) | **Exact integer lot equality (`0` off-by-1 mismatch)**; exact odd-lot full-exit share equality (`atol = 1e-12`) |
| **5** | **`plan_portfolio_rebalance_oracle`** | `planning::{plan_order_intent, plan_portfolio_rebalance, plan_integer_parent_intents, weights_to_target_positions, plan_rebalance_from_snapshot}`, `alfars.plan_portfolio_rebalance` | End-to-end `mark_to_market_into -> apply_weight_deadzone_into -> plan_order_intent -> sells-first sort`; T4 integer parent intents; `weights_to_target_positions`; T+1 `TieredAccountSnapshot` pending buy/sell netting, `sell_capped_by_t1`, zero-target liquidation price check, `cash_available`-only budget vs. `cash_reserved` | Exact integer lot delta match (`0` mismatch) / continuous delta & notional **`atol = 1e-12`**; exact `OrderSide`, `asset_index` / `InstrumentId` ordering, `is_full_close` & `sell_capped_by_t1` match; cash budget boundary **`1e-8`** |

### 3.4 Complexity Summary (`rounding` & `planning`)

Let $N$ be universe size and $M$ be the number of target instruments in a T+1 snapshot rebalance request.

| Kernel | Time Complexity | Auxiliary Space |
|---|---|---|
| `rounding::{max_lots_for_cap, round_order_qty, round_target_shares, floor_quantity, floor_integer_lots, round_to_board_lot}` | $O(1)$ per asset | $O(1)$ |
| `planning::plan_order_intent` | $O(1)$ per asset | $O(1)$ |
| `planning::plan_portfolio_rebalance` | $O(N + K \log K)$ for $K \le N$ emitted intents | $O(N)$ |
| `planning::plan_integer_parent_intents` | $O(N + K \log K)$ for $K \le N$ non-zero intents | $O(N)$ |
| `planning::weights_to_target_positions` | $O(N)$ | $O(N)$ |
| `planning::plan_rebalance_from_snapshot` (`compute_parent_target_deltas` + `build_rebalance_plan`) | $O\big(M \log M + M \log |\text{snapshot.positions}|\big)$ | $O(M)$ |
