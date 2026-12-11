# `alfars-executor` Intraday Snapshot & FIFO MBO Matching, CUDA Pure-T1 & Pure-NumPy Oracle Contract

> Layer: **L2 Pure-Compute Execution Simulation, Settlement & Matching Plane (`alfars-executor`, Depth 3 Allocation Pipeline)** · Governing ADR: [ADR-015](../../../decisions/ADR-015-l2-pure-compute-execution-simulation-plane-decomposition.md) · Architecture: [alfars-executor.md](../../../architecture/modules/l2/alfars-executor.md)

This document specifies (1) the pure zero-I/O intraday L1/L2 depth-snapshot and L2/L3 Market-By-Order (MBO) deterministic price-time FIFO `LimitOrderBook` matching engine (`intraday`: `IntradayMatchIndex::{from_snapshot_sessions, from_mbo_sessions}`, internal/caller-backed `LimitOrderBook`, `trim_fills_to_lot`, `trim_buy_fills_to_cash_and_lot`, `execute_snapshot_order`, `execute_lob_order`, `compute_bps_breakdown`, 2-leg futures roll, post-sell `GreedyTopup`, `execute_intraday_rebalance_step_with_options`, and `run_intraday_replay`, absorbed vertically from ~2,563 production LOC in `alfars-lab/src/pseudo_prod_intraday.rs` while leaving Arrow/Parquet loading strictly in L3); (2) the optional CUDA pure-T1 screening backend (`gpu_t1`, sole audited `unsafe` file under `#![deny(unsafe_code)]`); and (3) the independent offline pure-NumPy/stdlib reference oracle contract (`py-alfars/tests/oracles/t1_backtest_oracle.py`). Companion T+1 matrix NAV, PIT statutory costs, board limit-lock tradability, daily compounding NAV settlement, and T+1 lot accounting live in [t1-nav-settlement-and-costs.md](t1-nav-settlement-and-costs.md).

---

## 1. Intraday Snapshot & FIFO MBO `LimitOrderBook` Engine (`intraday`)

Core module `intraday` (`intraday -> {error, cost, tradability}` + Depth-2 `alfars-portfolio`) executes daily portfolio rebalance targets against pre-loaded, cutoff-pruned intraday order-book event streams without any Arrow, Parquet, `alfars-data`, or filesystem dependency.

### 1.1 Data Structures, Tick Quantization & Index Layout

1. **Cutoff-Pruned Session Index (`IntradayMatchIndex`)**:
   - Constructed via pure zero-Arrow constructors `IntradayMatchIndex::from_snapshot_sessions` and `IntradayMatchIndex::from_mbo_sessions` (fed from L3 `alfars-lab`'s Arrow/Parquet loader or synthetic test fixtures), storing `cutoff_ymd: i32` alongside an immutable `MatchIndexPayload`:
     - `Snapshot(BTreeMap<(i32, String), Vec<SnapshotBookEvent>>)`: per-`(trade_date_ymd, symbol)` chronological sequence of multi-level depth snapshots (`bids` sorted best-to-worst descending, `asks` ascending, capped at `MAX_SNAPSHOT_LEVELS = 10`, with optional `last_px`, `limit_up`, `limit_down`).
     - `Lob(BTreeMap<(i32, String), Vec<MboEvent>>)`: per-`(trade_date_ymd, symbol)` chronological MBO stream ordered by `(timestamp_us, source_rank, seq)` carrying `MboEventType::{Add, Cancel, Trade, Modify}`, `side`, `price`, `qty`, `order_id`, `bid_order_id`, and `ask_order_id`.
   - **PIT guard**: Every step checks `exec_ymd <= index.cutoff_ymd` before consulting any session; violations fail closed with a lookahead error. Missing sessions never fabricate fills — they fail closed as `0` fill (`unfilled_orders += 1`).

2. **Deterministic Price-Time FIFO `LimitOrderBook`** *(crate-internal engine behind `IntradayMatchIndex` / `execute_intraday_rebalance_step_with_options` / `run_intraday_replay`; exposed publicly only where directly caller-backed)*:
   - **Integer tick quantization (`PRICE_TICK_SCALE = 10_000.0`)**:
     $$\operatorname{price\_to\_ticks}(p) = \operatorname{round}(p \cdot 10^4) \in \mathbb{Z}_{>0}, \qquad \operatorname{ticks\_to\_price}(k) = k / 10^4$$
     Eliminates floating-point key drift across sorted price levels while supporting 4-decimal sub-cent ticks.
   - **Book structures**:
     - `bids: BTreeMap<i64, VecDeque<RestingOrder>>` (best market bid found by reverse iteration skipping `is_ours` orders);
     - `asks: BTreeMap<i64, VecDeque<RestingOrder>>` (best market ask found by forward iteration skipping `is_ours` orders);
     - `order_index: HashMap<u64, OrderLoc>` mapping live external `order_id -> { side, price_ticks }` for $O(1)$ level lookup on cancels, modifies, and ID-linked trades;
     - `our_resting: Option<OurRestingState>` tracking our single active simulated passive order (`OUR_ORDER_ID = u64::MAX`, `is_ours = true`, `{ side, price_ticks, remaining_qty }`).

```mermaid
flowchart LR
    MBO["MBO Stream: Add / Cancel / Modify / Trade"] --> B["LimitOrderBook (BTreeMap Tick Queues + HashMap Order Index)"]
    B --> SW["Aggressive Sweep (sweep_opposite, skips is_ours)"]
    B --> PQ["Passive Queue Tracking (queue_ahead, trade-through & at-level FIFO)"]
    SW --> SEG["Fill Segments (price, qty pairs)"]
    PQ --> SEG
    SEG --> TRIM["trim_fills_to_lot / trim_buy_fills_to_cash_and_lot"]
    TRIM --> ATTR["compute_bps_breakdown (spread + impact == total)"]
```

3. **FIFO State-Transition Rules in `LimitOrderBook`**:
   Let `EPS = 1e-12`.
   - **`apply_add(side, price, qty, order_id)`**: Rejects non-finite/non-positive price or qty (`qty <= EPS`, `ticks <= 0`). If an external `order_id` already exists in `order_index`, removes the stale entry first. Appends to the back of the level's `VecDeque` and updates `order_index`.
   - **`apply_cancel(ev)`**:
     - Named cancel (`ev.order_id != 0`): looks up `loc` in `order_index`, scans the level's `VecDeque`, removes the order (and prunes an empty price level + `order_index`) when `ev.qty <= EPS || ev.qty + EPS >= order.qty`, else reduces `order.qty -= ev.qty`.
     - Anonymous cancel (`ev.order_id == 0`, with `side` and valid `price`): drains non-`is_ours` orders front-to-back at `(side, ticks)` up to `ev.qty` (or entire level if `ev.qty <= EPS`).
   - **`apply_modify(ev)` (strict FIFO queue-priority rule)**:
     - Non-positive `ev.qty` removes the order; unknown `order_id` falls back to `apply_add`.
     - **Queue priority is preserved strictly if and only if** `new_side == loc.side && new_ticks == loc.price_ticks && ev.qty <= order.qty + EPS` (in-place quantity decrease).
     - Any price change, side change, or quantity increase removes the order and re-appends it at the **back** of the target level's `VecDeque`, forfeiting queue priority.
   - **`apply_trade(ev)` (passive queue execution & book synchronization)**:
     When `our_resting = Some(our)` is live and `ev.qty > EPS`:
     1. *Trade-through*: If `our.side == Buy && 0 < trade_ticks < our.price_ticks` or `our.side == Sell && trade_ticks > our.price_ticks`, fill our passive order immediately at `our.price_ticks` for up to `min(ev.qty, our.remaining_qty, max_aff)`.
     2. *At-level trade (`trade_ticks == our.price_ticks`)*: Check `hits_our_passive_side` (opposite aggressor side, or `passive_oid` resting at our level, or anonymous side consistent with best market touch). Compute `our_pos` and `queue_ahead = sum(o.qty for non-ours orders before our_pos)`:
        - **Target order strictly ahead (`t_pos < our_pos`)**: Reduce `passive_oid` by `ev.qty`; if `spillover = max(ev.qty - consumed, 0) > EPS` and `queue_ahead - consumed <= EPS`, fill our order by `spillover`.
        - **Target order behind us (`t_pos >= our_pos`)**: Reduce `passive_oid` by `ev.qty`; fill our order by `ev.qty` iff `queue_ahead <= EPS` (we are at queue head).
        - **Anonymous / pre-session ID (`t_pos == None`)**: Pop/reduce market orders from `q.front()` strictly ahead of `our` until `is_ours` reaches front, then fill our order with remaining `rem_trade`.
     3. Synchronize any remaining unconsumed historical `bid_order_id`, `ask_order_id`, or anonymous passive-side depth at `trade_ticks`.

### 1.2 Fill Trimming & Exact Cash/Lot Feasibility Invariants

Both snapshot and LOB engines accumulate raw executed fills chronologically (best-to-worst price) into `segments: Vec<(f64, f64)>` (`(fill_price, fill_qty)`), then canonicalize them in place:

1. **Integer-lot trimming (`trim_fills_to_lot`)**:
   - Let $Q = \sum_k q_k$. If $Q \le 10^{-12}$, clear `segments` and return `(0.0, 0.0)`.
   - If `lot_size = Some(L)` with finite $L > 10^{-12}$:
     $$Q_{\text{target}} = \left\lfloor \frac{Q + 10^{-9}}{L} \right\rfloor \cdot L, \qquad \text{excess} = Q - Q_{\text{target}}$$
     Trim `excess` strictly from **`segments.last_mut()`** (popping or reducing the last/worst-priced segments first). Because later segments are at equal-or-worse execution prices, trimming from the tail guarantees the kept VWAP is never artificially degraded and `final_notional == sum(px * q)` holds bit-for-bit across surviving segments.

2. **Cash + min-commission + lot trimming (`trim_buy_fills_to_cash_and_lot`)**:
   - First invoke `trim_fills_to_lot(segments, lot_size)`.
   - If `qty <= EPS || !avail_cash.is_finite() || min_commission <= 0.0`, return immediately (proportional buy fees were already enforced via `rem_cash` during the sweep).
   - Otherwise, loop until `notional + fee <= avail_cash + 1e-10` (or `segments` empties to `(0.0, 0.0)`), where `notional = raw_notional * max(contract_mult, EPS)` and `fee = compute_fill_cost(notional, true, buy_comm_rate, buy_extra_rate, min_commission)`:
     - **Lot-aligned (`lot_size = Some(L)`)**: Drop exactly `1` lot ($L$ shares) from the tail segments and re-invoke `trim_fills_to_lot` to preserve exact integer lot multiples.
     - **Continuous (`lot_size = None`)**: Compute `excess_cash = (notional + fee) - avail_cash`, compute `drop_qty = max(excess_cash / max(last_px * mult * (1 + buy_extra_rate.max(0)), EPS), EPS)`, and subtract from/pop the tail segment.
   - **Post-condition**: Guarantees both `filled_qty % L == 0` (when lot-constrained) and strict cash feasibility `filled_notional + compute_fill_cost(...) <= avail_cash + 1e-10` — cleanly returning `(0.0, 0.0)` if even 1 lot plus `min_commission` exceeds `avail_cash`.

### 1.3 Snapshot Sweep (`execute_snapshot_order`), LOB Order Matching (`execute_lob_order`) & Bps Attribution

#### Snapshot Execution (`execute_snapshot_order`)

1. Filter `events` to usable snapshots (`!bids.is_empty() || !asks.is_empty()`).
2. Select execution slices (`select_snapshot_indices`):
   - `"open"` $\to$ `[0]` (first usable snapshot);
   - `"close"` $\to$ `[usable.len() - 1]` (last usable snapshot);
   - `"vwap"` / other $\to$ up to `MAX_VWAP_SLICES = 8` evenly spaced deduplicated indices $\text{idx}_k = \lfloor k \cdot (U - 1) / \max(K - 1, 1) \rfloor$.
3. Record arrival benchmark `(arrival_mid, arrival_touch)` from the first selected snapshot (`mid = 0.5 * (best_bid + best_ask)` with single-sided fallback; `touch = best_ask` for Buy, `best_bid` for Sell).
4. Split `order_qty` evenly across the $K$ slices (with exact closing remainder on the final slice), carrying any unfilled `carry_qty` forward to the next slice:
   - **Buy sweep (`snap.asks`)**: Skip any level violating **limit-up gating** (`lvl.price > limit_up + PRICE_TOL`, `PRICE_TOL = 1e-9`). Compute `unit_cash = lvl.price * mult * (1 + max(buy_comm_rate + buy_extra_rate, 0))`, `max_aff = rem_cash / unit_cash`, take `min(target_slice, lvl.qty, max_aff)`, push `(lvl.price, take)`, and decrement `rem_cash`.
   - **Sell sweep (`snap.bids`)**: Skip any level violating **limit-down gating** (`lvl.price < limit_down - PRICE_TOL`), take `min(target_slice, lvl.qty)`, and push `(lvl.price, take)`.
5. Trim segments via `trim_buy_fills_to_cash_and_lot` (Buy) or `trim_fills_to_lot` (Sell).

#### LOB Order Execution (`execute_lob_order`)

1. Determine opening injection point `open_idx = find_lob_opening_inject_idx(events)` — the first non-`Add` event once two-sided depth has formed (or any depth if single-sided session), or the first `Trade` after any `Add`.
   - `"close"` sets `inject_idx = max(open_idx, (9 * events.len()) / 10)`; `"open"` and `"vwap"` inject at `open_idx`.
2. Replay `events[..inject_idx]` into an empty `LimitOrderBook` (and advance cursor if pre-injection cancels cleared the book) to construct the strictly causal arrival book state and record `(arrival_mid, arrival_touch)` (guarding against crossed quotes: Buy touch uses `best_ask` only if `>= mid`, Sell touch uses `best_bid` only if `<= mid`).
3. **Order injection (`finish_lob_after_injection`)**:
   - **`"vwap"` (`passive_first == true`)**: Places our order passively at own-side touch (`best_bid` for Buy, `best_ask` for Sell) behind the existing queue; if own side is empty but opposite side has depth, sweeps opposite levels aggressively and rests any unfilled remainder passively.
   - **`"open"` / `"close"` (`passive_first == false`)**: Aggressively sweeps opposite levels (`sweep_opposite`, skipping `is_ours`, respecting `rem_cash` on buys); any unfilled remainder rests passively at own touch (falling back to opposite touch or `arrival_mid`).
4. Replay remaining `events[inject_idx..]` through session close (exiting early as soon as `book.our_resting.is_none()`), then apply `trim_buy_fills_to_cash_and_lot` (Buy) or `trim_fills_to_lot` (Sell).

#### Exact Spread / Impact / Total Slippage Bps Attribution (`compute_bps_breakdown`)

Let $m_0$ be `arrival_mid`, $p_{\text{touch}}$ be `arrival_touch`, and $\bar{p}_{\text{fill}} = \text{raw\_notional} / \text{filled\_qty}$ (returning `(0, 0, 0)` if `!m_0.is_finite() || m_0 <= 1e-12`):

| Side | `spread_bps` | `market_impact_bps` | `total_slippage_bps` |
|---|---|---|---|
| **Buy** | $\dfrac{p_{\text{touch}} - m_0}{m_0} \cdot 10^4$ | $\dfrac{\bar{p}_{\text{fill}} - p_{\text{touch}}}{m_0} \cdot 10^4$ | $\dfrac{\bar{p}_{\text{fill}} - m_0}{m_0} \cdot 10^4$ |
| **Sell** | $\dfrac{m_0 - p_{\text{touch}}}{m_0} \cdot 10^4$ | $\dfrac{p_{\text{touch}} - \bar{p}_{\text{fill}}}{m_0} \cdot 10^4$ | $\dfrac{m_0 - \bar{p}_{\text{fill}}}{m_0} \cdot 10^4$ |

Satisfies the exact additive decomposition $\text{spread\_bps} + \text{market\_impact\_bps} = \text{total\_slippage\_bps}$. Across orders and days (`merge_attribution`), bps metrics aggregate by filled-notional weighting, while `fill_rate = clamp(filled_notional / intended_notional, 0, 1)` (`1.0` when intended notional $\le 10^{-12}$) and `unfilled_ratio = 1.0 - fill_rate`.

### 1.4 2-Leg Futures Roll, Post-Sell `GreedyTopup` & Multi-Day Replay

`execute_intraday_rebalance_step_with_options` and `run_intraday_replay` compose Depth-2 `alfars-portfolio` planning with Depth-3 intraday execution in four deterministic phases:

1. **Phase 0 — Two-Leg Dominant-Contract Roll**:
   When `held_contract[i] = Some(old_sym)` differs from today's active contract `active_sym` (from `routing_symbols[i]`, fallback `symbols[i]`) and `|cur_shares| > 1e-12`:
   - **Leg 1 (Expiring close)**: Matches a full close (`close_side = Sell` if `cur_shares > 0` else `Buy`, `lot_size = None` to prevent odd-lot residuals on expiring contracts) against `old_sym`'s intraday book, gated by `can_sell`/`can_buy` and `avail_cash` (long-only).
   - **Fail-closed unclosed-roll lock**: If `|req.shares[i]| > 1e-12` remains after Leg 1 (e.g., missing session or partial fill), sets `roll_unclosed[i] = true` and **skips Leg 2**, retaining `held_contract[i] = Some(old_sym)` so overlapping dual-contract exposure never enters the single per-product share slot.
   - **Leg 2 (Active open)**: If Leg 1 closes cleanly to `0.0`, clears `held_contract[i] = None` and proceeds to Depth-2 `alfars_portfolio::plan_order_intent` on `active_sym` from `0.0` shares.
2. **Parent-Order Planning**: Resolves `session_ref_price` (intraday arrival mid if session exists, else `fallback_exec_px`) and calls `alfars_portfolio::plan_order_intent` (`min_trade_notional = 1e-9`) to partition trades into `sell_orders` and `buy_orders`. Full-close orders pass `eff_lot = None` into matching so odd-lot positions clear completely.
3. **Phase 1 & 2 (`sell_before_buy`) + Post-Sell `GreedyTopup`**:
   - Executes `run_sells` then `run_buys` when `sell_before_buy == true` (or `run_buys` then `run_sells` when `false`).
   - Inside `run_buys`, when `!allow_short && lot_rounding == LotRoundingPolicy::GreedyTopup && lot > EPS && acc.avail_cash > EPS`:
     - Computes residual investable cash `extra_cash = max(acc.avail_cash - sum(planned_notional + compute_fill_cost(...)), 0)` using post-sell `acc.avail_cash`;
     - Iteratively adds `+1 lot` to the planned buy order with maximum positive dollar deficit `ord.tgt_val - (ord.cur_val + ord.qty * unit_px)` (`> best_deficit + 1e-9`, deterministic ascending tie-break), respecting optional `cap_val` (`next_val <= cap + 1e-9`) and exact marginal fee `lot * unit_px + max(new_fee - old_fee, 0) <= extra_cash + 1e-9`, prior to dispatching the topped-up buy orders into the intraday book.
   - Applies each fill via `apply_order_fill_to_acc`: updates `shares[i]`, updates `avail_cash` by $\mp(\text{filled\_notional} \pm \text{compute\_fill\_cost}(\dots))$, snaps cash dust within `max(|req.cash|, 1.0) * 1e-12` to `0.0`, classifies `filled_orders` (`filled_qty + 1e-9 >= ord_qty`) vs. `partial_fill_orders` vs. `unfilled_orders`, and updates `held_contract[i]` for non-unclosed rolls.
4. **Multi-Day Replay (`run_intraday_replay`)**: Iterates $t = 0, \dots, T - 1$ maintaining `last_px`, calling Depth-2 `mark_to_market_into` and `apply_weight_deadzone_into`, invoking `execute_intraday_rebalance_step_with_options` on non-skipped post-warmup days, aggregating `merge_attribution`, and enforcing the absorbing bankruptcy floor whenever pre-rebalance `exec_eq <= 0.0` or EOD `equity <= 0.0` (liquidating `shares`, `held_contract`, and `cash` to `0.0` with `ret = -1.0` on the insolvency day and `0.0` thereafter).

### 1.5 Complexity Summary (`intraday`)

Let $S$ be total indexed `(date, symbol)` sessions, $E$ events in one session, $L$ active LOB price levels, $Q_{\text{lvl}}$ average orders per price level, $M_{\text{live}} \le E$ peak resting orders, $K_{\text{snap}} \le 8$ VWAP slices, $D_{\text{lvl}} \le 10$ snapshot depth levels, and $N$ assets per day.

| Operation | Time Complexity | Auxiliary Space |
|---|---|---|
| `IntradayMatchIndex` session lookup | $O(\log S)$ | $O(1)$ |
| `LimitOrderBook::{apply_add, apply_cancel, apply_modify, apply_trade}` | $O(\log L + Q_{\text{lvl}})$ per event | $O(M_{\text{live}})$ total book state |
| `execute_lob_order` (single order) | $O(E \cdot (\log L + Q_{\text{lvl}}))$ | $O(M_{\text{live}} + |\text{segments}|)$ |
| `execute_snapshot_order` (single order) | $O(E + K_{\text{snap}} \cdot D_{\text{lvl}} + T_{\text{trim}})$ | $O(E + K_{\text{snap}} \cdot D_{\text{lvl}})$ |
| `trim_fills_to_lot` / `trim_buy_fills_to_cash_and_lot` | $O(|\text{segments}| + T_{\text{trim}})$ | $O(1)$ in-place |
| `execute_intraday_rebalance_step_with_options` | $O\big(N (\log S + M_{\text{topup}}) + \sum_{\text{orders}} \text{match\_cost}\big)$ | $O(N + M_{\text{live}})$ |

---

## 2. Optional CUDA Pure-T1 Backend (`gpu_t1`, `#[cfg(feature = "gpu")]`)

`gpu_t1` (`gpu_t1 -> {error, cost}`) isolates `cudarc` behind the optional `gpu` Cargo feature and serves as the **sole audited `unsafe` file** in `alfars-executor` under crate-root `#![deny(unsafe_code)]` (with reasoned `#[allow(unsafe_code, reason = "...")]` on its `2` CUDA launch sites; dead `gpu_t1_original` and `GpuT1::synchronize` are deleted under ADR-015 Stage 1a).

### 2.1 Pure-T1 Semantics, NVRTC Compilation & Thread-Block Mapping

- **Semantics by design**: Executes the **freeze-free original matrix T1** recurrence ($w^{\text{prev}}_{t,i} = W_{t-1,i}$ for $t > 0$ else $0$, $c^{\text{prev}}_{t,i} = C_{t-1,i}$ for $t > 0$ else $1$, same-period bilateral `fmax` cost). Results are comparable to production `t1_nav_flat_core` strictly for **throughput** on valid panels, never as suspension-freeze P&L.
- **NVRTC runtime compilation & hard-skip contract**: `GpuT1::new()` initializes device `0` via `CudaContext::new(0)` and runtime-compiles `KERNEL_SRC` via `cudarc::nvrtc::compile_ptx` using strict IEEE-754 FP64 defaults (**no `--use_fast_math`**). Every missing-driver, missing-device, missing-NVRTC, or shape failure returns a typed `GpuT1Error::{Driver, Compile, Shape}` — library code never panics, and `executor_matrix_screen_gpu.rs` prints the reason and exits cleanly on GPU-less hosts.
- **Thread-block mapping**:
  - **`t1_orig_day`**: Launches `grid_dim = (n_days, 1, 1)` (one thread block per trading day $t$) with `block_dim = (T1_BLOCK, 1, 1)` where `T1_BLOCK = 256`. Each thread loops across assets with stride `256` (`for (int i = threadIdx.x; i < n_assets; i += 256)`), accumulating into a thread-private FP64 `acc`, then executes a fixed-order binary-tree reduction in statically sized `__shared__ double partial[256]` (`s = 128, 64, 32, 16, 8, 4, 2, 1` with `__syncthreads()`). Thread `0` writes `ret[t] = partial[0]`. Host-side `compound_nav(ret)` computes `nav[0] = 1.0`, `nav[t + 1] = nav[t] * (1.0 + ret[t])`.
  - **`scale_f64`**: Launches `grid_dim = (ceil(cells / 256), 1, 1)` × `256` threads to rescale resident device weights `dst[i] = src[i] * factor` in place for multi-bin screening without per-bin H2D copies.

### 2.2 `// SAFETY:` Preconditions for the Two Audited CUDA Launches

Both `unsafe { builder.launch(cfg) }` calls (`run_day_kernel_w` and `scale_weights`) hold strictly under four verified preconditions:

1. **Checked index bounds before launch**: `check_shape` validates `n > 0`, `n_assets > 0`, exact `cells == n * n_assets` across all three device slices (`weights`, `closes`, `execs`), `n <= i32::MAX`, `n_assets <= i32::MAX`, and `cells <= i64::MAX`, ruling out signed `int`/`long` offset wraparound on the device.
2. **Exact 1:1 ABI argument layout**: Pushed kernel arguments match `KERNEL_SRC` signatures verbatim — `t1_orig_day`: `(const double*, const double*, const double*, double*, int, int, double, double)`; `scale_f64`: `(const double*, double*, double, long)`.
3. **Output buffer & shared-memory sizing**: `ret_dev` is allocated with exact length `n == grid_dim.x`, `out` is allocated with exact length `cells == n_i64`, and `block_dim.x == T1_BLOCK == 256` matches `__shared__ double partial[256]` exactly (zero out-of-bounds global or shared writes).
4. **Device buffer lifetimes**: All `CudaSlice<f64>` handles remain live across the asynchronous launch under `cudarc`'s stream event tracking until D2H copy (`clone_dtoh`) completes on the same stream.

### 2.3 CPU Parity Contract (`<= 1e-12` Relative)

Because `t1_orig_day` sums assets in a fixed **256-lane strided binary tree** while the CPU reference `cpu_serial_original` sums serially asset-ascending ($i = 0, \dots, N - 1$), floating-point reassociation produces $O(\epsilon_{\text{mach}} \log N)$ differences (registered deviation; bitwise parity is explicitly not claimed). Before any benchmark timing runs at both `4000 × 250` and `5000 × 7500` scales, `executor_matrix_screen_gpu.rs` gates:

$$\max_t \frac{|a_t - b_t|}{\max(|b_t|,\; 10^{-30})} \le 10^{-12}$$

on **both** `ret` and host-compounded `nav`.

---

## 3. Independent Pure-NumPy/Stdlib Reference Oracle Contract (`t1_backtest_oracle.py`)

Under ADR-015 Stage 3, `py-alfars/tests/oracles/t1_backtest_oracle.py` closes the independent verification gate for `alfars-executor` in `py-alfars/tests/test_human_oracles.py`, `py-alfars/tests/test_executor_core.py`, and CI (see [verification-and-oracles.md](../../../architecture/verification-and-oracles.md)).

### 3.1 Hard Independence & Zero-Optional-Dependency Rules

- **Permitted imports strictly**: `numpy` and Python standard library (`math`, `datetime`, `dataclasses`, `typing`, `collections`) only.
- **Strictly forbidden**: `scipy`, `pandas`, `vectorbt`, `cvxpy`, `clarabel`, `sklearn`, `lightgbm`, and any `alfars` runtime import — enforced hermetically in CI under the `sys.meta_path` optional-dependency import blocker.
- **Algorithmic independence**: Each oracle component uses a clean, independent reference implementation (explicit state-transition + vectorized NumPy masking for T1, standalone Python/NumPy settlement & bisection/exact active-set cash solver for NAV account, independent calendar-date statutory table for PIT fees/limits, and `collections.deque`-based tick book for MBO replay) rather than wrapping or mirroring Rust internals.

### 3.2 Reference Oracle Entrypoints

```mermaid
flowchart LR
    O1["1. oracle_t1_nav (Compound/Additive + Freeze Carry)"] --> G["test_human_oracles.py & test_executor_core.py (CI Gate)"]
    O2["2. oracle_simulate_nav_backtest (Continuous, Lot Floor/Nearest/GreedyTopup, Min-Comm, SqrtImpact, Signed)"] --> G
    O3["3. oracle_cn_ashare_pit_rates / oracle_cn_cb_pit_rates / oracle_limit_thresholds"] --> G
    O4["4. oracle_snapshot_sweep & oracle_lob_fifo_replay (Snapshot, FIFO MBO, Trimming, 2-Leg Roll & GreedyTopup)"] --> G
```

#### Component 1 — T+1 Matrix NAV & Suspension Freeze (`oracle_t1_nav`)
- Independently simulates `effective` weight carry, `last_close` baseline carry, freeze judgment `(dw != 0) & (~exec_ok)`, buy-in failure cash stay, closed & window-end unclosed `T1FreezeEvent` span records, participation-masked skips, fail-closed invalid-close errors, and vectorized per-day holding/trading/bilateral-cost return aggregation under both `NavMode::Compound` and `NavMode::Additive` (with optional `prev_weights`/`prev_closes`).
- Cross-checks both Rust `t1::{t1_nav, t1_nav_flat_core}` and Python `alfars.evaluate_t1_nav`.

#### Component 2 — Compounding NAV Account Settlement (`oracle_simulate_nav_backtest`)
- Independently implements:
  - Continuous long-only settlement for both `sell_before_buy=True` and `sell_before_buy=False`, cross-checking Rust's 16-iteration `(avail - S_fixed) / S_var` + smallest-order drop solver via an independent monotone active-set / bisection feasibility solver under `min_commission > 0` and `NavSlippageModel::{Flat, SqrtImpact}`;
  - Signed continuous and signed integer-lot settlement (`allow_short=True`, `contract_multipliers`, symmetric limit clamping, absorbing bankruptcy at `nav <= 0`);
  - Long-only integer-lot settlement across `Floor`, `Nearest` (**explicit half-away-from-zero** `math.copysign(math.floor(abs(r) + 0.5), r)` matching Rust `f64::round()`, never Python banker's `round()`), and `GreedyTopup` (post-sell 1-lot loop with exact telescoping marginal fee, `max_vals` cap, and ascending-index tie-break);
  - Multi-day replay (`RebalanceSchedule::{Daily, Sparse}`, `warmup_days`, `min_trade_delta`, `skip_rebalance`, `can_buy`/`can_sell`, two-sided `turnover`, `cost`, `cash_ratio`, `realized_weights`).
- Cross-checks Rust `nav_account` (`settle_continuous_rebalance`, `settle_continuous_rebalance_with_fees`, `settle_lot_rebalance_step`, `settle_lot_rebalance_step_with_fees`, `settle_signed_continuous_rebalance`, `settle_signed_lot_rebalance_step`, `run_nav_account_weights`, `run_nav_account_closed_loop`) and Python `alfars.simulate_nav_backtest`.

#### Component 3 — CN PIT Statutory Fees & Board Limit-Lock Tradability (`oracle_cn_ashare_pit_rates`, `oracle_cn_cb_pit_rates`, `oracle_limit_thresholds`)
- `oracle_cn_ashare_pit_rates` and `oracle_cn_cb_pit_rates` implement pure `datetime.date` lookup tables covering every statutory cutoff date (day-before and day-of probes at `2015-08-01`, `2022-04-29`, `2023-08-28` for `CnAsharePit`, plus `0.4 bps` symmetric for `CnCbPit`, plus `Constant`), verifying brokerage-only `compute_fill_cost` separation (confirming `min_commission` never swallows stamp duty, CSDC transfer, handling, or slippage).
- `oracle_limit_thresholds` implements an independent board-band classifier (`ashare_board_limit_thresholds` across Main `10%`, STAR `20%`, ChiNext pre-/post-`2020-08-24` `10%`/`20%`, BSE `30%`; `cn_cb_pit_limit_thresholds` pre-/post-`2022-08-01` none/`20%`), explicit `up_limit`/`down_limit` precedence (covering ST `5%` and IPO no-limit days), VWAP one-word `low`/`high` vs. Open/Close point-price limit-lock derivation (`evaluate_panel_tradability`), and the complete 6-variant `TradableState -> (can_buy, can_sell)` truth table (`tradable_state_can_buy`, `tradable_state_can_sell`).

#### Component 4 — Intraday Snapshot Sweep & FIFO MBO Replay (`oracle_snapshot_sweep`, `oracle_lob_fifo_replay`)
- `oracle_snapshot_sweep` independently implements multi-slice snapshot matching (`select_snapshot_indices` for `"open"`, `"close"`, `"vwap"` $\le 8$ slices), limit-up/down price gating (`PRICE_TOL = 1e-9`), unfilled slice carry, tail-first lot/cash trimming (`trim_fills_to_lot`, `trim_buy_fills_to_cash_and_lot`), and `compute_bps_breakdown` (`spread_bps + impact_bps == total_bps`).
- `oracle_lob_fifo_replay` implements an independent `collections.deque`-backed integer-tick (`round(p * 10_000)`) price-time FIFO order-book simulator covering `Add`, named/anonymous `Cancel`, `Modify` (queue preservation strictly on same-side, same-price qty decrease; priority loss on qty increase or price/side change), `Trade` (trade-through, ahead/behind named IDs, anonymous front-to-back `queue_ahead` drain), passive-first (`"vwap"`) vs. aggressive (`"open"`/`"close"`) injection, tail-first cash/lot trimming, 2-leg futures roll (both successful roll and fail-closed unclosed Leg 1 lock), post-sell `GreedyTopup`, and multi-day `run_intraday_replay` + bankruptcy floor.

### 3.3 Exact Verification Matrix & Acceptance Tolerances

| # | Oracle Entrypoint(s) | Target Rust / Python Entry Points | Required Test Scenarios | Acceptance Tolerances |
|---|---|---|---|---|
| **1** | **`oracle_t1_nav`** | `t1::{t1_nav, t1_nav_flat_core}`, `alfars.evaluate_t1_nav` | `Compound` & `Additive` modes; single- & multi-day NaN-exec freezes; buy-in failure cash stay; resume-day real-price gap; closed & unclosed window-end spans; participation-masked `NaN` skip; fail-closed invalid close; `prev_weights`/`prev_closes` continuation; sided fees/slippage | `ret`, `nav`: **`atol = 1e-12`, `rtol = 1e-12`**; **exact** `freeze_events` `(instrument, start, end, days)` equality |
| **2** | **`oracle_simulate_nav_backtest`** | `nav_account::{settle_continuous_rebalance, settle_continuous_rebalance_with_fees, settle_lot_rebalance_step, settle_lot_rebalance_step_with_fees, settle_signed_continuous_rebalance, settle_signed_lot_rebalance_step, run_nav_account_weights, run_nav_account_closed_loop}`, `alfars.simulate_nav_backtest` | Long-only continuous (`sell_before_buy` `True`/`False`); `min_commission` floor-binding + smallest-order drop; `SqrtImpact` + `adv_floor`; integer-lot `Floor`, `Nearest` (half-away-from-zero ties), `GreedyTopup` (telescoping marginal fee, `max_vals`, tie-break, anti-wash); signed `allow_short` + `contract_multipliers` + absorbing bankruptcy; `Sparse` schedule, `min_trade_delta`, `skip_rebalance`, limit-lockup | **Exact integer share parity (`0` off-by-1 lot mismatch)**; `nav`, `pnl`, `ret`, `turnover`, `cost`, `cash_ratio`, `realized_weights`: **`atol = 1e-10`** (**`1e-12`** on flat proportional cases); equity conservation **`<= 1e-10`**; long-only `new_cash >= -1e-12` |
| **3** | **`oracle_cn_ashare_pit_rates`, `oracle_cn_cb_pit_rates`, `oracle_limit_thresholds`** | `cost::{FeeSchedule, cn_ashare_pit_statutory_rates, resolve_commission_and_extra_rates, resolve_daily_costs, compute_fill_cost}`, `tradability::{LimitRule, TradableState, tradable_state_can_buy, tradable_state_can_sell, resolve_effective_limit_rule, ashare_board_limit_thresholds, cn_cb_pit_limit_thresholds, evaluate_panel_tradability}`, `nav_account::resolve_limit_rule_for_schedule` | All 4 CN A-share regime cutoffs (`2015-08-01`, `2022-04-29`, `2023-08-28`, day-before & day-of); `CnCbPit` (`0.4 bps`); brokerage-only `min_commission` isolation; Main/STAR/ChiNext (`2020-08-24` boundary)/BSE/CB (`2022-08-01` boundary) bands; explicit `up_limit`/`down_limit` precedence (ST `5%`); VWAP one-word vs. Open/Close limits; all 6 `TradableState` $\to$ `(can_buy, can_sell)` mappings | Statutory rates & `compute_fill_cost`: **`atol = 1e-15`** (`1e-12` on large notionals); **exact** `(up_th, dn_th)`, `TradableState`, and `(can_buy, can_sell)` equality |
| **4** | **`oracle_snapshot_sweep`, `oracle_lob_fifo_replay`** | `intraday::{IntradayMatchIndex::{from_snapshot_sessions, from_mbo_sessions}, execute_intraday_rebalance_step_with_options, run_intraday_replay, merge_attribution}` | Snapshot `"open"`/`"close"`/`"vwap"` ($\le 8$ slices) + limit-up/down gating + carry; MBO `Add`/`Cancel`/`Modify` (qty-decrease priority keep vs. qty-increase/reprice priority loss)/`Trade` (trade-through, ahead/behind IDs, anonymous `queue_ahead` drain); passive-first vs. aggressive injection; `trim_fills_to_lot` & `trim_buy_fills_to_cash_and_lot` with `min_commission`; `spread + impact == total` bps; 2-leg futures roll (complete & fail-closed unclosed); post-sell `GreedyTopup`; replay bankruptcy | **Exact integer lot `filled_qty` parity (`0` mismatch)**; `filled_notional`, `new_cash`, `nav`, `realized_weights`: **`atol = 1e-10`**; `spread_bps`, `impact_bps`, `total_bps`: **`atol = 1e-9`**; **exact** order status counts and `held_contract` equality |
