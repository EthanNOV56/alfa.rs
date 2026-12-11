# `alfars-executor` T+1 Matrix NAV, Statutory Costs, Limit-Lock Tradability & Account Settlement

> Layer: **L2 Pure-Compute Execution Simulation, Settlement & Matching Plane (`alfars-executor`, Depth 3 Allocation Pipeline)** · Governing ADR: [ADR-015](../../../decisions/ADR-015-l2-pure-compute-execution-simulation-plane-decomposition.md) · Architecture: [alfars-executor.md](../../../architecture/modules/l2/alfars-executor.md)

This document specifies the mathematical recurrences, data structures, numerical solvers, invariants, and complexity bounds for the daily-frequency execution and accounting core of `alfars-executor`: (1) the date-serial T+1 matrix NAV and suspension-freeze kernel (`t1`: `NavMode`, `T1Nav`, `T1FreezeEvent`, `t1_nav`, panic-free `t1_nav_flat_core`) together with the memory-bandwidth analysis explaining why single-pass date-serial execution beats 2D SIMD plane materialization by 2.4×–3.3×; (2) point-in-time CN statutory fee schedules (`cost`: `FeeSchedule`, `CommissionAndExtraRates`, `NavSlippageModel`, `NavFeeParams`, `compute_fill_cost`, `T1CostDecl` / `MatrixCostDecl`) and pure-leaf board limit-lock tradability derivation (`tradability`: L0b-promoted `TradableState`, `LimitRule`, `PanelExecutionPriceKind`, `PanelTradabilityInput`, `tradable_state_can_buy`, `tradable_state_can_sell`, `decode_tradable_state_u8`, `resolve_effective_limit_rule`, `bar_availability_states`, `evaluate_panel_tradability`, backed by private internal helpers `ashare_board_limit_thresholds` & `cn_cb_pit_limit_thresholds`); (3) the unified compounding continuous and integer-lot NAV account settlement engine (`nav_account`: `NavAccountConfig.sell_before_buy`, `resolve_limit_rule_for_schedule`, `settle_continuous_rebalance`, `settle_continuous_rebalance_with_fees`, `settle_lot_rebalance_step`, `settle_lot_rebalance_step_with_fees`, `settle_signed_continuous_rebalance`, `settle_signed_lot_rebalance_step`, exact 16-iteration min-commission solver, `SqrtImpact`, `Floor`/`Nearest`/`GreedyTopup`, signed `allow_short`, `contract_multipliers`, `skip_rebalance`, and bankruptcy absorption, replacing ~714 duplicated production LOC in `alfars-lab`); and (4) T+1 lot account accounting and three-tier snapshot projection (`account`: `Account`, `Account::apply(&mut self, fills: &[Fill], at: Timestamp)`, `to_tiered_snapshot`, FIFO lot unlock/consumption). Companion intraday snapshot & FIFO MBO `LimitOrderBook` matching, optional CUDA `gpu_t1`, and the independent pure-NumPy oracle contract live in [intraday-lob-matching-and-oracle.md](intraday-lob-matching-and-oracle.md).

---

## 1. Date-Serial T+1 Matrix NAV & Suspension-Freeze Kernel (`t1`)

Core module `t1` (`t1 -> {error, cost}`) isolates the stateless/suspension-freeze matrix screening kernel previously embedded in `research.rs` (`t1_nav` and `t1_nav_flat`), exposing a clean panic-free flat entrypoint `t1_nav_flat_core -> Result<T1Nav, ExecError>` that retires `#[doc(hidden)] t1_nav_flat_bench` and its production `.expect()`.

### 1.1 Exact Two-Leg Recurrence & Bilateral Cost Model (`t1_nav`, `t1_nav_flat_core`)

Given a row-major panel of $T$ trading days and $N$ assets — target weights $W \in \mathbb{R}^{T \times N}$, valuation closes $C \in \mathbb{R}^{T \times N}$, execution prices $E \in \mathbb{R}^{T \times N}$ (e.g. VWAP or open), optional slice-continuation slices `prev_weights: Option<&[f64]>` and `prev_closes: Option<&[f64]>`, initial `capital`, `NavMode`, and bilateral cost rates `T1CostDecl`:

$$r_{\text{buy}} = \text{buy\_fee} + \text{buy\_slippage}, \qquad r_{\text{sell}} = \text{sell\_fee} + \text{sell\_slippage}$$

(with `T1CostDecl::defaults()` / `FactorCostProfile::AlphaBaseline` set to `buy_fee = 0.0005`, `sell_fee = 0.0015`, `buy_slippage = 0.001`, `sell_slippage = 0.001`):

1. **Per-asset state carried across days ($O(N)$ working state)**:
   - Effective achieved weight $w^{\text{eff}}_i$ (initialized from `prev_weights[i]` or `0.0`);
   - Last valid valuation close $c^{\text{last}}_i \in \text{Option}\langle \mathbb{R}_{>0} \rangle$ (initialized from finite positive `prev_closes[i]` or `None`);
   - Active freeze start day $s^{\text{freeze}}_i \in \text{Option}\langle \mathbb{N} \rangle$ (initialized to `None`).

2. **Per-cell transition on day $t \in \{0, \dots, T - 1\}$ in strict asset-ascending order $i = 0, \dots, N - 1$**:
   Let $\Delta w_{t,i} = W_{t,i} - w^{\text{eff}}_i$, $\text{exec\_ok} = \text{is\_finite}(E_{t,i}) \wedge (E_{t,i} > 0)$, and $\text{close\_ok} = \text{is\_finite}(C_{t,i}) \wedge (C_{t,i} > 0)$.

   - **Case A — Suspension freeze (`dw != 0.0 && !exec_ok`)**:
     A trade is required, but the execution price is unavailable (missing / masked `NaN`, non-finite, or $\le 0$). Force $\Delta w := 0$:
     - Zero trading return, zero transaction cost, zero holding return (nothing is fabricated; position stays valued at its last valid close);
     - $w^{\text{eff}}_i$ and $c^{\text{last}}_i$ remain **unchanged**;
     - If $s^{\text{freeze}}_i = \text{None}$, record $s^{\text{freeze}}_i \leftarrow \text{Some}(t)$.
     - *Buy-in failure boundary*: When $w^{\text{eff}}_i = 0$ and $W_{t,i} > 0$ on a suspended day, the instrument stays at $w^{\text{eff}}_i = 0$ and the shortfall remains in uninvested cash ($0$ return, $0$ cost).
   - **Case B — Non-frozen cell (`dw == 0.0 || exec_ok`)**:
     - If $s^{\text{freeze}}_i = \text{Some}(t_0)$, close the maximal freeze span by emitting `T1FreezeEvent { instrument: i, start: t_0, end: Some(t - 1), days: t - t_0 }` and resetting $s^{\text{freeze}}_i \leftarrow \text{None}$. Day $t = \text{end} + 1$ is the resume day.
     - *Participation-masked skip*: If $w^{\text{eff}}_i = 0$ and $\Delta w_{t,i} = 0$, the cell contributes $0.0$ and does not require a valid close (mask-`NaN` cells pass untouched).
     - *Holding leg* (when $w^{\text{eff}}_i \ne 0$):
       - Fail closed with `Err(ExecError::Internal)` if $\neg\text{close\_ok}$;
       - If $c^{\text{last}}_i = \text{Some}(c_{\text{denom}})$, accumulate:
         $$r_t \mathrel{+}= w^{\text{eff}}_i \cdot \left(\frac{C_{t,i}}{c_{\text{denom}}} - 1\right)$$
         On the first resume day after a multi-day suspension, $c_{\text{denom}}$ is the last real pre-suspension close, so the entire suspension price gap is realized strictly from observed market prices.
     - *Trading leg & same-period bilateral cost* (when $\Delta w_{t,i} \ne 0$):
       - Fail closed with `Err(ExecError::Internal)` if $\neg\text{close\_ok}$;
       - Accumulate trading mark-to-close return and bilateral cost in the same period:
         $$r_t \mathrel{+}= \Delta w_{t,i} \cdot \left(\frac{C_{t,i}}{E_{t,i}} - 1\right) - \Big(\max(\Delta w_{t,i}, 0) \cdot r_{\text{buy}} + \max(-\Delta w_{t,i}, 0) \cdot r_{\text{sell}}\Big)$$
     - *State commit*: If $\text{close\_ok}$, set $c^{\text{last}}_i \leftarrow \text{Some}(C_{t,i})$; set $w^{\text{eff}}_i \leftarrow W_{t,i}$.

3. **Unclosed window-end freezes**: After day $T - 1$, for each $i = 0, \dots, N - 1$ with $s^{\text{freeze}}_i = \text{Some}(t_0)$, emit `T1FreezeEvent { instrument: i, start: t_0, end: None, days: T - t_0 }`.

4. **NAV synthesis (`NavMode`, length $T + 1$ with $\text{nav}[0] = \text{capital}$)**:
   $$\text{nav}[t + 1] = \begin{cases} \text{nav}[t] \cdot (1 + r_t) & \text{if } \texttt{NavMode::Compound} \\ \text{capital} \cdot \left(1 + \sum_{s=0}^{t} r_s\right) & \text{if } \texttt{NavMode::Additive} \end{cases}$$

   > **Slice-of-slices `t1_nav` vs. flat `t1_nav_flat_core`**: `t1_nav` implements the exact same two-leg recurrence and `NavMode` dispatch on fully valid `Vec<Vec<f64>>` panels without freeze-span tracking (skipping `holding == 0.0 && dw == 0.0`). On panels with no missing execution prices, `t1_nav` and `t1_nav_flat_core` agree bit-for-bit. Reported T1 weight turnover (`compute_report` / `compute_report_flat`) is **single-sided average daily turnover** $\frac{1}{2T}\sum_{t=0}^{T-1}\sum_{i=0}^{N-1} |W_{t,i} - W_{t-1,i}|$ (with $W_{-1,i} \equiv 0$), whereas stateful `nav_account` reports **two-sided notional turnover** $\text{traded\_notional}_t / \text{prev\_nav}_t$.

### 1.2 Complexity & Memory-Bandwidth Rejection of 2D SIMD Plane Materialization

```mermaid
flowchart LR
    subgraph SERIAL["Production: Date-Serial Scalar t1_nav_flat_core (~51.2 ms · 1.0x)"]
        direction LR
        S1["Stream W[t,*], C[t,*], E[t,*] Once"] --> S2["L1/L2-Resident O(N) State (~128 KB for N=4000)"]
        S2 --> S3["Single-Pass Freeze + Return + Cost Accumulation"]
    end
    subgraph PLANE["Rejected: 2D Plane SIMD v2 (~121.5 ms · 2.4x slower)"]
        direction LR
        P1["Phase A: Materialize 2x T*N f64 State Planes (16 MB Write)"] --> P2["Phase B: Re-Read 5x T*N Planes + Bitmask Chunks (SIMD divpd/mulpd)"]
        P2 --> P3["Serial Asset-Ascending Reduction + Mask Scan"]
    end
```

- **Complexity of `t1_nav_flat_core`**: $O(T \cdot N)$ time, **$O(N)$ auxiliary working memory** (`effective`, `last_close`, `freeze_start`), $O(T + |\text{freeze\_events}|)$ output memory.
- **Measured single-core benchmark record** (`crates/alfars/benches/executor_matrix_screen.rs`, 4,000 assets × 250 days × 10 weight-bin variants = 10 × 1.0M-cell kernel calls, dense long weights + 1% staggered 10-day NaN-exec suspension spans, 100 Criterion samples on single-threaded Intel Core Ultra 9 285H):

| Implementation | Wall Time (10 Bins × 1.0M Cells) | Relative Speed | Memory Traffic Profile |
|---|---|---|---|
| **Date-serial scalar `t1_nav_flat_core` (production)** | **`~51.2 ms`** | **`1.0×` (fastest)** | 1 streaming read pass over $W, C, E$; $O(N)$ state (~128 KB) stays L1/L2-resident |
| NumPy 2.4.3 fused preallocated (`out=` buffers) | `~89.8 ms` | `1.75×` slower | ~8 intermediate full-plane passes |
| Rejected 2D Plane SIMD v2 (day-major Phase A + 4-lane bitmask gating) | `~121.5 ms` | **`2.4×` slower** | Writes + re-reads $2 \times T \times N$ `f64` state planes (`16 MB` round-trip) + bitsets + per-chunk copies |
| Rejected 2D Plane SIMD v1 (column-major Phase A) | `~170.6 ms` | **`3.3×` slower** | Same plane traffic plus 32 KB non-unit column stride per step in Phase A |
| NumPy 2.4.3 naive op-by-op | `~175.5 ms` | `3.4×` slower | Unfused temporary array allocations per operator |

- **Why date-serial scalar wins despite verified SIMD vectorization**: Disassembly (`objdump`) confirmed packed SSE2/AVX `divpd`/`mulpd`/`maxpd` instructions engaged in Plane SIMD v2, yet it remained 2.4× slower. The T1 kernel is **memory-bandwidth-bound, not FP-bound**: the per-cell arithmetic (two `f64` divisions and four FMA/add/max ops) has far lower latency than writing and re-reading 16 MB of materialized `effective` and `last_close` planes across L3/DRAM. Furthermore, on realistic sparse layered factor matrices ($\approx 1/B$ non-zero entries per bin), the serial kernel's early-continue skips inactive cells with zero FP work. Future multi-bin throughput gains belong to (a) fusing $B$ weight matrices over a single shared stream of $C, E$ rows ($\div\sim 4$ bandwidth) or (b) factor-level parallelism across independent screens.
- **Correction of stale user-guide claim**: Earlier text in [`docs/user-guide/execution-and-backtest.md`](../../../../user-guide/execution-and-backtest.md) misattributed `crates/alfars/benches/executor_matrix_screen.rs` to the **T2** kernel and claimed "cash conservation" caused the 2.4×–3.3× slowdown. In fact, `executor_matrix_screen.rs` benchmarks the **T1** matrix kernel (`t1_nav_flat_core`), which has no cash state at all; the 2.4×–3.3× slowdown is strictly due to 2D state-plane materialization memory traffic (`effective` + `last_close`).

---

## 2. CN PIT Statutory Cost Schedules (`cost`) & Board Limit-Lock Tradability (`tradability`)

Under ADR-015 Stage 2, duplicated fee schedules and limit-lock evaluators in `alfars-lab/src/{t2_weights.rs, pipeline_runner.rs}` (~250+ prod LOC) converge onto `alfars-executor::cost` (`cost -> error`) and pure-leaf `alfars-executor::tradability` (`0` internal deps; strictly orthogonal `tradability ⊥ cost`). To eliminate the duplicate `TradableState` in L1 `alfars-data/src/legacy/execution/account_market.rs` without introducing an illegal L1 $\to$ L2 dependency, `TradableState` is promoted to clean L0b `alfars_contracts::trading::exec::TradableState` and re-exported verbatim by `alfars_executor::tradability`.

### 2.1 Point-in-Time CN Statutory Fee Schedules (`cost::FeeSchedule`)

`FeeSchedule` exposes three variants (`Constant`, `CnAsharePit`, `CnCbPit`) with canonical resolvers `cn_ashare_pit_statutory_rates`, `cn_ashare_pit_cost_sided`, `cn_ashare_pit_cost`, `cn_cb_pit_cost_sided`, `cn_cb_pit_cost`, `resolve_commission_and_extra_rates`, and `resolve_daily_costs`:

#### Historical CN A-Share Statutory Rate Regimes (`FeeSchedule::CnAsharePit`)

Let `ymd = year * 10_000 + month * 100 + day` for civil `Date`:

| Effective Civil Date Regime | Exchange Handling + CSRC Reg (Both Sides) | CSDC Transfer Fee (Both Sides) | Stamp Duty (Sell Only) | Total Buy Statutory Rate | Total Sell Statutory Rate |
|---|---|---|---|---|---|
| `ymd < 20150801` | `0.696 + 0.200 = 0.896 bps` (`0.0000896`) | `0.20 bps` (`0.00002`) | `10.0 bps` (`0.0010`) | `1.096 bps` (`0.0001096`) | `11.096 bps` (`0.0011096`) |
| `20150801 <= ymd < 20220429` | `0.487 + 0.200 = 0.687 bps` (`0.0000687`) | `0.20 bps` (`0.00002`) | `10.0 bps` (`0.0010`) | `0.887 bps` (`0.0000887`) | `10.887 bps` (`0.0010887`) |
| `20220429 <= ymd < 20230828` | `0.487 + 0.200 = 0.687 bps` (`0.0000687`) | `0.10 bps` (`0.00001`) | `10.0 bps` (`0.0010`) | `0.787 bps` (`0.0000787`) | `10.787 bps` (`0.0010787`) |
| `ymd >= 20230828` *(MOF/STA 2023 No. 39)* | `0.341 + 0.200 = 0.541 bps` (`0.0000541`) | `0.10 bps` (`0.00001`) | `5.0 bps` (`0.0005`) | `0.641 bps` (`0.0000641`) | `5.641 bps` (`0.0005641`) |

#### Historical CN Convertible Bond Statutory Rates (`FeeSchedule::CnCbPit`)

- **Stamp duty**: `0.0` (exempt);
- **CSDC transfer fee**: `0.0` (exempt);
- **Exchange handling + CSRC regulatory**: `0.4 bps` (`0.00004`) symmetric on both buy and sell sides across all dates.

#### Brokerage-Only Minimum Commission Floor (`compute_fill_cost`, `CommissionAndExtraRates`)

Brokerage minimum commissions (e.g., ¥5 per ticket on CN A-shares) apply **strictly to the brokerage commission leg** and must never absorb statutory stamp duty, transfer fees, exchange handling fees, or market-impact slippage. For any fill with finite `notional > 0`:

$$\operatorname{compute\_fill\_cost}(V, r_{\text{comm}}, r_{\text{extra}}, F_{\min}) = \max\!\big(V \cdot r_{\text{comm}},\; \max(F_{\min}, 0)\big) + V \cdot r_{\text{extra}}$$

and `0.0` whenever `!notional.is_finite() || notional <= 0.0` (non-finite or non-positive `min_commission` clamps to `0.0`).

`resolve_commission_and_extra_rates(date, base, schedule, buy_override, sell_override)` splits each side cleanly:
- Without override: `comm_rate = base_fee.max(0.0)`, `extra_rate = statutory_rate + base_slippage.max(0.0)`;
- With explicit brokerage override `Some(c)`: `comm_rate = c.max(0.0)`, `extra_rate = (base_fee + statutory_rate + base_slippage - comm_rate).max(0.0)`.

### 2.2 Board Limit-Lock Rules & Panel Tradability (`tradability`, Pure Leaf `tradability ⊥ cost`)

`tradability` maintains zero internal crate dependencies (`tradability ⊥ cost`) by exposing pure leaf types and evaluators: `TradableState` (re-exported from L0b `alfars_contracts::trading::exec::TradableState`), `LimitRule`, `PanelExecutionPriceKind::{Open, Close, Vwap}`, `PanelTradabilityInput`, `tradable_state_can_buy`, `tradable_state_can_sell`, `decode_tradable_state_u8`, `resolve_effective_limit_rule`, `bar_availability_states`, and `evaluate_panel_tradability` (backed by module-private helpers `ashare_board_limit_thresholds` and `cn_cb_pit_limit_thresholds`).

#### Effective Limit-Rule Resolution (`tradability::resolve_effective_limit_rule` & `nav_account::resolve_limit_rule_for_schedule`)

`LimitRule` has five variants: `Auto` (default), `ColumnsOnly`, `CnCbPit`, `CnAsharePit`, and `None`.
- Inside the 0-dep leaf `tradability`, `resolve_effective_limit_rule(rule: LimitRule, auto_default: LimitRule) -> LimitRule` returns `auto_default` when `rule == LimitRule::Auto` and passes every explicit variant through unchanged.
- Downstream in `nav_account` (which depends on both `cost` and `tradability`), `nav_account::resolve_limit_rule_for_schedule(rule: LimitRule, schedule: FeeSchedule) -> LimitRule` bridges `FeeSchedule` to `auto_default` without coupling `tradability` to `cost`:
  - `FeeSchedule::CnCbPit` $\to$ `LimitRule::CnCbPit`;
  - `FeeSchedule::CnAsharePit` $\to$ `LimitRule::CnAsharePit`;
  - `FeeSchedule::Constant` $\to$ `LimitRule::ColumnsOnly`.

#### Board & Convertible-Bond Limit-Band Thresholds (Private Helpers `ashare_board_limit_thresholds`, `cn_cb_pit_limit_thresholds`)

Given a ticker symbol `symbol` (stripping any exchange suffix via `code = symbol.split('.').next().unwrap_or(symbol)`) and civil date `ymd`:

| Board / Asset Class | Code Prefix & Date Regime | Limit Band | `(up_th, dn_th)` Threshold Pair |
|---|---|---|---|
| **STAR Market (SSE Sci-Tech)** | `688*`, `689*` (all dates) | $\pm 20\%$ | `(1.198, 0.802)` |
| **ChiNext (SZSE Growth) — Post-Reform** | `300*`, `301*` with `ymd >= 20200824` | $\pm 20\%$ | `(1.198, 0.802)` |
| **Beijing Stock Exchange (BSE / NEEQ)** | `8*`, `4*`, `920*` (all dates) | $\pm 30\%$ | `(1.298, 0.702)` |
| **Main Board & Pre-Reform ChiNext** | All other A-share prefixes (`000*`, `001*`, `002*`, `003*`, `600*`, `601*`, `603*`, `605*`, and `300*`/`301*` with `ymd < 20200824`) | $\pm 10\%$ | `(1.098, 0.902)` |
| **CN Convertible Bonds (`cn_cb_pit_limit_thresholds`)** | `ymd >= 20220801` (SSE/SZSE CB limit reform) | $\pm 20\%$ | `Some((1.198, 0.802))` *(`None` for `ymd < 20220801`)* |
| **ST / \*ST Stocks ($\pm 5\%$) & IPO No-Limit Days** | Determined dynamically by PIT exchange `up_limit` / `down_limit` columns | $\pm 5\%$ / unconstrained | **Explicit column precedence** (`raw_px >= up_limit - 1e-6`, `raw_px <= down_limit + 1e-6`) |

> **ST / \*ST precedence & $0.2\%$ tick tolerance**: Because ST status (`ST` / `*ST`, $\pm 5\%$ Main Board band) and first-5-day IPO no-limit rules change over time for the same 6-digit code, static prefix thresholds cannot encode them without name-history metadata. Consequently, `evaluate_panel_tradability` always checks explicit exchange `up_limit` / `down_limit` columns **first** (within `1e-6` tolerance) before invoking `ashare_board_limit_thresholds` / `cn_cb_pit_limit_thresholds` as a PIT fallback. The $0.2\%$ inward margin (`1.098` vs `1.100`, `1.198` vs `1.200`, `1.298` vs `1.300`) accounts for Chinese fen-cent price rounding on low-priced stocks where the legal limit price rounds down slightly below exact $1.10 \times \text{prev\_close}$.

#### Panel Tradability Priority Cascade (`evaluate_panel_tradability`, `bar_availability_states`, `decode_tradable_state_u8`)

`bar_availability_states` constructs paper-mode availability states from price validity alone (`Normal` iff close and execution prices are finite positive, else `Suspended`), while `decode_tradable_state_u8` decodes compact 1-byte cached state planes (`0..=5`) fail-closed. For full exchange-rule panels (`PanelTradabilityInput` with `PanelExecutionPriceKind::{Open, Close, Vwap}`), `evaluate_panel_tradability` executes the priority cascade per cell `(t, i)` (unifying `t2_weights.rs:1719–1817` and `pipeline_runner.rs:5142–5227`):

1. **Price validity**: If `!(close.is_finite() && close > 0.0)` or `!(exec_px.is_finite() && exec_px > 0.0)` $\implies$ `TradableState::Suspended`.
2. **Volume / suspension / tradable flags**: If `volume` is present and `!(vol.is_finite() && vol > 0.0)`, OR `is_suspended` is present, finite, and `!= 0.0`, OR `tradable` is present, finite, and `== 0.0` $\implies$ `TradableState::Suspended`.
3. **Rule bypass**: If `eff_limit_rule == LimitRule::None` $\implies$ `TradableState::Normal`.
4. **Explicit limit columns**: If `raw_exec_px` is finite positive:
   - `up_limit` finite positive and `raw_exec_px >= up_limit - 1e-6` $\implies$ `TradableState::LimitUp`;
   - `down_limit` finite positive and `raw_exec_px <= down_limit + 1e-6` $\implies$ `TradableState::LimitDown`.
5. **PIT threshold fallback** (when `eff_limit_rule` is `CnAsharePit` or `CnCbPit` and `prev_close` is finite positive):
   - **`PanelExecutionPriceKind::Vwap` (one-word limit-lock rule)**: `LimitUp` iff intraday `low >= prev_close * up_th` (stock stayed locked at limit-up all session); `LimitDown` iff intraday `high <= prev_close * dn_th` (locked at limit-down all session). When `low`/`high` columns are unavailable on a panel row, callers specify whether missing extremes abstain (`t2_weights` strict column check) or fall back to `raw_exec_px` (`pipeline_runner` fallback).
   - **`PanelExecutionPriceKind::Open | Close` (point-price rule)**: `LimitUp` iff `raw_exec_px >= prev_close * up_th`; `LimitDown` iff `raw_exec_px <= prev_close * dn_th`.
6. **Default**: `TradableState::Normal`.

#### Canonical `TradableState` $\to$ `(can_buy, can_sell)` Truth Table (`tradable_state_can_buy`, `tradable_state_can_sell`)

Let `has_exec = exec_px.is_finite() && exec_px > 0.0`. `tradable_state_can_buy(state, exec_px)` and `tradable_state_can_sell(state, exec_px)` map all six L0b `TradableState` variants deterministically as follows:

| `TradableState` | `can_buy` | `can_sell` | Execution Semantics |
|---|---|---|---|
| `Normal` | `has_exec` | `has_exec` | Full two-way execution permitted |
| `LimitUp` | **`false`** | `has_exec` | Buy-side locked out; existing longs may still liquidate |
| `LimitDown` | `has_exec` | **`false`** | Sell-side locked out; opportunistic buys/short-covers permitted |
| `Suspended` | **`false`** | **`false`** | Zero trade; held positions carry at last valid valuation close |
| `Delisted` | **`false`** | **`false`** | Terminal untradable state (fail-closed in strict T2; untradable in NAV) |
| `OutsideParticipation` | **`false`** | **`false`** | Excluded from active universe participation mask |

**Complexity**: $O(1)$ per cell; $O(T \cdot N)$ single streaming pass for full panel tradability derivation with $O(T \cdot N)$ compact 1-byte/enum state output.

---

## 3. Compounding NAV Account Settlement (`nav_account`)

Core module `nav_account` (`nav_account -> {error, cost, tradability}` + Depth-2 `alfars-portfolio`) is the workspace's sole authoritative daily compounding NAV settlement engine, vertically absorbing and replacing all ~714 duplicated production LOC in `alfars-lab/src/pipeline_runner.rs:2928–3641`. It exposes six unified single-step settlement primitives — `settle_continuous_rebalance`, `settle_continuous_rebalance_with_fees`, `settle_lot_rebalance_step`, `settle_lot_rebalance_step_with_fees`, `settle_signed_continuous_rebalance`, and `settle_signed_lot_rebalance_step` — alongside `NavAccountConfig` (adding `sell_before_buy: bool`, default `true`), `resolve_limit_rule_for_schedule`, `run_nav_account_weights`, and `run_nav_account_closed_loop`. Valuation, weight deadzone filtering, signed target rounding, and cap headroom delegate strictly upstream to Depth-2 `alfars-portfolio::{mark_to_market_into, apply_weight_deadzone_into, round_target_shares, max_lots_for_cap, LotRoundingPolicy}` (see [blending-valuation-and-deadzone.md](../alfars-portfolio/blending-valuation-and-deadzone.md) and [rounding-planning-and-oracle.md](../alfars-portfolio/rounding-planning-and-oracle.md)).

### 3.1 Square-Root Market-Impact Slippage (`NavSlippageModel`) & `NavFeeParams`

Given base rate $r_{\text{base}}$, trade notional $V$, optional asset ADV, and `NavSlippageModel`:

$$r_{\text{eff}}(r_{\text{base}}, V, \text{ADV}) = \begin{cases} r_{\text{base}} & \text{if } \texttt{Flat} \vee V \le 0 \vee \text{impact\_bps} \le 0 \\ r_{\text{base}} + \text{impact\_bps} \cdot 10^{-4} \cdot \sqrt{\operatorname{clamp}\!\left(\dfrac{V}{D_{\text{adv}}},\; 0,\; 1\right)} & \text{if } \texttt{SqrtImpact \{ impact\_bps, adv\_floor \}} \end{cases}$$

where $D_{\text{adv}} = \max(\text{ADV}_{\text{valid}},\; \max(\text{adv\_floor}, 10^{-12}))$ and $\text{ADV}_{\text{valid}}$ uses `adv` if provided, finite, and $> 0.0$, else `adv_floor`.

`NavFeeParams` computes fill cost $f(V, \text{is\_buy}, \text{ADV})$ uniformly across continuous and lot paths:
- If `min_commission <= 0.0`: $f = V \cdot r_{\text{eff}}(r_{\text{base}}, V, \text{ADV})$;
- If `min_commission > 0.0`: $r_{\text{impact}} = r_{\text{eff}}(0.0, V, \text{ADV})$ and $f = \operatorname{compute\_fill\_cost}(V, r_{\text{comm}}, r_{\text{extra\_base}} + r_{\text{impact}}, F_{\min})$.

### 3.2 Continuous Long-Only Settlement (`settle_continuous_rebalance`, `settle_continuous_rebalance_with_fees`, `NavAccountConfig.sell_before_buy`) & Exact 16-Iteration Min-Commission Solver

Given current values $v^{\text{old}}_i \ge 0$, target values $v^{\text{tgt}}_i$, tradability masks `can_buy` / `can_sell`, starting cash $C$, `NavFeeParams`, optional `adv_row`, and `sell_before_buy: bool` (default `true` on `NavAccountConfig`):

1. **Limit-lock target clamping**: For each asset $i \in \{0, \dots, N - 1\}$:
   $$v^{\text{cl}}_i = \max(v^{\text{tgt}}_i, 0), \qquad \text{if } \neg\text{can\_buy}_i: v^{\text{cl}}_i \leftarrow \min(v^{\text{cl}}_i, v^{\text{old}}_i), \qquad \text{if } \neg\text{can\_sell}_i: v^{\text{cl}}_i \leftarrow \max(v^{\text{cl}}_i, v^{\text{old}}_i)$$

2. **Phase ordering (`sell_before_buy`)**:
   - **`sell_before_buy == true` (default)**: Sells execute first, yielding $s_i = \max(v^{\text{old}}_i - v^{\text{cl}}_i, 0)$ and recycling net sell proceeds into buy budget $C_{\text{avail}} = C + \sum_i (s_i - f_{\text{sell}}(s_i))$. Buys execute in Phase 2 against $C_{\text{avail}}$.
   - **`sell_before_buy == false` (pre-funded buys, absorbing `settle_continuous_buy_then_sell`)**: Buys execute first strictly against pre-existing cash $C_{\text{avail}} = C$, leaving $C_{\text{mid}} = \max(C - \sum_i b_i - \sum_i f_{\text{buy}}(b_i), 0)$; sells execute second and credit $C_{\text{new}} = C_{\text{mid}} + \sum_i (s_i - f_{\text{sell}}(s_i))$.

3. **Buy-phase cash-conservation solver**:
   Let raw buy intents be $b_i = \max(v^{\text{cl}}_i - v^{\text{old}}_i, 0)$.

   - **Proportional fast path (`min_commission <= 0.0`)**:
     Compute $r_i = r_{\text{eff}}(r_{\text{buy}}, b_i, \text{ADV}_i)$ and $N_1 = \sum_i b_i (1 + r_i)$. If $N_1 > C_{\text{avail}}$ and $N_1 > 10^{-12}$, scale $b_i \leftarrow b_i \cdot \max(C_{\text{avail}} / N_1, 0)$. Under `SqrtImpact`, recompute $r_i$ at scaled notionals (monotonicity ensures $r_i$ cannot increase, and a defensive second check rescales by $\max(C_{\text{avail}} / N_2, 0)$ if $N_2 > C_{\text{avail}}$).

   - **Exact 16-iteration fixed-vs-variable min-commission solver (`min_commission > 0.0`)**:
     If $C_{\text{avail}} \le 0$, zero all $b_i$. Otherwise run up to `16` fixed-point iterations:
     1. Partition active orders ($b_i > 10^{-12}$) into **floor-binding** $\mathcal{F} = \{i : b_i r_{\text{comm}} < F_{\min}\}$ and **proportional** $\mathcal{P} = \{i : b_i r_{\text{comm}} \ge F_{\min}\}$:
        $$S_{\text{need}} = \sum_{i \in \mathcal{F} \cup \mathcal{P}} \big(b_i + f_{\text{buy}}(b_i)\big), \qquad S_{\text{fixed}} = |\mathcal{F}| \cdot F_{\min}$$
        $$S_{\text{var}} = \sum_{i \in \mathcal{F}} b_i \big(1 + r_{\text{extra\_base}} + r_{\text{impact}}(b_i)\big) + \sum_{i \in \mathcal{P}} \big(b_i + f_{\text{buy}}(b_i)\big)$$
     2. **Convergence**: Stop immediately if $S_{\text{need}} \le C_{\text{avail}} + 10^{-10}$.
     3. **Infeasibility pruning (smallest-order drop)**: If $C_{\text{avail}} \le S_{\text{fixed}}$ or $S_{\text{var}} \le 10^{-12}$ (available cash cannot even cover the fixed minimum-commission floors of the active buy set), find the smallest active order $i^* = \arg\min_{i:\; b_i > 10^{-12}} b_i$ (using total IEEE-754 order `f64::total_cmp`), set $b_{i^*} \leftarrow 0.0$, and continue.
     4. **Exact piecewise-linear scaling**:
        $$\alpha = \operatorname{clamp}\!\left(\frac{C_{\text{avail}} - S_{\text{fixed}}}{S_{\text{var}}},\; 0,\; 1\right)$$
        Update $b_i \leftarrow \alpha b_i$ for all active $i$, snapping sub-dust $b_i \le 10^{-12} \mapsto 0.0$.

   - **Final commit & conservation identity**:
     Compute $v^{\text{new}}_i = \max(v^{\text{old}}_i - s_i + b_i, 0)$, update shares $q_i = v^{\text{new}}_i / p^{\text{unit}}_i$ for traded assets ($v^{\text{new}}_i \le 10^{-12} \mapsto 0$), and snap residual cash dust $|C_{\text{new}}| < 10^{-10} \mapsto 0$. Satisfies:
     $$\sum_{i=0}^{N-1} v^{\text{new}}_i + C_{\text{new}} + \text{total\_fee} = \sum_{i=0}^{N-1} v^{\text{old}}_i + C, \qquad C_{\text{new}} \ge 0$$

#### Why the 16-Iteration Fixed/Variable Solver Strictly Replaces `pipeline_runner.rs`'s Old 6-Iteration `0.999999` Damping

The retired duplicate `settle_long_only_continuous_with_min_comm` (`alfars-lab/src/pipeline_runner.rs:3286–3315`) used 6 iterations of naive damped scaling $\alpha = \operatorname{clamp}(C_{\text{avail}} / S_{\text{need}}, 0, 1) \times 0.999999$ followed by a sequential index-order drop guard `if bv + fee <= cur_cash + 1e-6`. That approximation had three mathematical defects eliminated by unifying onto `nav_account`'s 16-iteration solver:

| Property | Retired `pipeline_runner.rs` (6-Iter `0.999999` Damping) | Authoritative `nav_account` (16-Iter Exact Fixed/Variable + Smallest-Drop) |
|---|---|---|
| **Convergence under floor-binding orders** | Scales $b_i$ by $C_{\text{avail}} / (S_{\text{fixed}} + S_{\text{var}})$, erroneously assuming $S_{\text{fixed}}$ shrinks linearly with $\alpha$; converges only geometrically at rate $S_{\text{fixed}} / S_{\text{need}}$ and fails to meet tolerance within 6 iterations when floor fees are material | Solves the exact linear equation $S_{\text{fixed}} + \alpha S_{\text{var}} = C_{\text{avail}}$ in **1 iteration** per active-set regime transition (monotonic shrink ensures orders only enter $\mathcal{F}$, never oscillate) |
| **Idle cash leakage** | Multiplies every constrained step by `0.999999`, leaking ~1–6 ppm idle cash unnecessarily even when $F_{\min}$ is non-binding | Zero artificial damping factor; deploys cash to within `1e-10` conservation tolerance |
| **Tight-cash infeasibility handling** | Post-loop loop (`L3305`) drops arbitrary **highest-index** assets first (`i` ascending), introducing order-dependent bias | Drops the **smallest notional buy order** first (`f64::total_cmp`), preserving core high-conviction allocations deterministically |

### 3.3 Long-Only Integer-Lot Settlement (`settle_lot_rebalance_step`, `settle_lot_rebalance_step_with_fees`: `Floor`, `Nearest`, `GreedyTopup`)

Given `shares: &mut [f64]`, effective unit prices $p^{\text{unit}}_i = p^{\text{exec}}_i \cdot m_i$, `target_vals`, `can_buy`, `can_sell`, `cash`, `NavFeeParams`, `lot_size` ($L = \max(\text{lot\_size}, 1)$), `adv_row`, `lot_rounding: LotRoundingPolicy`, optional `max_vals`, and `sell_before_buy: bool` (default `true`):

1. **Initial equity baseline**: $E_{\text{tot}} = \max\!\big(C + \sum_{i: q_i > 10^{-12},\, p^{\text{unit}}_i > 0} q_i p^{\text{unit}}_i,\; 10^{-12}\big)$.
2. **Sell phase** (Phase 1 if `sell_before_buy == true`; Phase 2 with `skip_bought` anti-wash guard if `false`):
   - For each sellable asset ($q_i > 10^{-12}$, $v^{\text{tgt}}_i < q_i p^{\text{unit}}_i$):
     $$q^{\text{sell}}_i = \begin{cases} q_i & \text{if } v^{\text{tgt}}_i \le 10^{-12} \quad (\text{odd-lot full exit}) \\ \min\!\left(\operatorname{round}_{\text{half-away}}\!\left(\dfrac{q_i p^{\text{unit}}_i - v^{\text{tgt}}_i}{p^{\text{unit}}_i L}\right) \cdot L,\; q_i\right) & \text{otherwise} \end{cases}$$
   - Debit shares ($q_i < 10^{-12} \mapsto 0$), credit $C_{\text{avail}} \mathrel{+}= q^{\text{sell}}_i p^{\text{unit}}_i - f_{\text{sell}}(q^{\text{sell}}_i p^{\text{unit}}_i)$, and mark `sold_in_phase1[i] = true` whenever `lot_rounding != Floor` (preventing same-step sell-then-wash-buyback under `Nearest` and `GreedyTopup`).
3. **Buy phase** (Phase 2 if `sell_before_buy == true`; Phase 1 if `false`):
   - Gather buy intents ($v^{\text{tgt}}_i > q_i p^{\text{unit}}_i$, `can_buy[i]`, not sold in Phase 1 when `lot_rounding != Floor`), summing $G = \sum (w_i + f_{\text{buy}}(w_i))$ and setting global pro-rata scale $\alpha = \min(1, \max(C_{\text{avail}} / G, 0))$ if $G > C_{\text{avail}}$ and $G > 10^{-12}$, else `1.0`.
   - For each intent `(i, want_val)`:
     - Quantize `scaled_val = want_val * scale`: `target_lots = floor(scaled_val / (p * L))` (`Floor | GreedyTopup`) or `round_half_away(scaled_val / (p * L))` (`Nearest`);
     - Apply optional ceiling via Depth-2 `max_lots_for_cap(q_i, p_i, L, max_vals[i])`;
     - Bound by approximate cash headroom `max_lots_by_cash = floor(avail_cash / (p * L * (1 + r_b)))`;
     - Decrement `lots -= 1` while `bv + f_buy(bv) > avail_cash` (preserving strict $C_{\text{avail}} \ge 0$ under `min_commission > 0` and `SqrtImpact`, while keeping a bit-exact fast path for `Floor` with `max_vals == None && min_commission <= 0`);
     - Under `GreedyTopup`, track cumulative `bought_val[i] = bv` and `bought_fee[i] = fee`.
4. **Phase 3 — `GreedyTopup` post-sell marginal-fee reinvestment loop**:
   Active strictly when `lot_rounding == LotRoundingPolicy::GreedyTopup && avail_cash > 0.0`. Repeats until no eligible asset can absorb one more lot:
   - Scan $i = 0, \dots, N - 1$, skipping assets with `sold_in_phase1[i]`, `!can_buy[i]`, invalid $p^{\text{unit}}_i$ or $v^{\text{tgt}}_i \le 0$, or non-positive weight deficit $d_i = (v^{\text{tgt}}_i - q_i p^{\text{unit}}_i) / E_{\text{tot}} \le 10^{-12}$.
   - **Ceiling check**:
     - If `max_vals` is provided: reject if `cap.is_nan()` or $(q_i + L) p^{\text{unit}}_i > \text{cap}_i + 10^{-9}$;
     - If `max_vals` is `None`: enforce 1-lot-above-floor bound $q_i + L \le (\lfloor v^{\text{tgt}}_i / (p^{\text{unit}}_i L) \rfloor + 1) \cdot L + 10^{-9}$ (bounding odd-lot starting positions cleanly).
   - **Exact telescoping marginal fee**:
     $$b^{\text{new}}_i = b^{\text{prev}}_i + L \cdot p^{\text{unit}}_i, \qquad \Delta f_i = \max\!\big(f_{\text{buy}}(b^{\text{new}}_i) - f^{\text{prev}}_i,\; 0\big)$$
     Require $L \cdot p^{\text{unit}}_i + \Delta f_i \le C_{\text{avail}}$. Because $f_{\text{buy}}$ is evaluated on the *cumulative* day-bought notional $b^{\text{new}}_i$, summing $\Delta f_i$ across Phase 2 + all Phase 3 increments telescopes identically to the exact single-order cost $f_{\text{buy}}(b^{\text{final}}_i)$ under both `SqrtImpact` and brokerage `min_commission` (never double-charging `min_commission` on top-up lots!).
   - **Deterministic selection**: Pick $i^* = \arg\max_i d_i$ using strict `deficit_w > best_def` (ties break deterministically by **ascending asset index $i$**), increment $q_{i^*} \mathrel{+}= L$, update `bought_val[i*]`, `bought_fee[i*]`, $C_{\text{avail}} \mathrel{-}= L p^{\text{unit}}_{i^*} + \Delta f_{i^*}$, `total_traded`, and `total_fee`.

### 3.4 Signed Long/Short Settlement (`allow_short`), `contract_multipliers`, `skip_rebalance` & Bankruptcy Invariants

- **Contract multipliers (`contract_multipliers: Option<Vec<f64>>`)**: Every asset $i$ validates finite $m_i > 0$ (default $1.0$). Settlement operates on effective unit price $p^{\text{unit}}_i = p^{\text{exec}}_i \cdot m_i$, and MTM valuation multiplies $q_i \cdot p_i \cdot m_i$ inside Depth-2 `mark_to_market_into`.
- **Signed continuous & signed lot settlement (`allow_short == true`)**:
  - Limit-lock symmetry clamps `!can_buy => tgt <= old_v` (blocking both long entries and short covers at limit-up) and `!can_sell => tgt >= old_v` (blocking both long exits and new shorts at limit-down).
  - Signed continuous executes $\Delta q_i = -q_i$ on full exit ($|v^{\text{tgt}}_i| \le 10^{-12}$), else $(v^{\text{tgt}}_i - v^{\text{old}}_i) / p^{\text{unit}}_i$; signed lot quantizes target shares via `alfars_portfolio::round_target_shares(tgt_val, unit_px, Some(lot), lot_rounding)` (toward-zero `trunc` for `Floor`/`GreedyTopup`, half-away-from-zero `round` for `Nearest`) and zeroes blocked directions (`!can_buy && dq > 0` or `!can_sell && dq < 0`).
  - Cash updates symmetrically via $C \leftarrow C - \Delta q_i p^{\text{unit}}_i - f(|\Delta q_i p^{\text{unit}}_i|, \Delta q_i > 0)$ (short proceeds credit cash; covering debits cash; short positions can hold negative cash balances if leveraged).
- **Cadence & `skip_rebalance`**: On any day $t < \text{warmup\_days}$ or `skip_rebalance[t] == true`, no rebalance callback runs — shares and cash remain unchanged with `turnover[t] = 0.0` and `cost[t] = 0.0`, while EOD MTM still marks holdings daily. Under `RebalanceSchedule::Sparse { threshold }`, `run_nav_account_weights` triggers iff any target weight bit changed (`a.to_bits() != b.to_bits()`) or estimated one-way drift $\frac{1}{2}\sum_i |W_{t,i} - h^{\text{prev}}_i| \ge \text{threshold}$.
- **Absorbing bankruptcy / insolvency invariant**: In `run_nav_account_closed_loop`, when `allow_short == true` and equity falls to $\le 0.0$ either pre-rebalance (`tot_eq <= 0.0`) or at EOD (`eq_eod <= 0.0`):
  - Set `bankrupt = true`, zero `shares` and `cash`, record `nav[t] = 0.0`, `pnl[t] = -prev_nav`, `ret[t] = -1.0` (if `prev_nav > 1e-12` else `0.0`), `n_holdings[t] = 0`, `cash_ratio[t] = 0.0`, and `realized_weights[t, *] = 0.0`;
  - Every subsequent day $s > t$ emits `nav[s] = 0.0, pnl[s] = 0.0, ret[s] = 0.0, turnover[s] = 0.0, cost[s] = 0.0, n_holdings[s] = 0, cash_ratio[s] = 0.0` without ever reviving the account or dividing by negative equity.

### 3.5 Complexity Summary (`nav_account`)

Let $T$ be trading days, $N$ assets, and $M_{\text{topup}}$ the number of 1-lot increments allocated in Phase 3 `GreedyTopup` ($M_{\text{topup}} \le N$ when `max_vals` is unset, because each asset is capped at most 1 lot above its Phase 2 floor).

| Kernel | Time Complexity | Auxiliary Working Space |
|---|---|---|
| `settle_continuous_rebalance` / `settle_continuous_rebalance_with_fees` (`min_commission == 0`) | $O(N)$ | $O(N)$ |
| `settle_continuous_rebalance_with_fees` (`min_commission > 0`, $\le 16$ iters) | $O(16 N) = O(N)$ | $O(N)$ |
| `settle_signed_continuous_rebalance` / `settle_signed_lot_rebalance_step` | $O(N)$ | $O(1)$ |
| `settle_lot_rebalance_step` / `settle_lot_rebalance_step_with_fees` (`Floor` / `Nearest`) | $O(N)$ (+ small lot decrement steps) | $O(N)$ |
| `settle_lot_rebalance_step` / `settle_lot_rebalance_step_with_fees` (`GreedyTopup`) | $O(N \cdot (1 + M_{\text{topup}}))$ | $O(N)$ |
| `run_nav_account_closed_loop` / `run_nav_account_weights` | $O(T \cdot N)$ (or $O(T \cdot N \cdot M_{\text{topup}})$ with `GreedyTopup`) | $O(N)$ scratch + $O(T \cdot N)$ `realized_weights` |

---

## 4. T+1 Lot Account Accounting & Three-Tier Snapshots (`account`)

Core module `account` (`account -> error`) holds thread-safe account ledger state `Account` (`Arc<Mutex<AccountState>>`) completely decoupled from legacy `order`/`broker`/`facts` cycles, consuming L0b contracts `AccountId`, `AccountState`, `CashBook`, `PositionBook`, `PositionLot`, `AccountSnapshot`, `PositionTier`, and `TieredAccountSnapshot`.

### 4.1 Fill Application & Cash/Position Guards (`Account::apply`)

`Account::apply(&mut self, fills: &[Fill], at: Timestamp) -> Result<AccountState, ExecError>` operates strictly on L0b `Fill` slices and a `Timestamp` (eliminating any core back-edge to `legacy::matching::ExecReport`). It acquires the state mutex fail-closed (`ExecError::Internal` if poisoned) and iterates over `fills`:
1. Skip non-execution statuses (process strictly `FillStatus::Filled | FillStatus::Partial { .. }`).
2. Recover side from signed fill quantity (`filled_qty >= 0.0` $\implies$ `OrderSide::Buy`, `< 0.0` $\implies$ `OrderSide::Sell`):
   - **Buy**: Compute `cost = filled_qty * price + fees`. Require `st.cash.cash + st.cash.settlement_in >= cost` (else fail closed with `Err(ExecError::InsufficientFunds)`). Debit `st.cash.cash -= cost` and `st.nav -= cost`, and upsert `net_positions` + append `PositionLot`.
   - **Sell**: Let `qty = filled_qty.abs()`. Look up current net position for `fill.instrument`; require `available >= qty` (else fail closed with `Err(ExecError::InsufficientPosition)` without mutating cash or holdings). Credit `st.cash.cash += qty * price - fees` and `st.nav += qty * price - fees`, and upsert `net_positions` with signed `filled_qty` + append disposal `PositionLot`.
3. Increment monotonic `st.version += 1`, update `st.at = at`, and return an immutable cloned `AccountState`.

### 4.2 T+1 Lot Unlock, Three-Tier Snapshot Projection & Cash Reservation (`to_tiered_snapshot`)

`Account::to_tiered_snapshot(&self, at: Timestamp, in_flight: &[Order]) -> Result<TieredAccountSnapshot, ExecError>` (and zero-in-flight shorthand `to_account_snapshot`) delegates projection to L0b `AccountSnapshot::to_tiered(at, in_flight)`, establishing the canonical bridge consumed by Depth-2 `alfars-portfolio::plan_rebalance_from_snapshot`:

1. **Settled vs. T+1 unlocked sellable tier**:
   Let `as_of_date` be the UTC civil date of `at`. For each `PositionLot` in `positions.lots` (rejecting non-finite `lot.qty`):
   - **Lock predicate**:
     $$\text{is\_unlocked}(\text{lot}) \iff \begin{cases} \text{true} & \text{if } \texttt{LockStatus::Unlocked} \\ \text{at} \ge u & \text{if } \texttt{LockStatus::Locked \{ until: Some(u), .. \}} \\ \text{false} & \text{if } \texttt{LockStatus::Locked \{ until: None, .. \}} \end{cases}$$
   - **T+1 settlement predicate**: Disposal lots (`lot.qty < 0.0`) always count against sellable inventory (`true`). Acquisition lots (`lot.qty >= 0.0`) are settled iff `settle_date <= as_of_date` (or `opened_at_date <= as_of_date` when `settle_date == None`).
   - Accumulate `lot_sellable[inst] += lot.qty` whenever `(lot.qty < 0.0) || (is_unlocked && is_settled)`.
   - Set `settled_qty` from `net_positions` (falling back to summed `lot_totals` if absent), and clamp:
     $$q^{\text{sellable}}_i = \begin{cases} \operatorname{clamp}(\text{lot\_sellable}[i],\; 0,\; \max(q^{\text{settled}}_i, 0)) & \text{if } i \text{ has lot records} \\ \max(q^{\text{settled}}_i,\; 0) & \text{otherwise} \end{cases}$$
2. **Pending in-flight tier**: Filter `in_flight` to `order.account == self.account` and active statuses `PendingSubmit | Submitted | PartiallyFilled` (ignoring terminal `Filled` / `Cancelled` orders; rejecting non-finite or `< 0.0` order quantities), accumulating `pending_buy_qty` and `pending_sell_qty` per instrument.
3. **Validated `PositionTier` invariants**:
   $$0 \le q^{\text{sellable}}_i \le \max(q^{\text{settled}}_i, 0), \qquad q^{\text{pending\_buy}}_i \ge 0, \qquad q^{\text{pending\_sell}}_i \ge 0$$
   $$q^{\text{net\_eff}}_i = q^{\text{settled}}_i + q^{\text{pending\_buy}}_i - q^{\text{pending\_sell}}_i, \qquad q^{\text{sell\_rem}}_i = \max(q^{\text{sellable}}_i - q^{\text{pending\_sell}}_i,\; 0)$$
4. **Strict cash reservation invariants**:
   $$\text{cash\_available} = \text{cash.cash} - \text{cash.frozen\_cash} \ge 0, \qquad \text{cash\_reserved} = \text{cash.frozen\_cash} \ge 0, \qquad \text{total\_cash} = \text{cash\_available} + \text{cash\_reserved}$$
   Any `frozen_cash > cash` yields `cash_available < 0` and fails closed with `AccountSnapshotError::NegativeCash`, guaranteeing downstream rebalance planners never double-spend cash reserved for in-flight orders.

### 4.3 FIFO Lot Consumption Mechanics (Integer T+1 Ledgers)

For strict per-lot T+1 integer settlement (as enforced in `legacy::portfolio_t4::{available_quantity, consume_available_lots}`), each buy fill appends a chronological lot `{ instrument, quantity: u64, available_on: TradingDate }` where `available_on` is the next exchange trading session ($T + 1$). On any sell execution on trading date $d$:
1. **Available-lot query**: Sum `lot.quantity` with checked `u64` arithmetic across all lots with `lot.instrument == inst && lot.available_on <= d && lot.quantity > 0`.
2. **Strict FIFO drain (`consume_available_lots`)**: Scan matching unlocked lots (`available_on <= d && quantity > 0`) in insertion (chronological FIFO) order, deducting `take = min(remaining, lot.quantity)` from each lot until `remaining == 0`. If the scan ends with `remaining > 0`, fail closed (sell fill exceeded T+1-available inventory) rather than borrowing from same-day locked T+0 lots.

**Complexity**: `Account::apply` is $O(|F| \cdot |P|)$ for $|F|$ fills and $|P|$ instruments in `net_positions`; `to_tiered_snapshot` is $O((|P| + |L_{\text{lots}}| + |O_{\text{flight}}|) \log |U|)$ where $|U|$ is the union instrument count; FIFO `consume_available_lots` is $O(|L_{\text{lots}}|)$ per sell fill.
