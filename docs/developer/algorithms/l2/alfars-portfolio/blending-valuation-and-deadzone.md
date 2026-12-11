# `alfars-portfolio` Multi-Sleeve Blending, Mark-to-Market Valuation & Rebalance Deadzone

> Layer: **L2 Pure-Compute Multi-Book Portfolio Construction & Rebalance Planning Plane (`alfars-portfolio`, Depth 2 Allocation Pipeline)** · Governing ADR: [ADR-014](../../../decisions/ADR-014-l2-pure-compute-portfolio-construction-plane-decomposition.md) · Architecture: [alfars-portfolio.md](../../../architecture/modules/l2/alfars-portfolio.md)

This document specifies the data structures, numerical tolerances, causal traversal mechanics, and complexity bounds for the first three computational modules of `alfars-portfolio`: (1) the numerical-zero long-only simplex bridge and market-agnostic multi-sleeve temporal blending kernel (`blend`: `LONG_ONLY_ZERO_TOL`, `SleeveAllocation`, `SleeveBookSlice`, `SleeveBlendConfig`, `BlendedPortfolioTarget`, `project_long_only_weights`, `blend_sleeves`); (2) mark-to-market NAV and drifted-weight valuation with contract multipliers (`valuation`: `ValuationSummary`, `PortfolioValuation`, `mark_to_market_into`, `mark_to_market`, `strict_marked_nav`, absorbed vertically from 4 scattered sites across `alfars-executor` and `alfars-lab`); and (3) the weight-level rebalance deadzone filter with unified mandatory full-exit bypass (`deadzone`: `FULL_EXIT_WEIGHT_EPS`, `DeadzoneSummary`, `apply_weight_deadzone_into`, `apply_weight_deadzone`, unifying drifted `1e-9` vs. `1e-12` exit thresholds across 3 scattered sites). Companion rounding, parent trade-intent planning, T+1 snapshot netting, and the pure-NumPy oracle contract live in [rounding-planning-and-oracle.md](rounding-planning-and-oracle.md).

---

## 1. Numerical-Zero Long-Only Simplex Bridge (`blend::project_long_only_weights`)

Upstream convex QP and KKT solvers in `alfars-book` ([ADR-013](../../../decisions/ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md)) solve long-only simplex constraints to interior-point tolerances on the order of $10^{-13}$–$10^{-15}$, which can emit harmless signed-zero or negative floating-point dust such as `-1e-14` or `-0.0`. `blend::project_long_only_weights` enforces a fixed, fail-closed numerical-zero bridge before any sleeve enters multi-book blending.

### 1.1 Fixed-Order Accumulation & Bridge Constants

- **Bridge tolerance**: `pub const LONG_ONLY_ZERO_TOL: f64 = 1e-12;` (verified against `t4_target.rs:50`).
- **Deterministic summation (`fixed_order_sum`)**: Left-to-right sequential IEEE-754 accumulation:
  $$\operatorname{fixed\_order\_sum}(x) = \Big(\big((0.0 + x_0) + x_1\big) + \dots + x_{N-1}\Big)$$
  No parallel reduction, SIMD lane reassociation, or hash-order iteration is permitted, guaranteeing bit-identical results across platforms and runs.

### 1.2 Algorithm & Failure Modes (`O(N)` Time, `O(N)` Output / `O(1)` Scratch)

Given `original: &[f64]` of length $N$:

1. **Checked output reservation**: Allocate `effective = Vec::new()` and call `effective.try_reserve_exact(N)`, mapping reservation failure to `PortfolioError::ResourceLimit` (never panicking on oversized inputs).
2. **Single-pass per-element & aggregate negative-mass guard**: Initialize `projected_negative_mass = 0.0_f64`. For each $w_i \in \text{original}$:
   - If `!w_i.is_finite() || w_i < -LONG_ONLY_ZERO_TOL`: return `Err(PortfolioError::InvalidInput)` immediately (rejects `NaN`, `±∞`, and genuine short positions).
   - If `w_i <= 0.0`:
     - If `w_i < 0.0`: update `projected_negative_mass += -w_i`. If `!projected_negative_mass.is_finite() || projected_negative_mass > LONG_ONLY_ZERO_TOL`, return `Err(PortfolioError::InvalidInput)` (blocks death-by-a-thousand-cuts negative dust where many small `-1e-13` entries collectively exceed $10^{-12}$).
     - Push canonical positive zero `+0.0` (eliminating IEEE-754 `-0.0` sign bits).
   - Else (`w_i > 0.0`): push `w_i` verbatim.
3. **Exact full-investment check (no silent renormalization)**:
   $$\text{effective\_sum} = \operatorname{fixed\_order\_sum}(\text{effective})$$
   Require `effective_sum.is_finite() && (effective_sum - 1.0).abs() <= LONG_ONLY_ZERO_TOL`; otherwise return `Err(PortfolioError::InvalidInput)`. Note that an empty slice ($N = 0$) yields `effective_sum = 0.0`, which fails this guard deterministically.

### 1.3 Why Exact-Sum Verification Instead of Silent Renormalization

Silent renormalization ($w_i \leftarrow w_i / \sum_j w_j$) is **explicitly forbidden** in `project_long_only_weights` for three financial and engineering reasons:

1. **No silent masking of broken upstream sleeves**: A buggy or cash-holding sleeve summing to `0.5` or `1.2` would be silently rescaled to `1.0`, doubling active bets or hiding a solver infeasibility failure.
2. **Idempotency & commitment verification**: Committed T4 books assert exact bit-equality `project_long_only_weights(&book.weights)? == book.weights` (`legacy::t4::target::build_portfolio_target`); dividing by `1.0 ± 1e-15` would introduce 1-ULP drift on valid positive weights and break deterministic provenance hashes.
3. **Strict error separation**: Interior-point solver noise is strictly bounded below $10^{-12}$ both element-wise and in aggregate; anything larger is a contract violation, not rounding noise.

---

## 2. Market-Agnostic Multi-Sleeve Temporal Alignment & Weighted Blending (`blend::blend_sleeves`)

`blend::blend_sleeves(sleeves: &[&[SleeveBookSlice<'_>]], config: &SleeveBlendConfig) -> Result<BlendedPortfolioTarget, PortfolioError>` generalizes the T4 CN blending kernel (`t4_target.rs:87-306`) into a pure, market-agnostic Depth-2 primitive with configurable `MarketTz` and zero `"CN"` or `MarketTz::Utc` hardcoding. Quarantined `legacy::t4::target::build_portfolio_target` delegates all temporal alignment, cursor traversal, and weighted blending one-way to `blend::blend_sleeves`.

### 2.1 Sleeve Allocation Weight Resolution (`SleeveAllocation`)

Given $S \ge 1$ sleeves:

| `SleeveAllocation` Variant | Resolution Formula | Validation Guard |
|---|---|---|
| `Equal` | $a_s = 1 / S$ for $s = 0, \dots, S - 2$; residual closing entry $a_{S-1} = 1.0 - \operatorname{fixed\_order\_sum}(a_{0..S-1})$ | `try_reserve_exact(S)` (`ResourceLimit`); require `\|fixed_order_sum(a) - 1.0\| <= LONG_ONLY_ZERO_TOL` (`InvalidInput`) |
| `Fixed(Vec<f64>)` | Exact weight vector $a$ | `a.len() == S`; every $a_s$ finite and strictly $> 0.0$; require `\|fixed_order_sum(a) - 1.0\| <= LONG_ONLY_ZERO_TOL` (`InvalidInput`) |

Using the exact closing residual $a_{S-1} = 1.0 - \sum_{s=0}^{S-2} a_s$ (matching `PortfolioAllocationDecl::resolved`) guarantees exact unit sum even for repeating binary fractions such as $S = 3$ or $S = 7$.

### 2.2 Pre-Blend Validation Invariants & `MarketTz` Window Filtering

Before allocating the blended output matrix in `BlendedPortfolioTarget`, `blend_sleeves` validates all $S$ sleeves fail-closed:

1. **Non-empty sleeve roster & timezone validity**: `sleeves.is_empty()` returns `Err(PortfolioError::InvalidInput)`; `config.market_tz.offset_seconds()` is validated via L0a `MarketTz` (`InvalidInput` on invalid `FixedOffsetMinutes`). Every sleeve $s$ must contain $B_s \ge 1$ `SleeveBookSlice` entries (`ScheduleMismatch` if empty).
2. **Strictly increasing per-sleeve rebalance timestamps**:
   $$t_{s, 0} < t_{s, 1} < \dots < t_{s, B_s - 1} \qquad \forall s \in \{0, \dots, S - 1\}$$
   Unsorted or duplicate timestamps within a sleeve return `Err(PortfolioError::ScheduleMismatch)`.
3. **Common first rebalance instant (zero cold-start bias)**:
   $$t_{0, 0} = t_{1, 0} = \dots = t_{S-1, 0}$$
   Violation returns `Err(PortfolioError::ScheduleMismatch)`. Guarantees that every output timestamp $t_d \ge t_{0, 0}$ has a causally active book in **every** sleeve, eliminating partial-sleeve distortion on early dates.
4. **Sorted unique per-book instrument axes**: For each `SleeveBookSlice`, require `!instruments.is_empty()` and `instruments.len() == weights.len()` (`InvalidInput`), and strict ascending order `instruments[j] < instruments[j + 1]` (adjacent duplicates return `Err(PortfolioError::DuplicateInstrument)`; descending order returns `Err(PortfolioError::InvalidInput)`).
5. **Long-only simplex projection per book**: Pass `book.weights` through `project_long_only_weights` (eliminating `[-1e-12, 0.0]` solver dust fail-closed). Quarantined `legacy::t4::target::build_portfolio_target` additionally verifies pre-projected bit-equality `effective == book.weights` before calling `blend_sleeves`.
6. **`MarketTz`-aware civil-date windowing (zero hardcoded `"CN"` or `Utc`)**:
   - `SleeveBlendConfig` supplies explicit `market_tz: MarketTz` (`MarketTz::Utc`, `MarketTz::AsiaShanghai`, or `MarketTz::FixedOffsetMinutes(m)` with $-1440 < m < 1440$) and `window: Option<DateRange>`.
   - Project each book's UTC `Timestamp` $t_{s,k}$ onto its exchange-local civil date via `t_{s,k}.date_in(config.market_tz)` (mapping `TemporalError` to `PortfolioError::InvalidInput`).
   - Collect output timestamps into `output_dates: BTreeSet<Timestamp>`:
     - If `config.window = Some(range)`: insert $t_{s,k}$ iff `range.start() <= date_in_tz && date_in_tz <= range.end()`.
     - If `config.window = None`: insert every $t_{s,k}$.
   - **Carryover preservation**: Books occurring *before* `range.start()` remain in each sleeve's history so the causal cursor carries forward the most recent pre-window rebalance onto the first in-window output date.
   - Collect all unique instrument IDs across all input sleeve books into `union_instruments: BTreeSet<InstrumentId>`, yielding a deterministic ascending union axis of length $N_{\text{union}}$.
7. **Checked resource caps & `try_reserve_exact`**:
   - Reject empty `dates` or `instruments` (`InvalidInput`), or counts exceeding optional `config.max_rebalance_dates` / `config.max_assets` (`ResourceLimit`).
   - Compute `cell_count = dates.len().checked_mul(instruments.len())`, reject overflow or exceeding `config.max_target_cells` (`ResourceLimit`), and reserve row-major `weights` ($T \times N_{\text{union}}$) and `active_book_indices` ($T \times S$) via `Vec::try_reserve_exact` (`ResourceLimit` on OOM).

### 2.3 Causal Monotone Step-Function Cursor Traversal & Union-Axis Scatter-Add

```mermaid
flowchart LR
    S["S Sleeves · Sorted SleeveBookSlice Timelines"] --> V["Validate Monotonicity, Common First Instant & Bridge"]
    V --> U["Build Sorted Union Dates (config.market_tz Window) & Union Instruments"]
    U --> C["Monotone Per-Sleeve Step Cursors (rebalance_at <= t_d)"]
    C --> M["Binary Search Union Axis & Scatter-Add (row[idx] += a_s * w_src)"]
    M --> G["Verify Non-Negative Finite Cells & |sum(row) - 1.0| <= 1e-12"]
```

Maintain one integer cursor per sleeve, initialized to `cursors = vec![0usize; S]`. Iterate over output timestamps $t_d$ in strictly ascending order ($d = 0, \dots, T - 1$):

1. Slice the zero-initialized output row `row = &mut weights[d * N_union .. (d + 1) * N_union]`.
2. For each sleeve $s = 0, \dots, S - 1$ (strictly in sleeve ordinal order for deterministic floating-point summation):
   - **Monotone causal cursor advance**:
     ```rust
     while cursors[s] + 1 < sleeves[s].len()
         && sleeves[s][cursors[s] + 1].rebalance_at <= t_d
     {
         cursors[s] += 1;
     }
     ```
     Because `dates` is strictly increasing and each sleeve's timeline is strictly increasing, `cursors[s]` advances **at most $B_s - 1$ times across the entire blend** ($O(\sum_s B_s)$ total cursor motion).
   - **Piecewise-constant causal hold (zero look-ahead)**: The active book `active = &sleeves[s][cursors[s]]` is the unique book in sleeve $s$ with maximum `rebalance_at <= t_d`. No book with `rebalance_at > t_d` is ever consulted; a defensive check rejects `active.rebalance_at > t_d` with `Err(PortfolioError::ScheduleMismatch)`.
   - **Record active book ordinal**: Store `active_book_indices[d * S + s] = cursors[s]` inside `BlendedPortfolioTarget` (used by `legacy::t4` to emit `PortfolioDateBinding::active_opt_runs` without re-scanning).
   - **Union-axis scatter-add**: For each `(&inst, &w_src)` in `active.instruments.iter().zip(&effective_weights)`:
     $$\text{target\_idx} = \operatorname{binary\_search}(\text{union\_instruments}, \text{inst}), \qquad \text{row}[\text{target\_idx}] \mathrel{+}= a_s \cdot w_{\text{src}}$$
3. **Post-blend conservation gate**: After all $S$ sleeves accumulate into `row`, verify:
   - $\forall j \in 0..N_{\text{union}}: \text{row}[j] \text{ is finite and } \text{row}[j] \ge 0.0$;
   - $|\operatorname{fixed\_order\_sum}(\text{row}) - 1.0| \le \texttt{LONG\_ONLY\_ZERO\_TOL}$ (`1e-12`).

**Conservation proof**: Each sleeve book satisfies $w_{s,i} \ge 0$ and $\sum_i w_{s,i} = 1 + \delta_s$ with $|\delta_s| \le 10^{-12}$, and sleeve weights satisfy $a_s > 0$ with $\sum_s a_s = 1 + \delta_a$ ($|\delta_a| \le 10^{-12}$). Therefore every blended cell is non-negative and the row sum satisfies:
$$\sum_{j=0}^{N_{\text{union}}-1} \text{row}[j] = \sum_{s=0}^{S-1} a_s \sum_{i \in \text{book}_s} w_{s,i} = (1 + \delta_a) + \sum_{s=0}^{S-1} a_s \delta_s + O\big((S + N_{\text{union}})\epsilon_{\text{mach}}\big)$$
which remains strictly within `1e-12` for valid inputs and fails closed (`InvalidInput`) if floating-point overflow or corrupt weights occur.

### 2.4 Complexity Summary (`blend`)

Let $S$ be the number of sleeves, $B = \max_s B_s$ the max books per sleeve, $T \le \sum_s B_s$ the number of output dates, $N_{\text{union}}$ the union instrument count, and $N_{\text{active}} \le N_{\text{union}}$ the average active instrument count per sleeve book.

| Phase | Time Complexity | Auxiliary Space |
|---|---|---|
| `project_long_only_weights` (single vector of length $N$) | $O(N)$ | $O(N)$ output, $O(1)$ scratch |
| Validation & sorted union axis construction (`BTreeSet`) | $O\big(S \cdot B \cdot (\log T + N_{\text{active}} \log N_{\text{union}})\big)$ | $O(T + N_{\text{union}})$ |
| Monotone step-cursor traversal + union-axis scatter-add | $O\big(S \cdot B + T \cdot S \cdot N_{\text{active}} \log N_{\text{union}}\big)$ | $O(T \cdot (N_{\text{union}} + S))$ output, $O(S)$ cursors |

---

## 3. Mark-to-Market Valuation & Drifted Weights (`valuation`)

Under ADR-014 Stage 2, four duplicated mark-to-market valuation loops (~138 LOC across `alfars-executor/src/{nav_account.rs, portfolio_t4.rs}` and `alfars-lab/src/{pipeline_runner.rs, pseudo_prod_intraday.rs}`) converge into a single authoritative `valuation` module exposing two complementary paths:

- **Zero-allocation & owned dense MTM (`mark_to_market_into` $\to$ `ValuationSummary`, `mark_to_market` $\to$ `PortfolioValuation`)**: Serves hot daily/intraday replay loops (`nav_account.rs`, `pipeline_runner.rs`, `pseudo_prod_intraday.rs`) and `planning::plan_portfolio_rebalance` using `pub(crate) resolve_mark_price(primary, fallback)` (primary $\to$ fallback $\to$ `0.0`).
- **Strict fail-closed scalar NAV (`strict_marked_nav`)**: Replaces `alfars-executor/src/portfolio_t4.rs::{marked_nav, activate_target NAV sum}`, rejecting any missing, non-finite, or non-positive unit price with `PortfolioError::PriceUnavailable` and any non-finite/non-positive final NAV with `PortfolioError::InvalidInput`.

### 3.1 Exact Mathematical Formula

#### Dense Valuation (`mark_to_market_into` / `mark_to_market`)
Given `cash: f64`, `shares: &[f64]`, `prices: &[f64]`, `fallback_prices: Option<&[f64]>`, `contract_multipliers: Option<&[f64]>` (defaulting to $m_i = 1.0$ when `None`), and `allow_short: bool`:

1. **Input validation**:
   - Reject `!cash.is_finite()`, any length mismatch across `shares`, `prices`, `fallback_prices`, `contract_multipliers`, `out_values`, `out_weights`, any non-finite `shares[i]`, or any multiplier `!m_i.is_finite() || m_i <= 0.0` with `PortfolioError::InvalidInput`.
2. **Position activity & effective price resolution**:
   Using `pub(crate) const POSITION_EPS: f64 = 1e-12;`:
   $$\text{active}_i = \begin{cases} |q_i| > 10^{-12} & \text{if } \texttt{allow\_short} \\ q_i > 10^{-12} & \text{if } \neg \texttt{allow\_short} \end{cases}$$
   $$p_i^{\text{eff}} = \operatorname{resolve\_mark\_price}(p_i, p_i^{\text{fb}}) = \begin{cases} p_i & \text{if } p_i \text{ finite and } p_i > 0 \\ p_i^{\text{fb}} & \text{else if } p_i^{\text{fb}} \text{ provided, finite, and } > 0 \\ 0.0 & \text{otherwise} \end{cases}$$
3. **Position market values, NAV & drifted weights**:
   $$\text{out\_values}[i] = \begin{cases} q_i \cdot p_i^{\text{eff}} \cdot m_i & \text{if } \text{active}_i \wedge p_i^{\text{eff}} > 0 \\ 0.0 & \text{otherwise} \end{cases}$$
   $$\text{holdings\_value} = \operatorname{fixed\_order\_sum}(\text{out\_values}), \qquad \text{nav} = c + \text{holdings\_value}$$
   - `active_holdings` counts indices $i$ where $\text{active}_i \wedge p_i^{\text{eff}} > 0$.
   - Reject non-finite `holdings_value` or `nav` with `PortfolioError::InvalidInput`.
   - **Zero / negative NAV guard (`1e-12`)**:
     - When `nav > 1e-12`:
       $$\text{out\_weights}[i] = \frac{\text{out\_values}[i]}{\text{nav}}, \qquad \text{cash\_ratio} = \frac{c}{\text{nav}}$$
       Satisfies exact equity partition $\text{cash\_ratio} + \sum_{i=0}^{N-1} \text{out\_weights}[i] = 1.0$ up to $O(N \epsilon_{\text{mach}})$.
     - When `nav <= 1e-12` (including signed bankruptcy `nav <= 0.0`):
       Returns raw `nav = c + holdings_value` intact in `ValuationSummary` / `PortfolioValuation` (so callers detect bankruptcy directly via `summary.nav <= 0.0`), while setting all `out_weights[i] = 0.0` and `cash_ratio = 0.0` (never dividing by zero or negative equity).
   - **Short-position sign semantics**: When `allow_short == true`, a short holding $q_i < 0$ contributes negative market value `out_values[i] < 0` (offsetting the short-sale cash proceeds credited to $c$), producing negative drifted weight `out_weights[i] < 0` while preserving exact $\text{nav} = c + \sum_i \text{out\_values}[i]$ and exact partition $\text{cash\_ratio} + \sum_i \text{out\_weights}[i] = 1.0$.

#### Strict Scalar Valuation (`strict_marked_nav`)
Given `cash: f64`, `quantities: &[f64]`, and `unit_prices: &[f64]` (where `unit_prices[i]` already carries price $\times$ multiplier or integer `ticks / price_scale`):
- Require finite `cash`, equal lengths, every `quantities[i]` finite (`InvalidInput`), and every `unit_prices[i]` finite and strictly `> 0.0` (`PriceUnavailable`).
- Accumulate $\text{nav} = c + \operatorname{fixed\_order\_sum}(q_i \cdot p_i^{\text{unit}})$, rejecting `!nav.is_finite() || nav <= 0.0` with `PortfolioError::InvalidInput`.

### 3.2 Parity Audit Across All 4 Absorbed Live Call Sites

| Call Site Absorbed | Valuation Entry Point | Multiplier & Short Support | Missing-Price Behavior | Zero / Negative NAV Handling | Latent Divergence Resolved |
|---|---|---|---|---|---|
| `alfars-executor/src/nav_account.rs` (`L1271–1306`, `L1437–1487`) | `mark_to_market_into` | Optional `contract_multipliers`; `allow_short` | `resolve_mark_price` (`exec_px`/`close` $\to$ `last_px` $\to$ `0.0`) | Caller checks `allow_short && summary.nav <= 0.0` for bankruptcy; weights zeroed if `nav <= 1e-12` | Exact parity, zero per-day alloc |
| `alfars-lab/src/pipeline_runner.rs` (`L5251–5288`, `L5572–5631`) | `mark_to_market_into` | Optional `contract_multipliers`; `day_allow_short` | `resolve_mark_price` (`exec_px`/`close` $\to$ `last_valid_close` $\to$ `0.0`) | Caller checks `day_allow_short && summary.nav <= 0.0` for bankruptcy; weights zeroed if `nav <= 1e-12` | Fixes `pipeline_runner.rs:5282` where pre-rebalance `cur_val` omitted the `last_valid_close` fallback used by `exec_pos_val` (`L5252`) |
| `alfars-lab/src/pseudo_prod_intraday.rs` (`L4140–4189`, `L4254–4299`) | `mark_to_market_into` | Optional `contract_multipliers`; `allow_short` | `resolve_mark_price` (`fb_row`/`close` $\to$ `last_px` $\to$ `0.0`) | Caller checks `summary.nav <= 0.0` for bankruptcy; weights zeroed if `nav <= 1e-12` | Exact parity, zero per-day alloc |
| `alfars-executor/src/portfolio_t4.rs` (`L1891–1906`, `L2657–2684`) | `strict_marked_nav` | Unit prices (`ticks / price_scale`); long-only (`u64` shares) | Fail-closed `PriceUnavailable` if any held position lacks positive finite mark | Fail-closed `InvalidInput` (mapped to `OwnerConflict` in T4) if `!nav.is_finite() \|\| nav <= 0.0` | Unified fail-closed T4 valuation |

**Complexity**: $O(N)$ time, $O(1)$ auxiliary scratch (`mark_to_market_into` writes into caller-owned slices with zero heap allocation; `mark_to_market` allocates $O(N)$ output vectors; `strict_marked_nav` uses $O(1)$ space).

---

## 4. Weight-Level Rebalance Deadzone & Unified Full-Exit Bypass (`deadzone`)

A weight-level rebalance deadzone suppresses micro-adjustments smaller than `min_trade_delta` to avoid trading noise and brokerage minimum-commission drag, while guaranteeing that explicit full liquidations (`target_weight == 0`) are **never** trapped inside the band.

### 4.1 Live-Code Drift Audit (3 Absorbed Sites)

Direct inspection of the three pre-ADR-014 copies revealed semantic drift across both the full-exit threshold and non-finite target sanitization:

| Live Call Site | Full-Exit Threshold | Full-Exit Condition | Band Suppression Condition (`min_trade_delta > 0`) | Non-Finite Target Handling |
|---|---|---|---|---|
| `alfars-executor/src/nav_account.rs:1326–1348` | **`1e-9`** | `allow_short`: `\|w_t\| <= 1e-9 && \|h_prev\| > 1e-9`<br>long-only: `w_t <= 1e-9 && h_prev > 1e-9` | Skip if `\|w_t - h_prev\| < min_trade_delta && !must_exit` (gated by `has_exec`; when `min_trade_delta == 0`, trades iff `dw > 1e-12 && has_exec`) | `allow_short`: sanitized to `0.0`; long-only: `NaN.max(0.0) == 0.0` |
| `alfars-lab/src/pipeline_runner.rs:5288–5300` | **`1e-12`** | `tgt_w.abs() <= 1e-12` bypasses suppression (no `cur_w` check; harmless when `cur_w == 0`) | Skip if `tgt_w.abs() > 1e-12 && \|tgt_w - cur_w\| < min_trade_delta` | Long-only `day_tw.max(0.0)`; signed mode lacked explicit `!is_finite()` guard |
| `alfars-lab/src/pseudo_prod_intraday.rs:4190–4205` | **`1e-12`** | `tgt_w.abs() <= 1e-12 && cur_w.abs() > 1e-12` | Skip if `!must_exit && \|tgt_w - cur_w\| < min_trade_delta` | Explicitly sanitizes `!tw_i.is_finite() => 0.0` in both modes |

### 4.2 Unified Canonical Rule & Threshold Selection (`FULL_EXIT_WEIGHT_EPS = 1e-12`)

`alfars-portfolio::deadzone` unifies all three sites onto **`pub const FULL_EXIT_WEIGHT_EPS: f64 = 1e-12;`** via zero-allocation `apply_weight_deadzone_into` and allocating wrapper `apply_weight_deadzone`, returning `DeadzoneSummary { any_trade, suppressed_count, full_exit_count }`:

- **Rationale for `1e-12` over `1e-9`**:
  1. Aligns identically with `blend::LONG_ONLY_ZERO_TOL` (`1e-12`), `valuation::POSITION_EPS` (`1e-12`), `planning` / `delta.rs` (`1e-12`), `pipeline_runner.rs`, `pseudo_prod_intraday.rs`, `nav_account.rs:1340` (`dw > 1e-12`), and `alfars-book::prep::apply_off_rebalance_hard_exits` (`1e-12`).
  2. Avoids silently liquidating intentional sub-bp tail weights on large-universe ($N \ge 10^3$) or institutional-AUM books, while still treating all upstream QP/KKT interior-point zero residuals ($\le 10^{-12}$) as exact zero.
  3. On exact `0.0` liquidation targets, `1e-12` and `1e-9` are identically equivalent.

**Exact per-asset algorithm** for `(nav, current_values, current_weights, target_weights, min_trade_delta, allow_short, exec_prices, out_target_values)`:

1. **Pre-validation**: Reject `!nav.is_finite() || nav < 0.0`, `!min_trade_delta.is_finite() || min_trade_delta < 0.0`, or any slice length mismatch (`current_values`, `current_weights`, `target_weights`, `out_target_values`, and `exec_prices` when `Some`) with `PortfolioError::InvalidInput`.
2. **Per-asset decision** ($i = 0, \dots, N - 1$):
   - Sanitize target weight:
     $$w_{t,i} = \begin{cases} 0.0 & \text{if } \neg \text{target\_weights}[i].\text{is\_finite}() \\ \text{target\_weights}[i] & \text{if } \texttt{allow\_short} \\ \max(\text{target\_weights}[i],\; 0.0) & \text{if } \neg \texttt{allow\_short} \end{cases}$$
   - Check optional execution price: `has_exec_i = exec_prices.is_none_or(|px| px[i].is_finite() && px[i] > 0.0)`.
   - Sanitize `cur_w_i = if current_weights[i].is_finite() { current_weights[i] } else { 0.0 }` and compute $\Delta w_i = |w_{t,i} - \text{cur\_w}_i|$.
   - Evaluate mandatory full-exit predicate:
     $$\text{must\_exit}_i \iff |w_{t,i}| \le \texttt{FULL\_EXIT\_WEIGHT\_EPS} \;\wedge\; |\text{cur\_w}_i| > \texttt{FULL\_EXIT\_WEIGHT\_EPS}$$
   - Evaluate trade decision and `DeadzoneSummary` counters:
     - If `!has_exec_i`: `out_target_values[i] = current_values[i]` (hold unpriced asset; does not increment `suppressed_count`).
     - Else if `min_trade_delta > 0.0`:
       - If `must_exit_i`: `out_target_values[i] = w_{t,i} * nav`, `any_trade = true`, `full_exit_count += 1`.
       - Else if $\Delta w_i \ge \text{min\_trade\_delta}$: `out_target_values[i] = w_{t,i} * nav`, `any_trade = true`.
       - Else ($\Delta w_i < \text{min\_trade\_delta}$): `out_target_values[i] = current_values[i]` (suppressed; `suppressed_count += 1` when $\Delta w_i > \texttt{FULL\_EXIT\_WEIGHT\_EPS}$).
     - Else (`min_trade_delta == 0.0`):
       - If $\Delta w_i > \texttt{FULL\_EXIT\_WEIGHT\_EPS} \;\vee\; \text{must\_exit}_i$: `out_target_values[i] = w_{t,i} * nav`, `any_trade = true`, `full_exit_count += usize::from(must_exit_i)`.
       - Else: `out_target_values[i] = current_values[i]`.

> **Exact zero-delta preservation**: On held/suppressed positions, `out_target_values[i]` copies `current_values[i]` **directly** rather than recomputing `cur_w_i * nav`. This eliminates 1-ULP division-then-multiplication round-trip drift, guaranteeing `out_target_values[i] - current_values[i] == 0.0` identically.

### 4.3 Capital-Conservation & Stability Properties

1. **Zero-trade fixed-point stability**: If `summary.any_trade == false`, then `out_target_values[i] == current_values[i]` bit-for-bit for every $i$, share deltas are identically `0.0`, turnover is `0.0`, and transaction fees are `0.0`.
2. **Anti-stranding guarantee (mandatory full-exit bypass)**: Even when an incumbent position is smaller than the deadzone width ($0 < |\text{cur\_w}_i| < \text{min\_trade\_delta}$), setting $w_{t,i} = 0.0$ triggers $\text{must\_exit}_i = \text{true}$ and emits `out_target_values[i] = 0.0`, preventing zombie dust positions from persisting indefinitely after signal exit or asset disqualification.
3. **Bounded un-renormalized budget drift**: Let $\mathcal{K}$ be the set of deadzone-suppressed indices. Because deadzone filtering deliberately does **not** renormalize the remaining active weights (which could breach per-asset box caps or induce cascading turnover on unaffected assets), the post-deadzone effective weight sum satisfies:
   $$\sum_{i=0}^{N-1} w_i^{\text{eff}} = \sum_{i=0}^{N-1} w_{t,i} + \sum_{i \in \mathcal{K}} (\text{cur\_w}_i - w_{t,i}), \qquad \left|\sum_{i=0}^{N-1} w_i^{\text{eff}} - \sum_{i=0}^{N-1} w_{t,i}\right| < |\mathcal{K}| \cdot \text{min\_trade\_delta}$$
   Small net shortfalls stay in cash; any net excess is bounded conservatively at execution time by downstream cash-conservation settlement in `alfars-executor`.

### 4.4 Complexity Summary (`valuation` & `deadzone`)

| Kernel | Time Complexity | Auxiliary Space |
|---|---|---|
| `valuation::mark_to_market_into` | $O(N)$ | $O(1)$ scratch (writes caller-owned slices) |
| `valuation::mark_to_market` | $O(N)$ | $O(N)$ output (`PortfolioValuation`) |
| `valuation::strict_marked_nav` | $O(N)$ | $O(1)$ |
| `deadzone::apply_weight_deadzone_into` | $O(N)$ | $O(1)$ scratch (writes caller-owned slice) |
| `deadzone::apply_weight_deadzone` | $O(N)$ | $O(N)$ output |
