# `alfars-book` Pre-Solve Constraint Prep, Heuristic Single-Book Allocation & Pure-NumPy QP Oracle Contract

> Layer: **L2 Pure-Compute Book Construction & Optimization Plane (`alfars-book`, Depth 1 Allocation Pipeline)** · Governing ADR: [ADR-013](../../../decisions/ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md) · Architecture: [alfars-book.md](../../../architecture/modules/l2/alfars-book.md)

This document specifies (1) the unified single-section pre-solve alpha transformation, ADV box-cap, disqualified-asset pinning, minimum-feasible turnover floor, causal weight drift, off-rebalance hard-exit, and rebalance-hysteresis kernels (`prep`, absorbed vertically from `alfars-lab/{research_opt.rs, live_predict.rs}`); (2) the zero-solver lightweight heuristic single-book allocator (`heuristic`, absorbed vertically from `alfars-lab/t2_weights.rs`); and (3) the independent offline pure-NumPy/stdlib reference oracle contract (`py-alfars/tests/oracles/qp_optimizer_oracle.py`).

---

## 1. Pre-Solve Alpha & Constraint Preparation (`prep`)

Under ADR-013 Stage 2, ~605 LOC of pure single-section preparation logic previously duplicated verbatim across `alfars-lab/src/research_opt.rs` and `alfars-lab/src/live_predict.rs` (including a buggy duplicate `safe_clamp`) converges into a single audited kernel in `alfars-book::prep`, guaranteeing bit-exact parity between batch research backtesting and live single-date prediction.

### 1.1 Cross-Sectional Alpha Transformation (`AlphaTransform`, `transform_alpha`)

Given a raw cross-sectional signal vector $s \in \mathbb{R}^n$ and boolean eligibility mask `elig` of length $n$, define the active finite index set $\mathcal{E} = \{i \in 0..n : \text{elig}[i] \wedge s_i \text{ finite}\}$ of size $m = |\mathcal{E}|$:

- **Ineligible / non-finite default fill**: Output vector $a \in \mathbb{R}^n$ is pre-filled with **`-3.0`** for `AlphaTransform::ZscoreClip` (placing ineligible or missing-signal holdings at the lower z-score clip floor so disqualified incumbents are naturally deprioritized) and **`0.0`** for `None`, `Zscore`, and `Rank`. If $\mathcal{E} = \emptyset$, return $a$ immediately.

| `AlphaTransform` | Formula for $i \in \mathcal{E}$ | Edge-Case / Tie Semantics |
|---|---|---|
| `None` | $a_i = s_i$ | Identity on $\mathcal{E}$; `0.0` outside $\mathcal{E}$ |
| `Zscore` | $\mu = \frac{1}{m}\sum_{j \in \mathcal{E}} s_j,\quad \sigma = \sqrt{\frac{1}{m}\sum_{j \in \mathcal{E}}(s_j - \mu)^2} + 10^{-8},\quad a_i = (s_i - \mu) / \sigma$ | Population moments (`ddof = 0`) + $10^{-8}$ denominator floor avoids division by zero on constant signals |
| `ZscoreClip` | $a_i = \operatorname{clamp}\!\big((s_i - \mu) / \sigma,\; -3.0,\; +3.0\big)$ | Ineligible / non-finite assets initialized to `-3.0` |
| `Rank` | Sort $(s_i, i)$ ascending by `f64::total_cmp` then index; for each exact tie run $[p, e)$ compute average 0-based rank $\bar{r} = \frac{1}{2}(p + e - 1)$ and set $a_i = \frac{\bar{r}}{m - 1} - 0.5$ | Maps strictly into $[-0.5, +0.5]$; when $m = 1$, outputs $a_i = 0.0$ |

### 1.2 ADV-Capped Box Bounds, `DisqualifiedPolicy` & Trading-Ability Gating

For each asset $i \in 0..n$ with carried weight $h_i$, optional per-asset bounds $(\text{min\_w}_i, \text{max\_w}_i)$, optional ADV value $\text{adv}_i$ and AUM, and trading-ability flags `cb` (`can_buy`, default `true`) and `cs` (`can_sell`, default `true`):

1. **Default bounds & ADV liquidity cap**:
   - Default lower bound: `min_weight` if specified, else `0.0` (`LongOnly`) or `-max_weight` (`MarketNeutral | Signed`).
   - Per-asset upper cap `max_w_i` uses the per-asset plane entry when finite and $\ge 0$, else scalar `max_weight`; `min_w_i` uses the plane entry when finite, else the default lower bound.
   - When both `adv_plane` and `aum` are supplied:
     $$\text{adv\_eff}_i = \begin{cases} \text{adv}_i & \text{if } \text{adv}_i \text{ finite and } > 0 \\ 500.0 & \text{otherwise (defensive fallback)} \end{cases}, \qquad u_i^{\text{vol}} = \min\!\left(\text{max\_w}_i,\; \frac{\text{adv\_cap\_frac} \cdot \text{adv\_eff}_i}{\max(\text{aum},\; 1.0)}\right)$$
     Otherwise $u_i^{\text{vol}} = \text{max\_w}_i$.

2. **Pinned disqualified weight (`pinned_disqualified_weight`)**:
   Used for already-held disqualified assets ($|h_i| > 10^{-9}$) excluded from the optimizer active set (lacking `cov_min_obs` returns in QP, or ineligible in ERC):
   - **`LongOnly`**:
     - `DisqualifiedPolicy::ForceExit`: `0.0` if `cs` else $h_i$ (cannot exit a halted / limit-down holding).
     - `DisqualifiedPolicy::Hold`: $h_i$ if `!cs`; else `0.0` if $u_i^{\text{vol}} \le 10^{-12}$ (hard zero-cap override); else $h_i$ if `!cb`; else $\max(\min(h_i, u_i^{\text{vol}}),\; 0.0)$.
   - **`MarketNeutral | Signed`**:
     - Base target $t = 0.0$ (`ForceExit`) or $t = \operatorname{safe\_clamp}(h_i, \text{min\_w}_i, u_i^{\text{vol}})$ (`Hold`).
     - Trading-ability guard: $\max(t, h_i)$ if `!cs && h_i > 0.0`; $\min(t, h_i)$ if `!cb && h_i >= 0.0`; else $t$.

3. **Active-set box bounds $[l_i, u_i]$** for assets inside the solver active set $\mathcal{A}$:
   - **`LongOnly`**:
     - Eligible (`elig[i]`): $l_i = h_i$ if `!cs` else $\max(\text{min\_w}_i, 0)$; $u_i = h_i$ if `!cb` else $\max(u_i^{\text{vol}}, l_i)$; output $(l_i, \max(u_i, l_i))$.
     - Disqualified + `ForceExit`: $(0, 0)$ if `cs` else $(h_i, h_i)$.
     - Disqualified + `Hold` (AF-049): $(h_i, h_i)$ if `!cs`; $(0, 0)$ if $u_i^{\text{vol}} \le 10^{-12}$; else $u_i = h_i$ if `!cb` else $\max(\min(h_i, u_i^{\text{vol}}), 0)$ and $l_i = \min(\max(\text{min\_w}_i, 0), u_i)$ (hold/trim-only band: never adds above $h_i$).
   - **`MarketNeutral | Signed`**:
     - Eligible: $(\text{min\_w}_i, u_i^{\text{vol}})$.
     - Disqualified + `ForceExit`: $(0, 0)$.
     - Disqualified + `Hold`: $c = \operatorname{safe\_clamp}(h_i, \text{min\_w}_i, u_i^{\text{vol}})$; if $c \ge 0$, $(\min(\max(0, \text{min\_w}_i), c),\; c)$ (trim-only toward zero); if $c < 0$, $(c,\; \max(\min(0, u_i^{\text{vol}}), c))$ (cover-only toward zero).
     - Apply trading-ability guard: $l_c = \max(l_i, h_i)$ if `!cs && h_i > 0`, $u_c = \min(u_i, h_i)$ if `!cb && h_i >= 0`, returning $(\min(l_c, u_c),\; \max(u_c, l_c))$.

### 1.3 Initial Deployment Ramp, Active/Pinned Partitioning & Residual Budgets

1. **Deployment ramp (`LongOnly` when `ramp_daily_deploy < target_sum_base`)**:
   Let $I_{\text{cur}} = \sum_{i=0}^{n-1} h_i$. Effective target sum ramps as $S_{\text{eff}} = \min(S_{\text{base}}, I_{\text{cur}} + \Delta_{\text{ramp}})$; `max_turnover_1way` is lifted (`None`) while $I_{\text{cur}} < S_{\text{base}} - 0.01$; `min_pos_weight` is suppressed (`0.0`) while $S_{\text{eff}} < S_{\text{base}} - 0.01$.
2. **Active vs. pinned subproblem partitioning**:
   Scan $i \in 0..n$:
   - `elig[i]` $\implies i \in \mathcal{A}$ (active set);
   - `!elig[i] && |h_i| > 10^{-9}`: if covariance is `None` or $\text{obs}_i \ge \max(\text{cov\_min\_obs}, 2)$, include $i \in \mathcal{A}$ so turnover/group/style constraints account for its exit/trim; otherwise pin outside the solver at $w_i^{\text{pin}} = \texttt{pinned\_disqualified\_weight}(\dots)$ so every asset passed into the covariance estimator strictly satisfies $\text{obs}_i \ge \text{cov\_min\_obs}$;
   - `!elig[i] && |h_i| <= 10^{-9}` $\implies$ pinned at exact `0.0` and omitted from $\mathcal{A}$.
3. **Residual targets passed to the active subproblem $\mathcal{A}$**:
   Accumulating $P_{\text{sum}} = \sum_{i \notin \mathcal{A}} w_i^{\text{pin}}$, $P_{\text{gross}} = \sum_{i \notin \mathcal{A}} |w_i^{\text{pin}}|$, and $P_{\Delta 1} = \sum_{i \notin \mathcal{A}} |w_i^{\text{pin}} - h_i|$:
   $$S_{\text{sub}} = S_{\text{eff}} - P_{\text{sum}}, \qquad L_{\text{gross, sub}} = \max(L_{\text{gross}} - P_{\text{gross}},\; 0), \qquad (\text{lo}_{\text{sub}}, \text{hi}_{\text{sub}}) = (\text{lo} - P_{\text{sum}},\; \text{hi} - P_{\text{sum}})$$
   $$\tau_{\max, \text{sub}} = \max\!\left(\tau_{\max} - \frac{1}{2} P_{\Delta 1},\; 0\right)$$

### 1.4 Cold-Start & Unavoidable Box-Clamp Minimum-Feasible Turnover Floor (`min_feasible_turnover`)

A steady-state 1-way turnover cap $\tau_{\max}$ can be mathematically incompatible with initial deployment from all-cash or mandatory exits/volatility-overlay shifts, causing Clarabel to return `PrimalInfeasible`. `prep` computes the **exact minimum-feasible 1-way turnover floor** $\tau_{\min}$ over the active subproblem $(h_{\mathcal{A}}, l_{\mathcal{A}}, u_{\mathcal{A}})$ of length $m$:

1. **Cold-start rule**: In `LongOnly` mode, if $I_{\text{cur}} \le 10^{-9}$ and $S_{\text{eff}} > 10^{-9}$, lift the turnover cap (`eff_max_to = None`).
2. **Exact box-clamp + net-shift lower bound**: For each $k \in 0..m$, let $c_k = \operatorname{safe\_clamp}(h_k, l_k, u_k)$ and compute:
   $$L_{1, \text{clamp}} = \sum_{k=0}^{m-1} |c_k - h_k|, \qquad C_{\text{sum}} = \sum_{k=0}^{m-1} c_k$$
   $$\Delta_{\text{net}} = \begin{cases} |S_{\text{sub}} - C_{\text{sum}}| & \text{if } \texttt{enforce\_target\_sum} \\ \max(\text{lo}_{\text{sub}} - C_{\text{sum}},\; C_{\text{sum}} - \text{hi}_{\text{sub}},\; 0) & \text{if } \texttt{net\_bounds} = \texttt{Some}((\text{lo}_{\text{sub}}, \text{hi}_{\text{sub}})) \\ 0 & \text{otherwise} \end{cases}$$
   $$\tau_{\min} = \frac{1}{2}\big(L_{1, \text{clamp}} + \Delta_{\text{net}}\big)$$
   **Tightness proof**: For every box-feasible $w \in \prod_k [l_k, u_k]$, each coordinate satisfies $|w_k - h_k| = |c_k - h_k| + |w_k - c_k|$ identically (if $h_k > u_k$ then $w_k \le c_k = u_k < h_k$; if $h_k < l_k$ then $h_k < l_k = c_k \le w_k$; if $h_k \in [l_k, u_k]$ then $c_k = h_k$). Summing over $k$ and applying the reverse triangle inequality gives:
   $$\|w - h\|_1 = \|c - h\|_1 + \|w - c\|_1 \ge L_{1, \text{clamp}} + \left|\sum_{k=0}^{m-1}(w_k - c_k)\right| \ge L_{1, \text{clamp}} + \Delta_{\text{net}} = 2\tau_{\min}$$
   Whenever $\tau_{\min} > \tau_{\max, \text{sub}}$, relax strictly to the unavoidable floor $\tau_{\max, \text{sub}}^{\text{eff}} = \tau_{\min} + 10^{-4}$.

### 1.5 Causal Weight Drift, Off-Rebalance Hard Exits & Rebalance Hysteresis Trigger

1. **Causal weight drift (`drift_weights_causal`)**:
   At session $t > 0$, read strictly causal prior-session realized returns $r_{t-1}$ (replacing any non-finite $r_{t-1, i}$ with `0.0`). In `LongOnly` mode, compute $r_p = \sum_{i=0}^{n-1} h_i r_{t-1, i}$ and $\text{denom} = 1 + r_p$; whenever `denom` is finite and `denom > 1e-6`:
   $$w_i^{\text{drifted}} = \frac{h_i \big(1 + r_{t-1, i}\big)}{1 + \sum_{j=0}^{n-1} h_j r_{t-1, j}}$$
   (In `MarketNeutral | Signed` mode, returns $h$ unchanged.)
2. **Off-rebalance hard exits (`apply_off_rebalance_hard_exits`)**:
   On non-rebalance days (or hysteresis-skipped days), scan held positions ($|w_i| > 10^{-12}$) where `can_sell[i]` is true. Zero $w_i \leftarrow 0.0$ (returning `changed = true`, status `"hard_exit_off_cadence"`) iff either $u_i^{\text{vol}} \le 10^{-12}$ (hard ADV/max-weight zero cap) OR `!mask_ok[i] && disqualified_policy == DisqualifiedPolicy::ForceExit`. Otherwise retain drifted weights (`"hold_off_cadence"`).
3. **Rebalance hysteresis trigger (`should_rebalance_hysteresis`)**:
   Given candidate optimal weights $w^{\text{cand}}$, drifted weights $w^{\text{drifted}}$, prior/current eligibility masks, `has_rebalanced`, `days_since_rebalance`, optional `drift_band`, and optional `max_hold_days`:
   $$\text{max\_diff} = \max_{0 \le i < n} \big|w_i^{\text{cand}} - w_i^{\text{drifted}}\big|$$
   $$\text{trigger} = (\neg\text{has\_rebalanced}) \;\vee\; \big(\text{has\_rebalanced} \wedge \text{prev\_elig} \ne \text{cur\_elig}\big) \;\vee\; \big(\text{drift\_band} > 0 \wedge \text{max\_diff} \ge \text{drift\_band}\big) \;\vee\; \big(\text{days\_since\_rebalance} \ge \text{max\_hold\_days}\big)$$
   When `trigger == false`, the portfolio skips the rebalance trade and runs `apply_off_rebalance_hard_exits` on $w^{\text{drifted}}$ instead.

---

## 2. Lightweight Heuristic Single-Book Allocation (`heuristic`)

Absorbed vertically from `alfars-lab/src/t2_weights.rs` under ADR-013 Stage 2, `heuristic` gives `alfars-book` authoritative ownership of deterministic rule-based single-book weight construction with **zero Clarabel and zero risk-model overhead**.

### 2.1 Validation, Warmup Lag, Cadence & Deterministic Tie-Breaking Hash

Inputs: `dates` ($D \ge 2$), row-major `values` ($D \times N$) and `valid_mask` ($D \times N$), `symbols` ($N \ge 1$), `SignalAllocation { top_k, top_hold, rebalance_every, warmup, min_score, fallback }`, and optional `price_filter = Some((close, exec))`.

1. **Contract validation**: Require $D \ge 2$, $N \ge 1$, matching buffer lengths, `rebalance_every >= 1`, `top_k >= 1` when `Some`, `top_hold >= top_k` (and `top_hold` requires `top_k.is_some()`), and `fallback` symbol (trimmed) present in `symbols`.
2. **Causality lag & cadence**:
   - `start_t = warmup.max(1)`: rows `0..start_t` remain exact `0.0` (enforcing at least the 1-session causality lag).
   - Price filter gate: `close[idx].is_finite() && close[idx] > 0.0 && exec[idx].is_finite() && exec[idx] > 0.0` (always `true` when `price_filter` is `None`).
   - Empty-signal or off-cadence rows (`!has_any` or `prev_target.is_some() && active_day % rebalance_every != 0`): carry forward `prev_target` unchanged, mark `skip_rebalance[t] = true`, and increment `active_day` (whenever `prev_target` exists).
3. **Deterministic FNV-1a + SplitMix64 tie-breaking hash (`tie_break_hash`)**:
   Eliminates systematic exchange-prefix alphabetical bias (e.g., `000xxx.SZ` vs. `600xxx.SH`) on exact tied factor values while remaining 100% deterministic across runs and architectures. Let `date_days: u32 = Date::try_from(dates[t]).days()`:
   - Seed with FNV-1a 64-bit offset basis XORed with `date_days`:
     $$h \leftarrow \texttt{0xcbf2\_9ce4\_8422\_2325} \oplus \text{u64}(\text{date\_days})$$
   - Mix every UTF-8 byte $b$ of `symbol` with FNV-1a 64-bit prime:
     $$h \leftarrow (h \oplus \text{u64}(b)) \times_{\bmod 2^{64}} \texttt{0x0000\_0100\_0000\_01b3}$$
   - Apply the SplitMix64 avalanche finalizer:
     $$h \leftarrow (h \oplus (h \gg 30)) \times_{\bmod 2^{64}} \texttt{0xbf58\_476d\_1ce4\_e5b9}$$
     $$h \leftarrow (h \oplus (h \gg 27)) \times_{\bmod 2^{64}} \texttt{0x94d0\_49bb\_1331\_11eb}$$
     $$\texttt{tie\_break\_hash} = h \oplus (h \gg 31)$$
   Values normalize `-0.0` to `+0.0` before sorting; ties break by ascending `tie_break_hash(date_days, symbol)` and finally lexicographical `symbol`.

### 2.2 Allocation Modes (`Top-K` with Hysteresis vs. Rank-Centered $+1/-1$ Dollar-Neutral)

1. **Long-only Top-$K$ Equal-Weight (`top_k = Some(K)`)**:
   - **Candidate filtering**: Keep indices with `valid_mask && finite && price_ok`, excluding `fallback_idx` whenever `min_score.is_some()`, and requiring strict inequality `value > floor` when `min_score = Some(floor)`.
   - **Ordering**: Sort descending by `(value, rev_tie_break)` — i.e., `b.val.total_cmp(&a.val)` then ascending `(tie_break_hash, symbol)`.
   - **Hysteresis selection (`top_hold = Some(K_hold)` with $K_{\text{hold}} \ge K$ and `prev_target = Some(prev)`)**:
     1. *Retention pass*: scan candidates with 1-based rank $r \le K_{\text{hold}}$; retain non-fallback names with `prev[idx] > 0.0` up to $K$ slots.
     2. *Refill pass*: fill any remaining slots up to $K$ from highest-ranked unchosen candidates.
     Without hysteresis, select the top $\min(K, |\text{candidates}|)$ candidates directly.
   - **Slot sizing & defensive fallback**:
     - With `fallback = Some(fb)`: each chosen asset receives fixed weight $1/K$; any unfilled mass $\text{rem} = 1.0 - \sum_i w_i > 10^{-12}$ goes to `target[fb]`.
     - Without `fallback`: each of the `take` chosen assets receives $1/\text{take}$ (summing to $1.0$ when `take > 0`, or all-zero cash when `take == 0`).

2. **Cross-Sectional Rank-Centered $+1/-1$ Dollar-Neutral (`top_k = None`)**:
   - Collect all `valid_mask && finite && price_ok` assets ($m$ items).
   - **Zero-dispersion guard (AF-121)**: If $m < 2$ or $\min_i v_i == \max_i v_i$, emit exact $\mathbf{0}$ (flat row; prevents hash-ordered arbitrary long/short bets on constant signals).
   - Otherwise sort ascending by `(value, tie_break_hash, symbol)`. For 0-based rank $r \in 0..m$, let $\text{mid} = (m - 1)/2$ and $c_r = r - \text{mid}$, with positive and negative sums $P_+ = \sum_{c_r > 0} c_r = P_- = \sum_{c_r < 0}(-c_r) = \frac{1}{2}\lfloor m/2 \rfloor \lceil m/2 \rceil$:
     $$w_{\text{idx}(r)} = \begin{cases} c_r / P_+ & \text{if } c_r > 0 \\ c_r / P_- & \text{if } c_r < 0 \\ 0 & \text{if } c_r = 0 \end{cases}$$
     Guarantees exact $+1.0$ long sleeve, $-1.0$ short sleeve, $0.0$ net exposure, and $2.0$ gross leverage.

---

## 3. Independent Offline Pure-NumPy Reference Oracle Contract (`qp_optimizer_oracle.py`)

Under ADR-013 Stage 3, `py-alfars/tests/oracles/qp_optimizer_oracle.py` closes the M3 independent verification gate in `py-alfars/tests/test_human_oracles.py` and CI (see [verification-and-oracles.md](../../../architecture/verification-and-oracles.md)).

### 3.1 Hard Independence & Zero-External-Solver Rules

- **Permitted imports strictly**: `numpy` and Python standard library (`math`, `dataclasses`, `typing`) only.
- **Strictly forbidden**: `scipy`, `cvxpy`, `clarabel`, `sklearn`, `pandas`, and any `alfars` runtime import — guaranteeing hermetic offline execution in minimal CI environments and eliminating circular validation of Clarabel against Clarabel.
- **Algorithmic independence**: Every oracle component derives weights or optimality certificates via a mathematically distinct algorithm from Rust's implementation.

### 3.2 Four Independent Oracle Components

```mermaid
flowchart LR
    O1["1. Analytical Markowitz KKT: Saddle-Point np.linalg.solve"] --> G["test_human_oracles.py & CI Gate"]
    O2["2. Sorted-Breakpoint / Dual-Bisection KKT: Exact Piece Interpolation"] --> G
    O3["3. Pure-NumPy ADMM / FISTA QP + Exact KKT Optimality Certificate"] --> G
    O4["4. Pure-NumPy Spinu Log-Barrier Newton ERC & Group Budget Oracle"] --> G
```

#### Component 1 — Analytical Equality-Constrained Markowitz KKT Linear System
For strictly convex equality-constrained Markowitz problems $\min_{w \in \mathbb{R}^n} \frac{1}{2} w^\top Q w + c^\top w$ subject to $E w = d$ (where $Q = \lambda_r \Sigma + \lambda_2 I \succ 0$, $c = -\alpha - \mathbf{1}_{\text{active}} Q w_b$, and $E \in \mathbb{R}^{p \times n}$ stacks full-rank budget, group-neutrality, and style-neutrality rows with non-binding box bounds), solve the exact $(n + p) \times (n + p)$ saddle-point KKT system directly via `np.linalg.solve`:

$$\begin{bmatrix} Q & E^\top \\ E & 0_{p \times p} \end{bmatrix} \begin{bmatrix} w^* \\ \eta^* \end{bmatrix} = \begin{bmatrix} -c \\ d \end{bmatrix}$$

Verifies `solve_research_qp` across `Dense`, `Diagonal`, and `None` covariances, `LongOnly` and `MarketNeutral` modes, active risk (including exact recovery $w^* = w_b$ at $\alpha = 0$), and exact group/style neutrality.

#### Component 2 — Independent Pure-NumPy Sorted-Breakpoint / Dual-Bisection KKT Solver
Instead of duplicating Rust's safeguarded Newton loop, exploit the exact piecewise-linearity of $S(\nu) = \sum_{i=0}^{n-1} w_i^*(\nu)$ by enumerating all $\le 4n$ analytical kink breakpoints where any coordinate $i$'s slope switches between $0$ and $1/\lambda$:

$$\mathcal{B}_i = \Big\{\lambda w_i^{\text{prev}} - \alpha_i \pm \gamma_1,\;\; \lambda l_i - \alpha_i \pm \gamma_1,\;\; \lambda u_i - \alpha_i \pm \gamma_1\Big\}$$

Sort the unique breakpoints $\tau_0 < \tau_1 < \dots < \tau_{M-1}$ via `np.sort`, locate the bracketing interval $S(\tau_k) \le S \le S(\tau_{k+1})$ via binary search, and compute the exact analytical root in one linear interpolation step (exact to `f64` machine precision with zero iterative convergence error):

$$\nu^* = \tau_k + \frac{S - S(\tau_k)}{S(\tau_{k+1}) - S(\tau_k)}\big(\tau_{k+1} - \tau_k\big)$$

Combine with independent outer dual bisection for hard 1-way turnover caps and projected dual ascent for group caps to verify `solve_l1_capped_simplex`, `solve_kkt_section`, and cross-solver parity against Clarabel `solve_research_qp`.

#### Component 3 — Pure-NumPy Primal-Dual / ADMM / Projected-Gradient QP Oracle + Exact KKT Certificate
1. **Independent pure-NumPy convex QP solvers**:
   - *FISTA / Nesterov accelerated proximal gradient* (for dense/diagonal $\Sigma$ + box-simplex + L1 turnover): smooth gradient $g_k = (\lambda_r \Sigma + (\lambda_2 + \gamma_2)I) w_k + q_{\text{smooth}}$, Lipschitz step $\eta = 1 / \lambda_{\max}(\lambda_r \Sigma + (\lambda_2 + \gamma_2)I)$ via `np.linalg.eigvalsh`, followed by exact Component-2 L1-box-simplex proximal step.
   - *Scaled ADMM for general polyhedral conic QPs* ($\min \frac{1}{2} z^\top P z + q^\top z$ s.t. $A z + s = b$, $s \in \{0\}^{m_{\text{eq}}} \times \mathbb{R}_+^{m_{\text{ineq}}}$ — covering group caps, style bands, gross leverage, turnover epigraphs, and projected controls): pre-factor constant SPD matrix $M = P + \rho A^\top A + \sigma I = L L^\top$ once via `np.linalg.cholesky` and iterate:
     $$(P + \rho A^\top A + \sigma I) z^{k+1} = -q + \sigma z^k + \rho A^\top(b - s^k - u^k)$$
     $$s_{\text{eq}}^{k+1} = \mathbf{0}, \qquad s_{\text{ineq}}^{k+1} = \max\!\big(b_{\text{ineq}} - A_{\text{ineq}} z^{k+1} - u_{\text{ineq}}^k,\; 0\big), \qquad u^{k+1} = u^k + A z^{k+1} + s^{k+1} - b$$
     until primal and dual residuals $\|A z^k + s^k - b\|_\infty, \rho\|A^\top(s^k - s^{k-1})\|_\infty \le 10^{-9}$.
2. **Exact KKT Optimality Certificate (`verify_qp_kkt_certificate`)**:
   Certifies any solver's primal output $w^*$ (and optional duals $(\eta^*, \mu^*)$) directly against first-principles convex optimality:
   - **Primal feasibility**:
     $$r_{\text{prim}} = \max\!\Big(\|E w^* - d\|_\infty,\; \|\max(C w^* - f, 0)\|_\infty,\; \|\max(l - w^*, 0)\|_\infty,\; \|\max(w^* - u, 0)\|_\infty\Big) \le \epsilon_{\text{prim}}$$
   - **L1 subdifferential + box normal-cone stationarity**: Let $g = (\lambda_r \Sigma + \lambda_2 I)(w^* - \tilde{w}_b) + \gamma_2(w^* - w^{\text{prev}}) - \alpha$ and reduced gradient $r = g + E^\top \eta^* + C^\top \mu^*$. Every coordinate $i$ must admit a valid L1 subgradient $s_i \in \partial |w_i^* - w_i^{\text{prev}}|$ ($\{+1\}$ if $w_i^* > w_i^{\text{prev}} + \delta$, $\{-1\}$ if $w_i^* < w_i^{\text{prev}} - \delta$, $[-1, +1]$ inside the dead-zone) satisfying $r_i + \gamma_1 s_i \in -N_{[l_i, u_i]}(w_i^*)$:
     - Interior ($l_i + \delta < w_i^* < u_i - \delta$): $\min_{s_i \in \partial |w_i^* - w_i^{\text{prev}}|} |r_i + \gamma_1 s_i| \le \epsilon_{\text{stat}}$;
     - Lower bound ($w_i^* \le l_i + \delta$): $r_i + \gamma_1 \max \partial |w_i^* - w_i^{\text{prev}}| \ge -\epsilon_{\text{stat}}$;
     - Upper bound ($w_i^* \ge u_i - \delta$): $r_i + \gamma_1 \min \partial |w_i^* - w_i^{\text{prev}}| \le +\epsilon_{\text{stat}}$.
   - **Dual feasibility & complementary slackness** (for linear inequalities $C w \le f$ with multiplier $\mu^* \ge 0$):
     $$\min_j \mu_j^* \ge -\epsilon_{\text{dual}}, \qquad \max_j \big|\mu_j^* \cdot (f_j - (C w^*)_j)\big| \le \epsilon_{\text{comp}}$$

#### Component 4 — Pure-NumPy Spinu Log-Barrier Newton ERC / Risk-Budgeting Oracle
Standalone pure-NumPy implementation of Spinu (2013) damped Newton (`np.linalg.solve(S + np.diag(b / y**2), b / y - S @ y)`, fraction-to-the-boundary cap `0.99`, Armijo `1e-4`), verifying exact diagonal closed form $w_i \propto \sqrt{b_i}/\sigma_i$, correlated ERC ($n \in \{3, 5, 10, 20\}$), asymmetric budgets, zero/`NaN`/negative budget exclusion, ill-conditioned CCD fallback parity, and hierarchical `EqualGroup` / `GroupMap` risk-budget expansion.

### 3.3 Exact Verification Matrix & Tolerance Table

| # | Oracle Component | Target Rust Entry Points | Required Test Scenarios | Acceptance Tolerances |
|---|---|---|---|---|
| **1** | **Analytical Markowitz KKT** | `qp::solve_research_qp` | `Dense`/`Diagonal`/`None` cov; `LongOnly` & `MarketNeutral`; active risk ($\alpha = 0 \implies w^* = w_b$); exact group & style neutrality | Weights `atol = 1e-6`, objective `atol = 1e-8`, primal equality res $\le 10^{-8}$ |
| **2** | **Sorted-Breakpoint / Dual-Bisection KKT** | `kkt::solve_l1_capped_simplex`, `kkt::solve_kkt_section`, `qp::solve_research_qp` | Active L1 no-trade dead-zone, tight box bounds, saturation edges, hard 1-way turnover cap, group caps + glidepath | `solve_kkt_section` vs. breakpoint oracle: **`atol = 1e-10`** (weights), `atol = 1e-12` (sum); `kkt` vs. Clarabel `qp`: **`atol = 1e-6`** |
| **3** | **ADMM / FISTA QP + Exact KKT Certificate** | `qp::solve_research_qp`, `controls::solve_projected_long_only_controls` | Box + L1/L2 turnover + group/style bands + gross limit + directional `Signed` `net_bounds` + low-rank compact vs. dense controls ($K \in \{1, 3, 7\}$) | Weights vs. ADMM/FISTA **`atol = 1e-6`**, objective `atol = 1e-8`; KKT certificate `r_prim <= 1e-6`, `r_stat <= 1e-5`, `r_comp <= 1e-6` |
| **4** | **Spinu Log-Barrier Newton ERC & Group Budgets** | `erc::solve_risk_budget`, `erc::resolve_group_risk_budgets` | Diagonal closed form, correlated $n \in \{3, 5, 10, 20\}$, asymmetric `[0.5, 0.3, 0.2]`, zero/`NaN`/negative exclusion, collinear CCD fallback, `EqualGroup` & `GroupMap` | Weights & fractional risk contributions **`atol = 1e-8`**, weight sum `atol = 1e-12`, Euler $\max_i |\text{RC}_i - \tilde{b}_i| \le 10^{-8}$ |

### 3.4 Complexity Summary (`prep` & `heuristic`)

Let $n$ be universe size, $m \le n$ active assets, $D$ sessions in a signal panel, and $K$ Top-K slots.

| Kernel | Time Complexity | Auxiliary Space |
|---|---|---|
| `prep::transform_alpha` (`None` / `Zscore` / `ZscoreClip`) | $O(n)$ | $O(n)$ |
| `prep::transform_alpha` (`Rank`) | $O(n \log n)$ | $O(n)$ |
| `prep` ADV bounds, pinning, residual targets & `min_feasible_turnover` | $O(n)$ | $O(n)$ |
| `prep::{drift_weights_causal, apply_off_rebalance_hard_exits, should_rebalance_hysteresis}` | $O(n)$ | $O(n)$ |
| `heuristic::signal_to_weights*` (Top-$K$ / Rank-centered $+1/-1$) | $O(D \cdot n \log n)$ on rebalance days ($O(n)$ on carried days) | $O(D \cdot n)$ output, $O(n)$ scratch |
| `heuristic::tie_break_hash` | $O(|\text{symbol}|)$ | $O(1)$ |
