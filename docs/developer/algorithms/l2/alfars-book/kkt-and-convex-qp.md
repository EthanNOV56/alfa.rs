# `alfars-book` Box-Simplex Projection, Exact Dual-Bisection KKT & Linearly Constrained Convex QP

> Layer: **L2 Pure-Compute Book Construction & Optimization Plane (`alfars-book`, Depth 1 Allocation Pipeline)** · Governing ADR: [ADR-013](../../../decisions/ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md) · Architecture: [alfars-book.md](../../../architecture/modules/l2/alfars-book.md)

This document specifies the numerical projection primitive (`numerics`: `BOX_BOUND_TOL`, `safe_clamp`, unified `project_box_simplex`), the exact dual-bisection / active-set L1-turnover KKT solver (`kkt`: `solve_l1_capped_simplex`, `solve_kkt_section`, smooth group-cap glidepath, and AF-059 active-set dust elimination with discrete fallback), and the linearly constrained convex quadratic program solver (`qp`: `solve_research_qp` and the shared Clarabel CSC/settings kernel using `ZeroConeT` + `NonnegativeConeT` strictly — zero `SecondOrderConeT` cones).

---

## 1. Panic-Free Clamping & Unified Euclidean Box-Simplex Projection (`numerics`)

Under ADR-013, the duplicated bounded-simplex projector in `research_qp::project_bounded_simplex` and box-hyperplane projector in `solver::project_box_hyperplane` converge into a single authoritative routine `numerics::project_box_simplex`, backed by panic-free `safe_clamp` and `BOX_BOUND_TOL = 1e-12`.

### 1.1 Tolerance & Panic-Free Clamp (`BOX_BOUND_TOL`, `safe_clamp`)

- **Floating-point bound-inversion tolerance**: `BOX_BOUND_TOL = 1e-12`.
  - Any input with $l_i > u_i + 10^{-12}$ is rejected fail-closed as an infeasible box bound (`FeasibilityError::Declaration`, or `FeasibilityError::InfeasibleSet` when caused by active-weight bound intersection).
  - Tiny roundoff inversions $u_i < l_i \le u_i + 10^{-12}$ collapse defensively via $u_i^{\text{safe}} = \max(u_i, l_i)$.
- **Panic-free `safe_clamp(val, lo, hi)`**: Unlike `f64::clamp` (which panics on `lo > hi` or `NaN` bounds) and the legacy `alfars-lab` duplicate (which returned `val` unclamped whenever either bound was `±∞`), `safe_clamp` defines total, panic-free semantics for all IEEE-754 inputs including half-infinite intervals:

| Bound Condition | `val.is_nan()` | Finite or `±∞` `val` |
|---|---|---|
| `lo.is_nan() && hi.is_nan()` | `val` (`NaN`) | `val` |
| `lo.is_nan()` | `hi` | `val.min(hi)` |
| `hi.is_nan()` | `lo` | `val.max(lo)` |
| `lo >= hi` (collapsed / inverted) | `lo` | `lo` |
| `lo < hi` (standard, incl. `lo = -∞` or `hi = +∞`) | `lo` | `lo` if `val < lo`, `hi` if `val > hi`, else `val` |

### 1.2 Exact KKT Water-Filling Projection (`project_box_simplex`)

Given a reference vector $w^0 \in \mathbb{R}^n$, element-wise bounds $l_i \in [-\infty, +\infty)$ and $u_i \in (-\infty, +\infty]$ (with inverted intervals collapsed via $u_i^{\text{safe}} = \max(u_i, l_i)$), and target sum $S \in \mathbb{R}$, `project_box_simplex` computes the unique Euclidean projection:

$$\min_{w \in \mathbb{R}^n} \frac{1}{2} \|w - w^0\|_2^2 \qquad \text{s.t.} \qquad l_i \le w_i \le u_i^{\text{safe}} \;\; (i = 0, \dots, n - 1), \qquad \sum_{i=0}^{n-1} w_i = S$$

**KKT optimality**: Forming the Lagrangian $\mathcal{L}(w, \theta) = \frac{1}{2}\|w - w^0\|_2^2 + \theta\!\left(\sum_i w_i - S\right)$ over the box $\prod_i [l_i, u_i^{\text{safe}}]$, coordinate-wise stationarity gives the exact water-filling primal response:

$$w_i(\theta) = \operatorname{safe\_clamp}\!\big(w_i^0 - \theta,\; l_i,\; u_i^{\text{safe}}\big)$$

The aggregate sum $F(\theta) = \sum_{i=0}^{n-1} w_i(\theta)$ is continuous, piecewise-linear, and **monotonically non-increasing** in $\theta$, with $\lim_{\theta \to -\infty} F(\theta) = \sum_i u_i^{\text{safe}}$ and $\lim_{\theta \to +\infty} F(\theta) = \sum_i l_i$.

**Algorithm (`O(n)` per evaluation, `O(1)` auxiliary space)**:

1. **Empty & non-finite guards**:
   - If $n = 0$: return immediately.
   - If $S$ is non-finite or any $w_i^0$ is non-finite: clamp each $w_i \leftarrow \operatorname{safe\_clamp}(w_i^0, l_i, u_i^{\text{safe}})$ and return.
2. **Closed-form boundary & unbounded fast paths**:
   - If all $l_i$ are finite and $S \le \sum_i l_i$: saturate $w_i \leftarrow l_i$ (canonicalizing `-0.0` to `+0.0`).
   - If all $u_i^{\text{safe}}$ are finite and $S \ge \sum_i u_i^{\text{safe}}$: saturate $w_i \leftarrow u_i^{\text{safe}}$ (canonicalizing `-0.0` to `+0.0`).
   - If every $l_i = -\infty$ and every $u_i^{\text{safe}} = +\infty$: apply exact affine hyperplane projection $\theta = \frac{1}{n}\!\left(\sum_i w_i^0 - S\right)$, $w_i \leftarrow w_i^0 - \theta$.
3. **Bracket construction & exponential expansion (arbitrary / half-infinite bounds)**:
   - Initialize lower bracket $\theta_{\text{lo}}$:
     $$\theta_{\text{lo}} = \begin{cases} \min_i(w_i^0 - u_i^{\text{safe}}) - 1.0 & \text{if all } u_i^{\text{safe}} \text{ finite (guarantees } F(\theta_{\text{lo}}) = \sum_i u_i^{\text{safe}} \ge S\text{)} \\ \min_i w_i^0 - S / n - 1.0 & \text{if any } u_i^{\text{safe}} = +\infty \end{cases}$$
   - Initialize upper bracket $\theta_{\text{hi}}$:
     $$\theta_{\text{hi}} = \begin{cases} \max_i(w_i^0 - l_i) + 1.0 & \text{if all } l_i \text{ finite (guarantees } F(\theta_{\text{hi}}) = \sum_i l_i \le S\text{)} \\ \max_i w_i^0 - S / n + 1.0 & \text{if any } l_i = -\infty \end{cases}$$
   - If $F(\theta_{\text{lo}}) < S$: expand downward with doubling step $d \leftarrow \max(|\theta_{\text{hi}} - \theta_{\text{lo}}|, 1.0)$, repeating $\theta_{\text{lo}} \leftarrow \theta_{\text{lo}} - d$, $d \leftarrow 2d$ up to 100 times until $F(\theta_{\text{lo}}) \ge S$.
   - If $F(\theta_{\text{hi}}) > S$: expand upward symmetrically up to 100 times until $F(\theta_{\text{hi}}) \le S$.
4. **Bisection root-finding**:
   - Run up to 100 iterations setting $\theta_{\text{mid}} = \theta_{\text{lo}} + \frac{1}{2}(\theta_{\text{hi}} - \theta_{\text{lo}})$ and evaluating $s = F(\theta_{\text{mid}})$.
   - Stop early when $|s - S| \le 10^{-14}$ or $\theta_{\text{hi}} - \theta_{\text{lo}} \le 10^{-15}\big(1 + |\theta_{\text{lo}}| + |\theta_{\text{hi}}|\big)$.
   - Because $F$ is non-increasing: if $s > S$ set $\theta_{\text{lo}} \leftarrow \theta_{\text{mid}}$, else set $\theta_{\text{hi}} \leftarrow \theta_{\text{mid}}$.
   - Final write: $w_i \leftarrow \operatorname{safe\_clamp}(w_i^0 - \theta, l_i, u_i^{\text{safe}})$, normalizing IEEE-754 `-0.0` to `+0.0`.
   - After at most 100 halvings the bracket contracts by $2^{-100} \approx 7.9 \times 10^{-31}$, converging to full `f64` machine accuracy ($\le 10^{-14}$ sum residual).

---

## 2. Exact Dual-Bisection / Active-Set L1-Turnover KKT Solver (`kkt`)

The `kkt` module solves diagonal-Hessian, L1-turnover-penalized box-constrained simplex optimization directly from first-order KKT conditions in $O(n)$ per dual evaluation, with zero Clarabel overhead and exact no-trade dead-zones.

### 2.1 Primal Objective & Equivalence with Quadratic Turnover

For `KktSolveParams` ($\lambda \equiv \texttt{gamma} > 0$, $\gamma_1 \equiv \texttt{lam\_tc} \ge 0$, target sum $S \equiv \texttt{target\_sum}$), `solve_l1_capped_simplex` solves the strictly convex nonsmooth program:

$$\min_{w \in \mathbb{R}^n} \; \frac{\lambda}{2} \|w\|_2^2 - \alpha^\top w + \gamma_1 \|w - w^{\text{prev}}\|_1 \qquad \text{s.t.} \qquad l_i \le w_i \le u_i^{\text{safe}}, \quad \sum_{i=0}^{n-1} w_i = S$$

**Exact algebraic reduction of quadratic turnover**: When an additional quadratic turnover term $\frac{\gamma_2}{2}\|w - w^{\text{prev}}\|_2^2$ ($\gamma_2 \ge 0$) is present,

$$\frac{\lambda}{2}\|w\|_2^2 - \alpha^\top w + \gamma_1 \|w - w^{\text{prev}}\|_1 + \frac{\gamma_2}{2}\|w - w^{\text{prev}}\|_2^2 = \frac{\lambda + \gamma_2}{2}\|w\|_2^2 - (\alpha + \gamma_2 w^{\text{prev}})^\top w + \gamma_1 \|w - w^{\text{prev}}\|_1 + \frac{\gamma_2}{2}\|w^{\text{prev}}\|_2^2$$

reduces identically (up to a constant) to the canonical form above with effective parameters $\tilde{\lambda} = \lambda + \gamma_2$ and $\tilde{\alpha} = \alpha + \gamma_2 w^{\text{prev}}$. This exact equivalence is used when sharing the AF-059 active-set dust kernel between `kkt` ($\gamma_2 = 0$) and `qp` ($\tilde{\lambda} = \lambda_2 + \gamma_2$).

### 2.2 Closed-Form Soft-Thresholding Primal Response $w_i^*(\nu)$

Introduce the scalar sum-constraint multiplier $\nu \in \mathbb{R}$ via the Lagrangian $\mathcal{L}(w, \nu) = \frac{\lambda}{2}\|w\|_2^2 - \alpha^\top w + \gamma_1 \|w - w^{\text{prev}}\|_1 - \nu\!\left(\sum_i w_i - S\right)$ over $\prod_i [l_i, u_i^{\text{safe}}]$. The problem separates completely across coordinates $i = 0, \dots, n - 1$, with subdifferential stationarity:

$$0 \in \lambda w_i - (\alpha_i + \nu) + \gamma_1\,\partial |w_i - w_i^{\text{prev}}| + N_{[l_i, u_i^{\text{safe}}]}(w_i)$$

Define the unconstrained zero-cost target $x_i(\nu) = (\alpha_i + \nu) / \lambda$ and half-deadzone width $b = \gamma_1 / \lambda \ge 0$. The unconstrained proximal response is exact soft-thresholding centered at $w_i^{\text{prev}}$:

$$w_i^{\text{raw}}(\nu) = \begin{cases} x_i(\nu) - b & \text{if } x_i(\nu) - w_i^{\text{prev}} > b \quad\text{(buying)} \\ x_i(\nu) + b & \text{if } x_i(\nu) - w_i^{\text{prev}} < -b \quad\text{(selling)} \\ w_i^{\text{prev}} & \text{if } |x_i(\nu) - w_i^{\text{prev}}| \le b \quad\text{(exact no-trade dead-zone)} \end{cases}$$

and clamping to the box yields the exact optimal coordinate weight:

$$w_i^*(\nu) = \operatorname{safe\_clamp}\!\big(w_i^{\text{raw}}(\nu),\; l_i,\; u_i^{\text{safe}}\big)$$

The dual sum function $S(\nu) = \sum_{i=0}^{n-1} w_i^*(\nu)$ is continuous, piecewise-linear, and **monotonically non-decreasing** in $\nu$. Wherever $\nu$ is not at a kink, its exact derivative is:

$$S'(\nu) = \frac{|\mathcal{M}(\nu)|}{\lambda}, \qquad \mathcal{M}(\nu) = \Big\{i \in 0..n : l_i < w_i^{\text{raw}}(\nu) < u_i^{\text{safe}} \;\wedge\; |x_i(\nu) - w_i^{\text{prev}}| > b\Big\}$$

counting strictly interior assets that are actively moving outside their L1 no-trade dead-zone.

### 2.3 Safeguarded Exact-Newton / Bisection Root-Finding (`solve_l1_capped_simplex_into`)

1. **Saturation fast paths**: If $\sum u_i^{\text{safe}} \le S + 10^{-12}$, return $u^{\text{safe}}$; if $\sum l_i \ge S - 10^{-12}$, return $l$.
2. **Guaranteed initial dual bracket $[\nu_{\text{lo}}, \nu_{\text{hi}}]$**:
   $$\nu_{\text{lo}} = \min_i\big(\lambda l_i - \alpha_i - \gamma_1\big) - 1.0, \qquad \nu_{\text{hi}} = \max_i\big(\lambda u_i^{\text{safe}} - \alpha_i + \gamma_1\big) + 1.0$$
   At $\nu_{\text{lo}}$, every coordinate satisfies $x_i(\nu_{\text{lo}}) + b \le l_i - 1/\lambda < l_i$, forcing $w_i^{\text{raw}}(\nu_{\text{lo}}) \le l_i \implies S(\nu_{\text{lo}}) = \sum l_i \le S$. Symmetrically, $S(\nu_{\text{hi}}) = \sum u_i^{\text{safe}} \ge S$.
3. **Warm-start & safeguarded Newton loop (up to 60 iterations, zero inner allocations)**:
   - Seed $\nu_{\text{mid}}$ from optional warm-start `nu_hint` if finite and strictly inside $(\nu_{\text{lo}}, \nu_{\text{hi}})$, else $\frac{1}{2}(\nu_{\text{lo}} + \nu_{\text{hi}})$.
   - At iteration `it`: evaluate $s = S(\nu_{\text{mid}})$, moving count $c = |\mathcal{M}(\nu_{\text{mid}})|$, and residual $e = S - s$.
   - Stop when $|e| \le 10^{-13}$ or bracket span $\Delta = \nu_{\text{hi}} - \nu_{\text{lo}} \le 10^{-14}\big(1 + \max(|\nu_{\text{lo}}|, |\nu_{\text{hi}}|)\big)$.
   - Tighten bracket: if $e > 0$ set $\nu_{\text{lo}} \leftarrow \nu_{\text{mid}}$ else $\nu_{\text{hi}} \leftarrow \nu_{\text{mid}}$.
   - **Piecewise-linear Newton step with periodic bisection guard**: whenever $c > 0$ and $(\text{it} \bmod 8) \ne 7$, compute the exact Newton candidate $\nu_{\text{cand}} = \nu_{\text{mid}} + e / (c / \lambda)$ and accept it iff $\nu_{\text{lo}} + 10^{-12}\Delta < \nu_{\text{cand}} < \nu_{\text{hi}} - 10^{-12}\Delta$; otherwise bisect $\frac{1}{2}(\nu_{\text{lo}} + \nu_{\text{hi}})$. Every 8th iteration forces pure bisection to preclude any flat-zone cycling.
   - When warm-started inside outer group-cap dual ascent, typically converges in **1–4 iterations** to $|S(\nu^*) - S| \le 10^{-13}$.

### 2.4 Group Concentration Caps, Multi-Day Glidepath & Hard 1-Way Turnover Bisection (`solve_kkt_section`)

```mermaid
flowchart TB
    IN["Inputs: alpha, h_prev, lb, ub, group_ids, KktSolveParams"] --> CASH{"All-cash LO day? (|S|<=1e-12, lb==0, ub>=0)"}
    CASH -- "Yes" --> ZERO["Return exact 0 vector"]
    CASH -- "No" --> GLIDE["Group Glidepath: relax eff_ind_cap if initial excess > max_turnover_1way"]
    GLIDE --> INNER["solve_with_ind_cap(lam_eff): Projected Dual Subgradient Ascent (<=60 iters, warm-started nu)"]
    INNER --> TO{"max_turnover_1way exceeded by > 1e-4?"}
    TO -- "No" --> DUST
    TO -- "Yes" --> BISEC["1D Bracket (<=30 doublings, <=1e8) + 20-step Bisection on lam_eff"]
    BISEC --> DUST{"min_pos_weight > 0 and S > 1e-9?"}
    DUST -- "No" --> OUT["Return optimal weights w*"]
    DUST -- "Yes" --> AF059["AF-059 Active-Set Dust Loop (<=16 rounds) -> Discrete Worst-Alpha Fallback -> Speck Cleanup"]
    AF059 --> OUT
```

1. **All-cash long-only short-circuit (AF-042)**: If $|S| \le 10^{-12}$, $\sum l_i \le 10^{-12}$, $\sum u_i^{\text{safe}} \ge -10^{-12}$, and every asset has $|l_i| \le 10^{-12}$ and $u_i^{\text{safe}} \ge -10^{-12}$, return exact $\mathbf{0}$ without disturbing market-neutral solves where $l_i < 0$ and $S = 0$.
2. **Smooth multi-day group-cap glidepath**:
   When `group_ids` is present and $c_{\text{grp}} < \max(S, 1.0) - 10^{-3}$, group IDs map deterministically via `BTreeMap<i64, usize>` to $g \in 0..G$. When a hard turnover cap $\tau_{\max}$ is also present, let initial excess $E_g = \max\!\big(\sum_{i \in g} w_i^{\text{prev}} - c_{\text{grp}},\; 0\big)$ and $T_{\text{grp}} = \sum_{g=0}^{G-1} E_g$. If $T_{\text{grp}} > \tau_{\max} + 10^{-6}$, compute forced box-clamp turnover:
   $$T_{\text{forced}} = \frac{1}{2} \sum_{i=0}^{n-1} \Big[\max(w_i^{\text{prev}} - u_i^{\text{safe}}, 0) + \max(l_i - w_i^{\text{prev}}, 0)\Big]$$
   remaining budget $T_{\text{avail}} = \max(\tau_{\max} - T_{\text{forced}}, 0)$, reduction fraction $\rho = \min\!\big(T_{\text{avail}} / \max(T_{\text{grp}}, 10^{-12}),\; 1.0\big)$, and relaxed per-group caps:
   $$c_g^{\text{eff}} = c_{\text{grp}} + (1 - \rho) E_g$$
   This guarantees feasibility by amortizing inherited group-cap breaches smoothly across consecutive sessions.
3. **Projected dual subgradient ascent for group caps (`solve_with_ind_cap`)**:
   Let $L_g = \sum_{i \in g} l_i$ and $U_g = \sum_{i \in g} u_i^{\text{safe}}$. If $\sum_g \min(\max(c_g^{\text{eff}}, L_g), U_g) \le S - 10^{-6}$, group caps cannot support $S$ and the unconstrained-group simplex solution is returned. Otherwise, initialize dual prices $\mu = \mathbf{0} \in \mathbb{R}_+^G$ and step size $\eta = \max(0.6\lambda, 0.5\gamma_1^{\text{eff}})$ and run up to **60 iterations**:
   - Compute per-group excess $v_g = 0$ if $L_g \ge c_g^{\text{eff}} - 10^{-6}$ else $\sum_{i \in g} w_i - c_g^{\text{eff}}$, and $v_{\max} = \max_g v_g$. Track the lowest-violation iterate `(best_h, best_viol)` and exit early when $v_{\max} \le 10^{-4}$.
   - **Adaptive step schedule with L1 dead-zone breakout**:
     - If `it > 0` and $v_{\max} \ge v_{\max}^{\text{prev}} - 10^{-7}$: increment `stall_cnt`; when $\gamma_1^{\text{eff}} > 0$, `stall_cnt <= 4`, and $|v_{\max} - v_{\max}^{\text{prev}}| < 10^{-9}$ (stalled inside the L1 dead-zone), **expand** $\eta \leftarrow \min(1.5\eta,\; 4\max(\lambda, \gamma_1^{\text{eff}}))$; otherwise **contract** $\eta \leftarrow 0.85\eta$.
     - Otherwise reset `stall_cnt = 0` and decay $\eta \leftarrow 0.96\eta$.
   - Project dual ascent $\mu_g \leftarrow \max(\mu_g + \eta v_g,\; 0)$, form shifted alpha $\tilde{\alpha}_i = \alpha_i - \mu_{g(i)}$, and re-solve `solve_l1_capped_simplex_into` warm-started with the previous $\nu^*$. Return the lower-violation of the final iterate and `best_h`.
4. **Hard 1-way turnover cap via 1D bisection on effective $\gamma_1$**:
   Define $\tau(w) = \frac{1}{2}\|w - w^{\text{prev}}\|_1$. Adding the convex constraint $\tau(w) \le \tau_{\max}$ introduces a scalar Lagrange multiplier $\kappa \ge 0$ equivalent to raising the effective L1 penalty to $\gamma_1^{\text{eff}} = \gamma_1 + \kappa / 2$, and $\tau(w^*(\gamma_1^{\text{eff}}))$ is monotonically non-increasing in $\gamma_1^{\text{eff}}$.
   - Evaluate $w(\gamma_1)$; return immediately if $\tau(w(\gamma_1)) \le \tau_{\max} + 10^{-4}$.
   - **Exponential upper bracket** (up to **30 doublings**, ceiling $10^8$): seed $\gamma_{\text{lo}} = \gamma_1$ and $\gamma_{\text{hi}} = \max\!\big(2\gamma_1,\; 0.05\max(\lambda, \alpha_{\max} - \alpha_{\min}, 1.0),\; 10^{-2}\big)$; double $\gamma_{\text{hi}}$ until $\tau(w(\gamma_{\text{hi}})) \le \tau_{\max}$ (if unbracketed at $10^8$, return $w(\gamma_{\text{hi}})$).
   - **20 bisection steps** on $[\gamma_{\text{lo}}, \gamma_{\text{hi}}]$ preserving $\tau(w(\gamma_{\text{hi}})) \le \tau_{\max}$, returning $w(\gamma_{\text{hi}})$.

### 2.5 AF-059 Active-Set Dust Elimination & Discrete Worst-Alpha Fallback

Shared internally (`pub(crate)`) by both `kkt::solve_kkt_section` and `qp::solve_research_qp` whenever `min_pos_weight > 0.0` and $S > 10^{-9}$ (`DUST_ZERO_EPS` $\epsilon_0 = 10^{-9}$). A non-lower-bound-locked asset ($l_i < \epsilon_0$) is a **dust entry** iff $\epsilon_0 < w_i < w_{\min} - \epsilon_0$.

1. **Phase 1 — Iterative Active-Set Fixed-Point Elimination (up to 16 rounds)**:
   A candidate $w$ is accepted immediately when it has zero dust entries, $|\sum_i w_i - S| \le 10^{-6}$, and (if capped) $\tau(w) \le \tau_{\max}^{\text{eff}} + 10^{-4}$ (with $\tau_{\max}^{\text{eff}} = \max(\tau_{\max}, \tau(w^{(0)}))$ in `kkt`). Otherwise, partition dust entries with $l_i^{\text{cur}} < \epsilon_0$ into three buckets:
   - **Unreachable upper bound** ($u_i^{\text{cur}} < w_{\min} - \epsilon_0$): block ($u_i^{\text{cur}} \leftarrow l_i^{\text{cur}}$) whenever $\sum u^{\text{cur}} - (u_i^{\text{cur}} - l_i^{\text{cur}}) \ge S - 10^{-6}$.
   - **Fresh dust** ($w_i^{\text{prev}} \le \epsilon_0$): sort ascending by $(\alpha_i, i)$, let $M_{\text{fresh}} = \sum_{i \in \text{fresh}} w_i$, retain at most $\lfloor M_{\text{fresh}} / w_{\min} \rfloor$ highest-alpha candidates to absorb the fresh mass in full lots, and block the lowest-alpha $\max(|\text{fresh}| - \text{max\_keep}, 1)$ entries while $\sum u^{\text{cur}} \ge S - 10^{-6}$.
   - **Incumbent dust** ($w_i^{\text{prev}} > \epsilon_0$): sort ascending by $(\alpha_i, i)$. Full-exit ($u_i^{\text{cur}} \leftarrow l_i^{\text{cur}}$) if both $\sum u^{\text{cur}}$ permits and cumulative forced-exit sell mass $+ w_i^{\text{prev}} \le \tau_{\max}^{\text{eff}} + 10^{-6}$; otherwise pin upward ($l_i^{\text{cur}} \leftarrow \max(\min(w_{\min}, u_i^{\text{cur}}), l_i^{\text{cur}})$) if $\sum l^{\text{cur}} + \Delta l \le S + 10^{-6}$ and per-group lower-bound sum $+ \Delta l \le c_g^{\text{eff}} + 10^{-6}$.
   - Re-solve the underlying solver on `(lb_cur, ub_cur)`; halt if no bound changed, the solver errored, or turnover exceeded $\tau_{\max}^{\text{eff}} + 10^{-4}$.
2. **Phase 2 — Deterministic Discrete Worst-Alpha Turnover-Budgeted Fallback (`discrete_dust_free_fallback`)**:
   Runs whenever Phase 1 leaves residual dust or infeasibility, preventing cash-drain spirals:
   - **Step 0 (Clamp)**: $w_i = \operatorname{safe\_clamp}(w_i^{\text{prev}}, l_i, u_i^{\text{safe}})$, snapping $w_i \le \epsilon_0$ on $l_i \le \epsilon_0$ to `0.0`.
   - **Step 1 (Pre-existing dust)**: zero unreachable incumbents ($u_i^{\text{safe}} < w_{\min} - \epsilon_0$); sort remaining dust descending by $\alpha_i$ and top up to $w_{\min}$ if portfolio is in deficit with sufficient box+group headroom, else exit to `0.0`.
   - **Step 2a/2b (Sum reconciliation, $\le 4n + 32$ steps)**:
     - Deficit ($S - \sum w > \epsilon_0$): buy highest-alpha eligible asset (active or new lot $\ge w_{\min}$, avoiding sub-$w_{\min}$ remainders when $S - \sum w \ge 2 w_{\min}$). For sub-$w_{\min}$ deficits with all active positions capped, borrow $w_{\min} - \text{deficit}$ from lowest-alpha donors with headroom above $\max(w_{\min}, l_d)$ to open one full lot.
     - Excess ($\sum w - S > \epsilon_0$): trim or fully exit the lowest-alpha reducible position without stranding it in $(0, w_{\min})$.
   - **Step 2c (Objective-improving discrete swaps, $\le 4n + 64$ steps)**:
     Maintaining $\sum w = S$ and $\|w - w^{\text{prev}}\|_1 \le 2\tau_{\max}$, evaluate the top-64 lowest-marginal-utility sellers ($\alpha_s - \lambda w_s$) against the top-64 highest-marginal-utility buyers ($\alpha_b - \lambda w_b$) across (A) exact 1D-optimal partial trim, (B) 1-to-1 full exit, and (C) 1-seller full exit split across multiple top buyers (among the worst 16 sellers), accepting the steepest decrease $\Delta \text{obj} < -10^{-9}$ under $\frac{\lambda}{2}\|w\|_2^2 - \alpha^\top w + \gamma_1\|w - w^{\text{prev}}\|_1$.
3. **Final speck cleanup (`clean_numerical_zero_specks`)**: zeros sub-$\epsilon_0$ noise on $l_i \le \epsilon_0$ and absorbs any $> 10^{-12}$ sum drift into the largest box-feasible holding.

---

## 3. Linearly Constrained Convex QP via Clarabel (`qp`)

### 3.1 Strictly Polyhedral Conic Geometry (`ZeroConeT` + `NonnegativeConeT` Only)

Every Clarabel model in `alfars-book` (`qp::solve_research_qp`, `controls::solve_projected_long_only_controls`, and quarantined `legacy::neutral_qp::optimize_neutral`) formulates a **linearly constrained convex quadratic program** in Clarabel's canonical conic standard form:

$$\min_{z \in \mathbb{R}^d,\; s \in \mathbb{R}^m} \; \frac{1}{2} z^\top P z + q^\top z \qquad \text{s.t.} \qquad A z + s = b, \quad s \in \mathcal{K}$$

with **strictly polyhedral cones**:

$$\mathcal{K} = \{0\}^{m_{\text{eq}}} \times \mathbb{R}_+^{m_{\text{ineq}}} \;\equiv\; \big[\,\texttt{ZeroConeT}(m_{\text{eq}}),\; \texttt{NonnegativeConeT}(m_{\text{ineq}})\,\big]$$

encoding exact linear equalities $A_{\text{eq}} z = b_{\text{eq}}$ ($s_{\text{eq}} = 0$) followed by linear inequalities $A_{\text{ineq}} z \le b_{\text{ineq}}$ ($s_{\text{ineq}} = b_{\text{ineq}} - A_{\text{ineq}} z \ge 0$). **Zero `SecondOrderConeT` cones exist anywhere in `alfars-book`.**

### 3.2 Objective, Variable Blocks & Upper-Triangular CSC Assembly (`solve_research_qp`)

`solve_research_qp` supports `ResearchQpMode::{LongOnly, MarketNeutral}` plus directional `Signed` mode (`enforce_target_sum = false` with optional `net_bounds = Some((lo, hi))`, AF-129), minimizing with exact $\frac{1}{2}$ scaling matching `kkt`:

$$\min_{w \in \mathbb{R}^n} \; \frac{\lambda_r}{2} (w - \tilde{w}_b)^\top \Sigma (w - \tilde{w}_b) + \frac{\lambda_2}{2} \|w - \tilde{w}_b\|_2^2 + \frac{\gamma_2}{2} \|w - w^{\text{prev}}\|_2^2 - \alpha^\top w + \gamma_1 \|w - w^{\text{prev}}\|_1$$

where $\lambda_r = \texttt{risk\_aversion} \ge 0$, $\lambda_2 = \texttt{regularization\_l2} \ge 0$, $\gamma_1 = \texttt{turnover\_l1} \ge 0$, $\gamma_2 = \texttt{turnover\_l2} \ge 0$, and the active-risk anchor is $\tilde{w}_b = w_b$ when `active_risk == true && benchmark_weights.is_some()` else $\mathbf{0}$ (AF-128).

**Decision vector layout $z \in \mathbb{R}^d$**:

| Block | Slice | Condition | Purpose |
|---|---|---|---|
| $w$ | $[0, n)$ | Always | Portfolio weights |
| $u$ | $[u_{\text{off}}, u_{\text{off}} + n)$ | `need_u`: $\gamma_1 > 0 \vee \texttt{max\_turnover\_1way.is\_some()}$ | L1 turnover epigraph slacks $u_i \ge |w_i - w_i^{\text{prev}}|$ |
| $v$ | $[v_{\text{off}}, v_{\text{off}} + n)$ | `need_v`: $\texttt{gross\_limit.is\_some()} \wedge (\texttt{MarketNeutral} \vee \neg\texttt{enforce\_target\_sum})$ | Gross leverage epigraph slacks $v_i \ge |w_i|$ |

Total variables: $d = n \cdot (1 + \mathbf{1}_{\text{need\_u}} + \mathbf{1}_{\text{need\_v}}) \in \{n, 2n, 3n\}$.

**Upper-triangular CSC Hessian $P \in \mathbb{S}_+^d$** (strictly `row <= col`, column-sorted row indices, zero entries omitted; $u$ and $v$ columns have 0 entries in $P$):
Let $d_{\text{extra}} = \lambda_2 + \gamma_2$.

| `ResearchQpCovariance` | Upper-Triangular Entries ($0 \le r \le c < n$) | Max $\text{nnz}(P)$ |
|---|---|---|
| `None` | $P_{cc} = d_{\text{extra}}$ (if $> 0$) | $n$ |
| `Diagonal(v)` | $P_{cc} = \lambda_r \max(v_c, 0) + d_{\text{extra}}$ (if $> 0$) | $n$ |
| `Dense(Σ)` | $P_{rc} = \lambda_r \cdot \frac{1}{2}(\Sigma_{rc} + \Sigma_{cr}) + \delta_{rc} d_{\text{extra}}$ (if $\ne 0$) | $n(n + 1)/2$ |

**Linear objective vector $q \in \mathbb{R}^d$**:
- Weight block ($i \in 0..n$):
  $$q_i = -\alpha_i - \gamma_2 w_i^{\text{prev}} - \mathbf{1}_{\text{active\_risk}} \Big(\lambda_2 w_{b, i} + \lambda_r (\Sigma w_b)_i\Big)$$
  where $(\Sigma w_b)_i$ uses $\max(v_i, 0) w_{b, i}$ for `Diagonal`, exact symmetrized $\sum_j \frac{1}{2}(\Sigma_{ij} + \Sigma_{ji}) w_{b, j}$ for `Dense`, and $0$ for `None`.
- Turnover epigraph block (if `need_u && turnover_l1 > 0`): $q_{u_{\text{off}} + i} = \gamma_1$.
- Gross epigraph block (if `need_v`): $q_{v_{\text{off}} + i} = 0$.

**Effective box-bound intersection (AF-128)**:
When `max_active_weight = Some(δ)` and `benchmark_weights = Some(w_b)`:

$$l_i^{\text{eff}} = \max(l_i,\; w_{b, i} - \delta), \qquad u_i^{\text{eff}} = \min(u_i^{\text{safe}},\; w_{b, i} + \delta)$$

Rejects fail-closed with `FeasibilityError::InfeasibleSet` if any $l_i^{\text{eff}} > u_i^{\text{eff}} + \texttt{BOX\_BOUND\_TOL}$.

### 3.3 Exact Constraint Matrix $A$, RHS $b$ & Cone Partitioning

Let $G$ be the number of distinct sorted groups (`BTreeMap<i64, usize>`), $K = \texttt{n\_styles}$, and $w_{b, i} := 0$ when `benchmark_weights` is `None`.

| Order | Cone | Constraint | Matrix Row(s) in $A z \mathrel{\{=,\le\}} b$ | Row Count |
|---|---|---|---|---|
| 1 | `ZeroConeT` | Net exposure equality (`enforce_target_sum`) | $\sum_{i=0}^{n-1} w_i = S$ | $0$ or $1$ |
| 2 | `ZeroConeT` | Group neutrality (`group_neutral && G > 0`) | $\sum_{i \in g} w_i = \sum_{i \in g} w_{b, i}$ | $G$ |
| 3 | `ZeroConeT` | Style neutrality (`style_neutral && K > 0`) | $\sum_{i=0}^{n-1} X_{i, k} w_i = \sum_{i=0}^{n-1} X_{i, k} w_{b, i}$ | $K$ |
| 4 | `NonnegativeConeT` | Effective box bounds | $-w_i \le -l_i^{\text{eff}}$, $\quad w_i \le u_i^{\text{eff}}$ | $2n$ |
| 4b | `NonnegativeConeT` | Directional net bounds (`!enforce_target_sum`, `net_bounds`) | $-\sum w_i \le -\text{lo}$, $\quad \sum w_i \le \max(\text{hi}, \text{lo})$ | $0$ or $2$ |
| 5 | `NonnegativeConeT` | Group caps (`!group_neutral`, `max_group_weight = Some(c)`) | `LongOnly`: $\sum_{i \in g} w_i \le \max(c, \sum_{i \in g} l_i^{\text{eff}})$ (`G` rows); `MarketNeutral`: $\pm\sum_{i \in g} w_i \le c \pm \sum_{i \in g} w_{b, i}$ (`2G` rows) | $G$ or $2G$ |
| 6 | `NonnegativeConeT` | Style tolerance bands (`!style_neutral`, `style_bounds = Some(δ)`) | $\pm \sum_{i=0}^{n-1} X_{i, k} w_i \le \delta_k \pm \sum_{i=0}^{n-1} X_{i, k} w_{b, i}$ | $2K$ |
| 7a | `NonnegativeConeT` | L1 turnover epigraph (`need_u`) | $w_i - u_i \le w_i^{\text{prev}}$, $\quad -w_i - u_i \le -w_i^{\text{prev}}$ | $2n$ |
| 7b | `NonnegativeConeT` | Hard 1-way turnover cap (`max_turnover_1way = Some(τ)`) | $\sum_{i=0}^{n-1} u_i \le 2\tau$ | $0$ or $1$ |
| 8a | `NonnegativeConeT` | Gross leverage epigraph (`need_v`) | $w_i - v_i \le 0$, $\quad -w_i - v_i \le 0$ | $2n$ |
| 8b | `NonnegativeConeT` | Gross leverage cap (`need_v`, `gross_limit = Some(L)`) | $\sum_{i=0}^{n-1} v_i \le L$ | $1$ |

### 3.4 Zero-Optimal Short-Circuits, Post-Solve Dust Cleanup & Shared Clarabel Kernel

1. **Zero-optimal short-circuits (`iterations = 0`, skipping Clarabel)**:
   - **AF-042 all-cash long-only**: `LongOnly`, `enforce_target_sum`, $|S| \le 10^{-12}$, all $|l_i^{\text{eff}}| \le 10^{-12}$, all $u_i^{\text{eff}} \ge -10^{-12}$, and no group/style neutrality $\implies$ return $\mathbf{0}$.
   - **AF-117 provably zero-optimal**: $\|\alpha\|_\infty \le 10^{-12}$, $\|w^{\text{prev}}\|_\infty \le 10^{-12}$, no active-risk pull (`!active_risk`, $\|w_b\|_\infty \le 10^{-12}$, or $\lambda_r = \lambda_2 = 0$), net constraint permits $0$, $\mathbf{0} \in [l^{\text{eff}}, u^{\text{eff}}]$, and recomputed max constraint residual at $\mathbf{0}$ is $\le 10^{-12}$ $\implies$ return $\mathbf{0}$.
2. **Post-solve cleanup pipeline**:
   - **AF-059 dust pass**: when `LongOnly && enforce_target_sum && min_pos_weight > 0 && S > 1e-9`, invokes `kkt::enforce_min_pos_weight_active_set` with $\lambda_{\text{eff}} = \lambda_2 + \gamma_2$, $\gamma_1 = \texttt{turnover\_l1}$, and a re-solve closure wrapping `solve_research_qp_once`.
   - **AF-116 negative epsilon dust clamping & simplex re-projection**: let $\epsilon_{\text{clamp}} = \max(10 \cdot \texttt{solver\_tol},\; 10^{-9})$. Any $w_i \in [-\epsilon_{\text{clamp}}, 0)$ with $l_i^{\text{eff}} \ge 0$ is snapped to `+0.0` (eliminating `-0.0`). If any entry was clamped and `enforce_target_sum`, re-project onto the bounded simplex via `numerics::project_box_simplex` (locking zeroed dust slots to `proj_ub[i] = 0` when `min_pos_weight > 0`; projecting group-by-group onto $\sum_{i \in g} w_{b, i}$ when `group_neutral && !style_neutral`, else globally onto $S$).
   - **AF-117 numerical dust snapping**: if $\mathbf{0} \in [l^{\text{eff}}, u^{\text{eff}}]$, $\|w\|_\infty < \epsilon_{\text{clamp}}$, and residual at $\mathbf{0} \le \epsilon_{\text{clamp}}$, return exact $\mathbf{0}$; otherwise zero individual entries with $|w_i| < \min(\texttt{solver\_tol}, 10^{-9})$ (where $0 \in [l_i^{\text{eff}}, u_i^{\text{eff}}]$) only if the recomputed max constraint residual stays $\le \max(\text{cur\_res}, \epsilon_{\text{clamp}})$.
3. **Shared Clarabel CSC / Settings / Solve Kernel (`qp` → `controls` & `legacy::neutral_qp`)**:
   Under ADR-013, all Clarabel construction and execution converge onto core `qp` (eliminating four duplicated Clarabel wrappers):
   - Common deterministic settings: `direct_solve_method = "qdldl"`, `max_threads = 1`, `verbose = false`, bounded `max_iter` (`<= 1_000_000`), and caller-specified `(tol_feas, tol_gap_abs, tol_gap_rel)` plus optional conditioning overrides used by `controls` (`presolve_enable = false`, `input_sparse_dropzeros = false`, `static_regularization_constant = 1e-10`).
   - `solve_research_qp` accepts `SolverStatus::Solved | SolverStatus::AlmostSolved`; `controls` and `legacy::neutral_qp` strictly require `SolverStatus::Solved` and independently recompute every constraint residual post-solve.

---

## 4. Complexity, Numerical Tolerances & Failure Modes

### 4.1 Time & Space Complexity

Let $n$ be the number of assets, $G$ groups, $K$ styles, and $d \in \{n, 2n, 3n\}$ Clarabel variables.

| Kernel | Time Complexity | Auxiliary Space |
|---|---|---|
| `numerics::project_box_simplex` | $O(n \log(1/\epsilon))$ ($\le 100$ bisection passes; $O(n)$ on fast paths) | $O(1)$ |
| `kkt::solve_l1_capped_simplex` | $O(n)$ (1–4 Newton steps warm-started; $\le 60$ cold) | $O(n)$ (0 inner allocs) |
| `kkt::solve_kkt_section` (group + turnover caps) | $O(n \cdot I_{\text{to}} \cdot I_{\text{grp}})$ ($I_{\text{to}} \le 50$, $I_{\text{grp}} \le 60$) | $O(n + G)$ |
| `kkt::enforce_min_pos_weight_active_set` | $\le 16$ re-solves; discrete fallback $O(n^2)$ worst-case (top-64 swap cap) | $O(n + G)$ |
| `qp::solve_research_qp` (`None` / `Diagonal`) | $O(I_{\text{ipm}} \cdot (n(K + 1) + G^2))$ sparse QDLDL | $O(n(K + 1) + G)$ |
| `qp::solve_research_qp` (`Dense` $\Sigma$) | $O(I_{\text{ipm}} \cdot n^3)$ dense KKT factorization ($I_{\text{ipm}} \approx 15\text{--}40$) | $O(n^2 + nK)$ |

### 4.2 Tolerances & Failure Modes

| Condition | Error / Behavior | Exact Threshold / Rule |
|---|---|---|
| Vector length mismatch, non-finite inputs, negative penalties, `gamma <= 0`, `solver_tol <= 0` | `FeasibilityError::Declaration` | Checked before solver construction |
| Box-bound inversion $l_i > u_i$ | `FeasibilityError::Declaration` (or `InfeasibleSet` after active-weight tightening) | Strict threshold `BOX_BOUND_TOL = 1e-12`; inversions $\le 10^{-12}$ collapse to $u_i^{\text{safe}} = \max(u_i, l_i)$ |
| Clarabel `PrimalInfeasible`, `DualInfeasible`, `MaxIterations`, `NumericalError`, or non-finite output | `FeasibilityError::InfeasibleSet` | Rejects fail-closed; never silently returns degraded weights |
| `kkt` sum-equality convergence | Converged dual root $\nu^*$ | $|S(\nu^*) - S| \le 10^{-13}$ or bracket span $\le 10^{-14}(1 + \max(|\nu_{\text{lo}}|, |\nu_{\text{hi}}|))$ |
| `kkt` group-cap / turnover-cap tolerance | Dual ascent & bisection stopping thresholds | Group excess $\le 10^{-4}$; turnover cap $\le \tau_{\max} + 10^{-4}$ |
| `qp` default interior-point tolerance | `DefaultSettingsBuilder` | `solver_tol = 1e-8`, `solver_max_iter = 200`, `tol_feas = tol_gap_abs = tol_gap_rel = solver_tol` |
| `qp` vs. `kkt` cross-solver parity | Identical convex program ($\Sigma = 0, \gamma_2 = 0$) | `atol <= 1e-6` on unconstrained-group L1-box-simplex weights (see [prep-heuristic-and-qp-oracle.md](./prep-heuristic-and-qp-oracle.md#3-independent-offline-pure-numpy-reference-oracle-contract-qp_optimizer_oraclepy)) |
