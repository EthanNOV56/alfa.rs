# `alfars-finmath` Financial & Mathematical Models Reference

> Crate: **`alfars-finmath`** · Architecture: [alfars-finmath.md](../architecture/modules/l0/alfars-finmath.md) · Specification: [alfars-finmath.md](../specifications/l0/alfars-finmath.md)

This reference document records the financial mathematics formulations, numerical convergence safeguards, and independent reference oracle tolerances for the scalar pricing and statistical solvers in `alfars-finmath`.

## Universal Numerical Guarantees

Every solver enforces three cross-cutting numerical invariants:
1. **Zero `±Inf` and zero panics**: Non-finite inputs, domain/no-arbitrage violations, singular Jacobians, and non-convergent iterations deterministically evaluate to `f64::NAN`.
2. **Stage-1 / Stage-2 bit-exact parity**: `alfars-data` (Stage-1 `DataSpec`) and `alfars-expr` (Stage-2 DSL) call the exact same `libm`-backed scalar kernels.
3. **Fail-closed post-solve verification**: Iterative root-finders verify finite residuals before accepting a root rather than returning unchecked final iterates.

---

## 1. Probability Distributions (`dist.rs`)

### 1.1 Standard Normal CDF & PDF (`norm_cdf`, `norm_pdf`)
- **Formulation**:
  $$\Phi(x) = \frac{1}{2}\,\operatorname{erfc}\!\left(-\frac{x}{\sqrt{2}}\right), \qquad \phi(x) = \frac{1}{\sqrt{2\pi}}\,e^{-x^2/2}$$
- **Numerical stability**: Computing $\Phi(x)$ via `libm::erfc` instead of `0.5 * (1.0 + erf(x / sqrt(2)))` avoids catastrophic cancellation in the far left tail ($x \ll 0$), preserving relative precision down to subnormal probabilities.
- **Complexity**: $O(1)$ time, $O(1)$ space.

### 1.2 Standard Normal Inverse CDF (`norm_inv_scalar`)
- **Algorithm**: **Acklam's piecewise rational approximation** over three regions ($p < 0.02425$, $0.02425 \le p \le 0.97575$, $p > 0.97575$) yielding initial error $\lesssim 1.15 \times 10^{-9}$, refined by **one tail-accurate Halley step** against `norm_cdf`/`norm_pdf`:
  $$e = \begin{cases} \Phi(x) - p, & p \le \tfrac{1}{2} \\ (1 - p) - \Phi(-x), & p > \tfrac{1}{2} \end{cases}, \qquad u = \frac{e}{\phi(x)}, \qquad x_1 = x - \frac{u}{1 + \tfrac{1}{2} x u}$$
  guarded by $\phi(x) > 0$ and $|1 + \tfrac{1}{2} x u| > 10^{-12}$. Using the upper-tail complement $(1 - p) - \Phi(-x)$ for $p > 0.5$ avoids catastrophic cancellation near $1.0$ when dividing by small $\phi(x)$.
- **Precision**: Near IEEE-754 double machine precision ($< 10^{-13}$ vs. `scipy.stats.norm.ppf` across both tails and interior).
- **Complexity**: $O(1)$ time, $O(1)$ space.

### 1.3 Student-$t$ CDF (`student_t_cdf_scalar`)
- **Formulation**: For $x \ne 0$ and $\nu > 0$,
  $$z = \frac{\nu}{\nu + x^2}, \qquad 1 - z = \frac{x^2}{\nu + x^2}, \qquad F_t(x;\nu) = \begin{cases} 1 - \tfrac{1}{2} I_z(\nu/2,\, 1/2), & x > 0 \\ \tfrac{1}{2} I_z(\nu/2,\, 1/2), & x < 0 \end{cases}$$
- **Numerical safeguards**:
  - **Complement preservation**: Passes both $z$ and $1 - z = x^2 / (\nu + x^2)$ explicitly into `reg_inc_beta_complement`, avoiding catastrophic cancellation in $1 - z$ when $x^2 \ll \nu$.
  - **Modified Lentz continued fraction (`betacf`)**: Symmetry-switched at $x < (a + 1)/(a + b + 2)$ for rapid convergence (`MAX_ITER = 200`, `EPS = 3e-15`, denominator floor `FPMIN = 1e-300`).
  - **Large-$\nu$ asymptotic switch**: For $\nu > 10^8$, delegates directly to `norm_cdf(x)` to avoid `lgamma` cancellation and slow continued-fraction convergence.
- **Complexity**: $O(\text{iter}) \le 200$ steps, $O(1)$ space.

---

## 2. Option Pricing, Greeks & Implied Volatility (`option.rs`)

### 2.1 Black-Scholes-Merton & Black-76 Closed-Form Pricing / Greeks
- **BSM with continuous yield $q$**:
  $$d_1 = \frac{\ln(S/K) + (r_f - q + \tfrac{1}{2}\sigma^2)\tau}{\sigma\sqrt{\tau}}, \qquad d_2 = d_1 - \sigma\sqrt{\tau}$$
  Call: $S e^{-q\tau}\Phi(d_1) - K e^{-r_f\tau}\Phi(d_2)$; Put: $K e^{-r_f\tau}\Phi(-d_2) - S e^{-q\tau}\Phi(-d_1)$. At exact expiry $\tau = 0$, returns intrinsic payoff $\max(\pm(S - K), 0)$.
- **Black-76 lognormal forward**: $d_1 = \frac{\ln(F/K) + \tfrac{1}{2}\sigma^2\tau}{\sigma\sqrt{\tau}}$, discounted by $e^{-r_f\tau}$.
- **Complexity**: $O(1)$ time, $O(1)$ space.

### 2.2 Safeguarded Newton-Bisection Implied Volatility (`bs_implied_vol_*`, `black76_iv_scalar`)
- **Pre-checks (fail-closed to `NaN`)**:
  - Strict European no-arbitrage bounds:
    - BSM Call: $\max(S e^{-q\tau} - K e^{-r_f\tau}, 0) < P < S e^{-q\tau}$
    - BSM Put: $\max(K e^{-r_f\tau} - S e^{-q\tau}, 0) < P < K e^{-r_f\tau}$
    - Black-76: analogous forward bounds discounted by $e^{-r_f\tau}$.
  - Endpoint bracket verification: $P(\sigma_{\min}) \le P \le P(\sigma_{\max})$ (exact endpoint hits within `1e-12 * min(P, 1.0)` return $\sigma_{\min}$ or $\sigma_{\max}$ immediately).
- **Initial guess**: Time-value Brenner-Subrahmanyam approximation $\sigma_0 = \sqrt{2\pi/\tau} \cdot (P - \text{intrinsic}) / (S e^{-q\tau})$, clamped strictly inside $(\text{lo}, \text{hi})$.
- **Iteration (max 64 steps)**:
  - Monotone bracket tightening: $f(\sigma) = P_{\text{model}}(\sigma) - P$; $f < 0 \Rightarrow \text{lo} \leftarrow \sigma$, else $\text{hi} \leftarrow \sigma$.
  - **Safeguarded Newton step**: If vega $\mathcal{V} > 10^{-14}$ and $\sigma_{\text{cand}} = \sigma - f/\mathcal{V} \in (\text{lo}, \text{hi})$, take Newton step (quadratic convergence); otherwise bisect $\tfrac{1}{2}(\text{lo} + \text{hi})$ (guaranteed linear convergence even deep ITM/OTM where vega underflows).
  - **Stopping rule**: $|f| \le 10^{-11} \cdot \min(P, 1.0)$ (or $10^{-11}$ for `bs_implied_vol_scalar` / `black76_iv_scalar`) or $\text{hi} - \text{lo} \le 10^{-10}$.
- **Complexity**: Typically 4–8 iterations (worst-case 64), $O(1)$ space.

### 2.3 Bachelier Normal Implied Volatility (`bachelier_iv_scalar`)
- **Formulation** (supports $F, K \le 0$):
  $$P = D\Bigl(s(F - K)\Phi(sd) + \sigma_N\sqrt{\tau}\,\phi(d)\Bigr), \qquad d = \frac{F - K}{\sigma_N\sqrt{\tau}}, \qquad \mathcal{V}_N = D\sqrt{\tau}\,\phi(d)$$
- **Dynamic bracketing**: Since normal volatility is scale-dependent (unlike lognormal percentage vol), the solver starts from $\text{lo} = 10^{-12}\cdot\text{scale}$ and $\text{hi} = \sqrt{2\pi}(P - \text{intrinsic})/(D\sqrt{\tau})$, doubling $\text{hi}$ up to 40 times until $P(\text{hi}) \ge P$, then runs safeguarded Newton-bisection for up to 80 iterations to relative tolerance $10^{-11}$.
- **Complexity**: $\le 40$ bracket expansions + $\le 80$ root iterations, $O(1)$ space.

---

## 3. Fixed Income & Cashflows (`fixed_income.rs`)

### 3.1 Bond YTM / YTP (`bond_ytm_scalar_with_inclusive`)
- **Continuous-rate root formulation**:
  $$\text{PV}(r) = R e^{-rT} + \sum_{j=0}^{n_c - 1} c\,e^{-r(t_0 + j)} = P$$
  with $m = \lceil T \rceil$, $t_0 = T - (m - 1) \in (0, 1]$, and $n_c = m - 1$ if `redemption_inclusive` (e.g., China CB redemption/put prices including final coupon), else $n_c = m$.
  When annual effective compounding is requested (`continuous == false`), the continuous root $r$ is mapped via `r.exp_m1()` ($e^r - 1$) to avoid precision loss near $r = 0$.
- **Numerical safeguards**:
  - **Zero-coupon closed form**: When no coupons remain, $r = \ln(R/P)/T$ directly.
  - **Extreme-maturity closed-form geometric series ($n_c > 256$)**: Avoids $O(n_c)$ loop cost by summing $\sum_{j=0}^{n_c - 1} e^{-r j}$ analytically, with a 2nd-order Taylor expansion for $|r| < 10^{-8}$ to avoid $0/0$ cancellation in $(1 - q^{n_c})/(1 - q)$.
  - **Overflow-safe adaptive bracketing**: Lower bound initialized at $\max(-5, -500/T)$ so $e^{-rT}$ never overflows, expanded up to 8 doublings per side for distressed/short-maturity bonds, then solved via 64-iteration safeguarded Newton-bisection using the exact analytic derivative $\text{PV}'(r) < 0$ (stopping at $|f| \le 10^{-11}$ or $\text{hi} - \text{lo} \le 10^{-11}$).
- **Complexity**: $O(\min(n_c, 256) \cdot \text{iter})$ time, $O(1)$ space.

### 3.2 Arbitrary Schedule Cashflow IRR (`cashflow_irr_scalar`)
- **Formulation**: Solves $\sum_{k=1}^{m} CF_k (1 + y)^{-t_k} = P_{\text{dirty}}$ over $y \in (\text{low}, \text{high})$ with $\text{low} > -1$, strictly increasing $t_k > 0$, ignoring `(NaN, NaN)` padded slots and rejecting half-finite pairs.
- **Data structure & safeguards**:
  - **Zero-allocation stack fast path**: Schedules up to 64 cashflows stay in stack arrays `[f64; 64]`; larger schedules spill cleanly to a `Vec`.
  - **Exponent clamping**: Computes $(1 + y)^{-t_k} = \exp(\operatorname{clamp}(-t_k \ln(1 + y), -700, 700))$ to prevent overflow/underflow.
  - **Bisection + post-solve residual check**: Runs up to 80 bisection iterations (`1e-13` relative tol) and **must pass** a final relative residual gate $|\text{PV}(y) - P_{\text{dirty}}| / \max(P_{\text{dirty}}, 1) < 10^{-9}$ (catching non-monotone schedules or clamped-exponent artifacts).
- **Complexity**: $O(m \cdot 80)$ time; $O(1)$ heap space for $m \le 64$, $O(m)$ otherwise.

---

## 4. Convertible Bonds (`convertible.rs`)

### Tsiveriotis-Fernandes (1998) Split-Discounting Binomial Tree (`tf_binomial_cb_scalar`)
- **Lattice**: Cox-Ross-Rubinstein (CRR) recombining binomial tree with $N \in [1, 2000]$ steps, $\Delta t = \tau / N$, $u = e^{\sigma\sqrt{\Delta t}}$, $d = 1/u$, risk-neutral probability $p = (e^{r_f \Delta t} - d)/(u - d)$ validated strictly in $(0, 1)$.
- **Split-discounting recurrence**: Maintains two rolling arrays of length $N + 1$ — equity-like value $E_{i,j}$ (discounted at risk-free $e^{-r_f \Delta t}$) and credit-risky cash-only bond value $B_{i,j}$ (discounted at $e^{-(r_f + s)\Delta t}$):
  $$E_{\text{cont}} = e^{-r_f \Delta t}\bigl(p E_{i+1,j+1} + (1 - p) E_{i+1,j}\bigr), \qquad B_{\text{cont}} = e^{-(r_f + s)\Delta t}\bigl(p B_{i+1,j+1} + (1 - p) B_{i+1,j}\bigr) + c_{\text{step}}$$
  where $c_{\text{step}}$ accrues `face * coupon * dt * df_cs` per step (zeroed in the final year $t_i > \tau - 1$ when `final_coupon_included == true`).
- **Node clause priority (applied sequentially at every node $(i, j)$)**:
  1. **Windowed soft-trigger Call**: if callable at $t_i$, conversion value $\text{CV} \ge \text{call\_trigger\_cv}$, and $E + B > P_{\text{call}}$, forces conversion $(E, B) \leftarrow (\text{CV}, 0)$ when $\text{CV} \ge P_{\text{call}}$ else calls at $(0, P_{\text{call}})$.
  2. **Windowed Put**: if puttable at $t_i$, $E + B < P_{\text{put}}$, and $P_{\text{put}} \ge \text{CV}$, sets $(E, B) \leftarrow (0, P_{\text{put}})$.
  3. **American Early Conversion**: if $\text{CV} > E + B$, sets $(E, B) \leftarrow (\text{CV}, 0)$.
- **Exponent clamping**: Underlying tree exponents clamped to `[-700, 700]` to guarantee finite `exp()`.
- **Complexity**: $O(N^2)$ time, $O(N)$ memory ($2(N + 1)$ `f64`s).

---

## 5. Structural Credit (`credit.rs`)

### Merton (1974) / KMV Distance-to-Default (`merton_dd_scalar`)
- **Coupled $2 \times 2$ nonlinear system**:
  $$f_1(V, \sigma_V) = V\Phi(d_1) - D e^{-rT}\Phi(d_2) - E = 0, \qquad f_2(V, \sigma_V) = \sigma_V V \Phi(d_1) - \sigma_E E = 0$$
  returning $\text{DD} = \frac{\ln(V/D) + (r - \tfrac{1}{2}\sigma_V^2)T}{\sigma_V\sqrt{T}}$.
- **Solver strategy (max 100 iterations)**:
  - **Initial guess**: $V_0 = E + D e^{-rT}$, $\sigma_{V,0} = \operatorname{clamp}(\sigma_E E / V_0,\, 10^{-5},\, 5.0)$.
  - **Exact analytic $2 \times 2$ Jacobian Newton step** via Cramer's rule when $|\det J| > 10^{-18}$; falls back to a **safeguarded fixed-point update** when the Jacobian is near-singular.
  - **Feasibility-preserving backtracking line search** (up to 20 halvings): guarantees every accepted iterate satisfies $V > E$ and $\sigma_V > 10^{-8}$.
  - **Residual gate**: Converges at max relative residual $< 10^{-11}$; post-loop fallback verifies both relative residuals $< 10^{-10}$, else fails closed to `f64::NAN`.
- **Complexity**: Typically 5–12 iterations (worst-case 100), $O(1)$ space.

---

## 6. Verification Oracles & Acceptance Tolerances

| Solver Family | Independent Reference Oracle | Acceptance Tolerance | Active Test Coverage |
|---|---|---|---|
| `norm_cdf`, `norm_pdf`, `norm_inv_scalar`, `student_t_cdf_scalar` | `scipy.stats.norm`, `scipy.stats.t` | `abs <= 1e-12` (`norm_inv` `< 1e-13`; `t_cdf` `< 1e-11`) | `alfars-finmath` unit tests + `test_finmath_oracle.py` + `dataspec_panels.rs` + `expr_dsl_extended.rs` |
| `bs_*`, `bs_implied_vol_*`, `black76_iv_scalar`, `bachelier_iv_scalar` | Closed-form forward/inverse round-trip + `scipy.optimize.brentq` | Price/Greeks `<= 1e-12`; IV `<= 1e-9` | `alfars-finmath` unit tests + `test_finmath_oracle.py` + `dataspec_joins.rs` + `pricing_ops.rs` |
| `bond_ytm_scalar_with_inclusive`, `cashflow_irr_scalar` | `scipy.optimize.brentq` on exact discounted cashflow schedule | Yield/IRR `<= 1e-9` | `alfars-finmath` unit tests + `test_finmath_oracle.py` + `dataspec_panels.rs` + `expr_dsl_extended.rs` |
| `tf_binomial_cb_scalar` | Pure-Python reference Tsiveriotis-Fernandes CRR tree | Value `<= 1e-6` (matches AF-071 reference `125.998000`) | `alfars-finmath` unit tests + `test_finmath_oracle.py` + `dataspec_panels.rs` + `expr_dsl_extended.rs` |
| `merton_dd_scalar` | `scipy.optimize.root` / forward residual substitution $(f_1, f_2)$ | Residual `<= 1e-10`; DD `<= 1e-8` | `alfars-finmath` unit tests + `test_finmath_oracle.py` + `dataspec_panels.rs` + `expr_dsl_extended.rs` |
| Stage-1 (`alfars-data`) vs. Stage-2 (`alfars-expr`) parity | Bit-exact equality (`==` / `to_bits()`) | `0 ULP` (exact bit identity) | `test_finmath_oracle.py` + `dataspec_joins.rs` + `expr_dsl_extended.rs` |

> Independent Python SciPy oracle active in `py-alfars/tests/oracles/finmath_oracle.py` and gated via `py-alfars/tests/test_finmath_oracle.py`.
