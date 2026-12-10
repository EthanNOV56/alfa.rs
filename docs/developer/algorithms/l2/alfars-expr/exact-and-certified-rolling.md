# `alfars-expr` Exact Arithmetic, Certified 106-Bit Double-Double Rolling & Unified Kernel Layout Algorithms

> Layer: **L2 Pure-Compute Expression Plane (`alfars-expr`)** · Governing ADR: [ADR-010](../../../decisions/ADR-010-l2-pure-compute-expression-plane-decomposition.md) · Architecture: [alfars-expr.md](../../../architecture/modules/l2/alfars-expr.md)

This document specifies the exact arithmetic engines (`numerics::exact`), certified 106-bit Double-Double sliding-window algorithms with automatic per-window `BigInt` fallback (`numerics::dd`), $O(N)$ monotone-deque and order-statistic rolling kernels, strictly causal Gregorian/ISO calendar resampling (`kernels::calendar`), and the unified memory-layout strategy collapsing the 23 duplicated row-major vs. column-slice operator pairs across `kernels.rs` and `fast_rolling.rs` under `#![forbid(unsafe_code)]`.

---

## 1. Exact Arithmetic Foundations (`numerics::exact`)

Every finite IEEE-754 `binary64` (`f64`) value $v$ is an exact integer multiple of $2^{-1074}$:
$$v = (-1)^s \cdot m \cdot 2^{e_{\text{shift}}} \cdot 2^{-1074}$$
where for biased exponent $E = \lfloor (\text{bits} \gg 52) \rfloor \bmod 2^{11} \in [0, 2046]$ and 52-bit fraction $F$:
- **Subnormal ($E = 0$)**: $m = F \in [0, 2^{52} - 1]$, $e_{\text{shift}} = 0$.
- **Normal ($1 \le E \le 2046$)**: $m = 2^{52} + F \in [2^{52}, 2^{53} - 1]$, $e_{\text{shift}} = E - 1 \in [0, 2045]$.

`numerics::exact` exploits this exact dyadic structure across three zero-drift engines.

### 1.1 35-Limb Fixed Binary Superaccumulator (`EXACT_SUM_LIMBS = 35`)
Used for order-independent exact summation (`exact_finite_sum`), unweighted means (`exact_finite_mean`), and integer-weighted means (`exact_finite_weighted_mean`, e.g., `ts_decay_linear` / `ts_wma`):

```text
35 x u64 limbs = 2,240 fixed-point bits scaled by 2^-1074 (zero heap allocation, stack-resident)
┌───────────────────────────┬──────────────────────────┬──────────────────────────┐
│ Subnormal + Normal Span   │ Max Weighted Product Bit │ Guard Bits (Carry Head)  │
│ bits [0 .. 2097]          │ bits [2098 .. 2162]      │ bits [2163 .. 2239]      │
│ 2045 + 52 = 2097          │ 2045 + 53 + 64 = 2162    │ 77 guard bits (> 2^77)   │
└───────────────────────────┴──────────────────────────┴──────────────────────────┘
```

- **Bit-width proof**: The largest finite `f64` (`f64::MAX`) has $m = 2^{53} - 1$ and $e_{\text{shift}} = 2045$, occupying bits $[2045, 2097]$. With `EXACT_SUM_LIMBS = 35` ($35 \times 64 = 2{,}240$ bits):
  - Unweighted summation has $2{,}240 - 2{,}098 = 142$ guard bits above `f64::MAX` (cannot overflow for any in-memory array).
  - Weighted summation (`add_weighted_finite`) computes `u128::from(significand) * u128::from(weight)` (at most $53 + 64 = 117$ bits) and adds low/high 64-bit halves at `shift` and `shift + 64`, peaking at bit $2045 + 116 = 2161$ and leaving $78$ guard bits.
- **Dual signed accumulators (`positive`, `negative: [u64; 35]`)**:
  - Positive finite summands accumulate into `positive`; negative finite summands accumulate into `negative` via `add_shifted_significand` (128-bit shifted add + carry propagation).
  - Final signed magnitude is resolved once via `compare_limbs(&positive, &negative)` and `subtract_limbs` (equal → exact `+0.0`).
  - **Order-independence guarantee**: Because integer addition in `[u64; 35]` is strictly associative and commutative, any permutation of finite inputs produces the **bit-for-bit identical** sum.
- **Single-rounding IEEE-754 ties-to-even (`rounded_f64_from_exact_magnitude` & `rounded_f64_from_exact_ratio`)**:
  - Scans from limb `34` down for `highest_bit`.
  - If `highest_bit <= 51`: value is exact subnormal (`f64::from_bits(sign_bit | magnitude[0])`).
  - Otherwise sets `shift = highest_bit - 52`, extracts the 53-bit significand, tests `halfway = bit(shift - 1)` and `below_halfway = any_bit_below(shift - 1)`, and increments on `halfway && (below_halfway || (significand & 1) != 0)`. Carry-out (`significand == 1 << 53`) shifts right by 1 and increments `highest_bit`. Overflow (`unbiased_exponent + 1023 >= 0x7ff`) returns signed `±Inf`.
  - For means (`exact_finite_mean`, `exact_finite_weighted_mean`), `divide_limbs_by_u128` executes exact 2,240-step bit-by-bit restoring division yielding `(quotient: [u64; 35], remainder: u128)`, and `compare_twice_remainder(rem, div)` compares `rem` against `div - rem` without `2 * rem` overflow to break exact ties-to-even across both subnormal (`highest_bit <= 51`) and normal (`shift == 0` vs `shift > 0`, ORing `remainder != 0` into `below_halfway`) regimes.

### 1.2 Dynamic-Limb Exact Sliding Products (`ExactSlidingProduct`)
Rolling product `ts_product(x, w)` must remain immune to premature intermediate overflow/underflow (e.g., `[1e300, 1e300, 1e-300, 1e-300]` or `[1e300, 1e300, 0.0]` where naive floating-point produces `Inf * 0 = NaN` instead of `0.0`):
- **State**: `{ limbs: Vec<u64>, binary_exponent: i64, negative: bool, present: usize, zeros: usize, infinities: usize }`.
- **Arrival (`arriving = true`)**: XORs sign bit; increments `zeros`/`infinities` if exceptional; otherwise decomposes `|v| = significand * 2^{val_exp}` (`val_exp = -1074` if subnormal else `E - 1023 - 52`), calls `multiply_dynamic_limbs(&mut limbs, significand)` ($O(L_{\text{limbs}})$ carry pass), and adds `val_exp` to `binary_exponent`.
- **Expiration (`arriving = false`)**: Always keeps finite `limbs` current even while `zeros > 0` or `infinities > 0` (since the exceptional element can later expire from the window). Calls `divide_dynamic_limbs_exact(&mut limbs, significand)` (exact high-to-low division with zero remainder; trims trailing zero limbs) and subtracts `val_exp` from `binary_exponent`.
- **Emission (`value()`)**: Zero-precedence (`zeros > 0` → `±0.0`, even if `infinities > 0`), else `infinities > 0` → `±Inf`, else `rounded_f64_from_exact_product(&limbs, binary_exponent, negative)` with exact ties-to-even rounding across normal and subnormal ranges.
- **Prefix fast path (`w >= x.len()`)**: When no element expires, omits division entirely and maintains one growing product across the series.
- **Exact SMA recurrence (`exact_sma_step`)**: Evaluates $\alpha x_t + (1 - \alpha) y_{t-1} = \alpha x_t + y_{t-1} - \alpha y_{t-1}$ as three exact dynamic-limb product terms shifted onto `min(exponents)`, accumulated into positive/negative dynamic limb vectors, and rounded once.

### 1.3 `BigInt` / `BigUint` Exact Dyadic Moments (`exact.rs`)
For second-order moments (variance, std, covariance, correlation, linear regression) where catastrophic cancellation $n \sum x_i^2 - (\sum x_i)^2$ can destroy all 53 bits of IEEE-754 precision:
- **`finite_binary_integer(v: f64) -> BigInt`**: Encodes finite `f64` as exact signed integer $X = v \cdot 2^{1074}$.
- **`ExactDyadicMoments`**: Maintains `(count, sum: BigInt, sum_squares: BigInt)` with $O(1)$ `push` / `remove`. Computes exact nonnegative centered numerator:
  $$A = n \sum_{i=1}^n X_i^2 - \left(\sum_{i=1}^n X_i\right)^2 \ge 0 \quad (\text{scale } 2^{-2148})$$
- **`ExactDyadicBivariateMoments`**: Extends with `y: ExactDyadicMoments` and `sum_products: BigInt`, supplying exact cross numerator:
  $$C = n \sum_{i=1}^n X_i Y_i - \left(\sum_{i=1}^n X_i\right)\left(\sum_{i=1}^n Y_i\right) \quad (\text{scale } 2^{-2148})$$
- **Single-rounding exact ratio & square-root ratio (`rounded_f64_from_big_ratio`, `rounded_f64_from_big_sqrt_ratio`)**:
  - Determines exact binary exponent via `floor_log2_ratio(num, den, binary_exponent)` using `num.bits() - den.bits()` plus one shifted comparison.
  - Shifts numerator or denominator so the unit in the last place aligns with integer `1` (`binary_exponent - (exp - 52)` for normal, `binary_exponent + 1074` for subnormal).
  - **Ratio rounding (`round_ratio_to_integer`)**: Computes `(q, r) = div_rem`, rounding ties-to-even via `(2r).cmp(&den)`.
  - **Square-root rounding (`round_sqrt_ratio_to_integer`)**: Computes $r = \lfloor \sqrt{\lfloor N / D \rfloor} \rfloor$ via `BigUint::sqrt()`, then compares exact midpoint square without floating-point error:
    $$4 N \;\lessgtr\; D \cdot (2r + 1)^2$$
    incrementing $r$ on strictly greater, or equal when $r$ is odd—guaranteeing **exact IEEE-754 correctly rounded square roots** for `std` (at exponent `-2148`, denominator $n(n-1)$) and Pearson correlation ($\sqrt{C^2 / (A_x A_y)}$ at exponent `0`, carrying `sign(C)`).

---

## 2. Certified 106-Bit Double-Double Sliding-Window Engine (`numerics::dd`)

Recomputing `BigInt` moments per window costs $O(T \cdot w)$ with multi-word allocations. `numerics::dd` achieves **$O(T)$ steady-state zero-allocation throughput** while mathematically certifying that **every single output cell** rounds to the **exact same 64-bit IEEE-754 pattern** as `numerics::exact`.

### 2.1 Error-Free Transformations & `Dd` Primitives
A Double-Double `Dd { hi: f64, lo: f64 }` represents the unevaluated sum $\text{hi} + \text{lo}$ with $|\text{lo}| \le \frac{1}{2}\operatorname{ulp}(\text{hi})$ (~106 bits of significand precision, $\epsilon_{\text{dd}} \approx 2^{-104} \approx 4.9 \times 10^{-32}$):

| Primitive | Algorithm | Flops | Exactness Guarantee |
|---|---|---|---|
| `two_sum(a, b)` | Knuth's EFT: `s = a + b; bb = s - a; e = (a - (s - bb)) + (b - bb)` | 6 | $s + e = a + b$ exactly (unconditional) |
| `quick_two_sum(a, b)` | Dekker's EFT: `s = a + b; e = b - (s - a)` | 3 | $s + e = a + b$ when $|a| \ge |b|$ |
| `two_prod(a, b)` | Hardware FMA: `p = a * b; e = a.mul_add(b, -p)` | 2 | $p + e = a \cdot b$ exactly (no overflow/underflow) |
| `Dd::add_f64` / `Dd::add` | `two_sum` + `quick_two_sum` renormalization | 10 / 20 | $\le 3 \cdot 2^{-106}$ relative error |
| `Dd::mul_f64` / `Dd::mul` | `two_prod` + FMA cross-terms + `quick_two_sum` | 7 / 9 | $\le 4 \cdot 2^{-106}$ relative error |
| `Dd::div_f64` / `Dd::div` | 2-term / 3-term iterative residual refinement | ~12 / ~40 | Full 106-bit quotient |
| `Dd::sqrt` | `s = hi.sqrt(); (s2_hi, s2_lo) = two_prod(s, s); rem = (hi - s2_hi) + (lo - s2_lo); two_sum(s, rem / (2*s))` | ~11 | Full 106-bit square root |

### 2.2 Enclosure Certification (`certify_f64`) & Automatic Exact Fallback
Every certified kernel maintains a conservative upper bound `err` on $|\hat{y}_{\text{dd}} - y_{\text{exact}}|$ alongside three safety constants:
- `DD_UNIT = 1e-29` (conservative upper bound $> 200 \times 2^{-104}$),
- `SAFE_MIN = 1e-140`, `SAFE_MAX = 1e140` (prevents subnormal/overflow loss in squared products $x^2 \in [10^{-280}, 10^{280}]$).

```mermaid
flowchart LR
    A["O(1) Sliding Update: update Dd accumulators and monotone error trackers"] --> B["Evaluate Candidate (dd, err)"]
    B --> C{"certify_f64(dd, err): SAFE_MIN <= |hi| <= SAFE_MAX, margin < 0.25*ulp, lo_bits == hi_bits"}
    C -- "Certifies (99.999%+ cells)" --> D["Emit certified f64 (O(1), zero allocations)"]
    C -- "Tie / cancellation / zero / extreme scale" --> E["Single-Window Fallback: extract_col_window -> exact_window_* (BigInt, bit-exact)"]
```

**Theorem (Zero-Bit-Diff Soundness)**: If the true real result $y_{\text{exact}}$ lies inside $[\text{hi} + \text{lo} - \text{margin},\ \text{hi} + \text{lo} + \text{margin}]$ and `rnd(hi + (lo - margin)) == rnd(hi + (lo + margin))` under monotone IEEE-754 round-to-nearest-even, then `rnd(y_exact)` is **provably identical** to that common `f64` bit pattern. Whenever certification returns `None` (near-midpoint ties within $2^{-50}$, catastrophic cancellation losing $> 40$ bits, exact zeros, or values outside `[SAFE_MIN, SAFE_MAX]`), **only that single cell** executes `exact_window_*` over the active `[start..=r]` window via `numerics::exact`.

### 2.3 Per-Operator Sliding Recurrences & Running Error Bounds
Let $w_{\text{unit}} = (\min(w, n) + 1) \cdot \texttt{DD\_UNIT}$ and $c$ be the count of valid observations in the active window:

| Operator Family | Sliding State per Series | Inductive Error Bound & Special Guards | Exact Fallback |
|---|---|---|---|
| `ts_sum`, `ts_mean` | `sum: Dd`, `cum_abs: f64`, `count: usize` | $\text{err}_{\text{sum}} = \texttt{cum\_abs} \cdot w_{\text{unit}}$; for mean: $(\text{err}_{\text{sum}} + |\text{sum.hi}| \cdot \texttt{DD\_UNIT}) / c$. Exact fast path: `cum_abs == 0.0` → `0.0`. | `exact_window_total` |
| `ts_std` (`ddof=1`) | `sx, sxx: Dd`, `cum_ax, cum_axx: f64`, `count` | $A = c \cdot s_{xx} - s_x^2$; $\text{err}_A = (c \cdot \text{cum}_{xx} + 2|s_x|\text{cum}_x) \cdot 8 w_{\text{unit}} + (|t_1| + |t_2|) \cdot 8\texttt{DD\_UNIT}$; requires $A > \text{err}_A$, $A > \texttt{SAFE\_MIN}$, $\text{var} \in (\texttt{SAFE\_MIN}, \texttt{SAFE\_MAX})$; $\text{err}_{\text{sd}} = \text{err}_{\text{var}} / (2\text{sd}) + 4\text{sd}\cdot\texttt{DD\_UNIT}$. | `exact_window_std` |
| `ts_cov`, `ts_correlation` | `sx, sy, sxy: Dd` (+ `sxx, syy: Dd` for corr), `cum_a*`, `count` | $C = c \cdot s_{xy} - s_x s_y$; $\text{err}_C = (c \cdot \text{cum}_{xy} + |s_x|\text{cum}_y + |s_y|\text{cum}_x)\cdot 8 w_{\text{unit}} + (|t_1|+|t_2|)\cdot 8\texttt{DD\_UNIT}$. For `corr`: requires $d_x > 4\text{err}_{dx}$, $d_y > 4\text{err}_{dy}$, $d_{xy} > 4\text{err}_{dxy}$ in `(SAFE_MIN, SAFE_MAX)`, and $|r| < 1 - 10^{-12}$ (falling back near $\pm 1$). | `exact_window_cov` / `exact_window_corr` |
| `ts_decay_linear`, `ts_wma` | `s, ws: Dd`, `err_s, err_ws, cum_abs: f64`, `count, den_sum: u64` | Recurrence: remove expiring $x_{r-w}$ from both `s` and `ws` (`den_sum -= 1`), shift `ws = ws - s` (`den_sum -= count`), add $w \cdot x_r$ (`den_sum += w`). **Inductive error + periodic re-anchor**: accumulates `err_s` and `err_ws` on **every** step (including zero rows!) and re-anchors `(s, ws, err_s, err_ws, cum_abs)` directly from the active $w$-window every `REANCHOR_INTERVAL = 4096` rows. Prevents $O(r)$ drift after dynamic-range spikes (e.g., `[2^106, 2^53, 1.0]` followed by 500,000 zeros). | `exact_window_decay_linear` |
| `ts_slope`, `ts_rsquare`, `ts_resi` | Exact `u128` time sums `st`, `stt`; `sy, sty[, syy]: Dd`; `cum_a*`; `count` | Time dispersion $D_t = c \cdot s_{tt} - s_t^2$ is **100% exact in `u128`**, converted losslessly via `dd_from_u128` / `dd_from_i128` (no floating-point error on the time axis). `ts_rsquare` guards $R^2 \in (10^{-12}, 1 - 10^{-12})$; `ts_resi` computes centered residual numerator in DD directly from `disp_t * (c * y_r - sy) - cross * (c * r - st)`. | `exact_window_regression` |

### 2.4 Zero-Allocation 106-Bit DD Elementary Transcendentals
`numerics::dd` also houses two zero-allocation certified DD transcendental fast paths invoked by elementwise `exp` / `log` kernels:
- **`certified_small_exp_dd(x)` ($|x| \le 1/16$)**: 16-term Horner polynomial over precomputed 106-bit reciprocal factorials `INV_FACT_DD[0..16]`, certified with `err = 1e-28`. Falls back to `BigInt` only on $\sim 2^{-45}$ rounding boundaries.
- **`certified_near_one_log_dd(x)` ($x \in [0.5, 2.0]$)**: Reduces around the nearest table center $c_k = (16 + k)/32$ ($k \in 0..=48$, `NEAR_ONE_LN_TABLE`) so $|t| = |(x - c_k)/(x + c_k)| \le 1/64$; evaluates $2t \sum_{m=0}^{8} \frac{t^{2m}}{2m + 1}$ via 9-step Horner (`ODD_RECIP_DD`, tail $< 10^{-35}$) plus `NEAR_ONE_LN_TABLE[k]` and certifies with `certify_f64`.

---

## 3. $O(N)$ Monotone-Deque, Order-Statistic Rolling & Causal Calendar Resampling

### 3.1 Unified $O(T \cdot N)$ Monotone Deque (`ts_min`, `ts_max`, `ts_argmax`, `ts_argmin`)
Baseline `kernels.rs:572-612` evaluated `ts_argmax` and `ts_argmin` via $O(T \cdot w)$ full window rescans, while `fast_rolling.rs:2040-2075` already maintained an $O(T)$ monotonic `VecDeque<(usize, f64)>` storing `(row_idx, value)` for `ts_min` / `ts_max`. Because the deque stores **both** index and value with strict rightmost tie preference:

1. **Expire**: If `dq.front()` has `front_idx + w <= r`, call `dq.pop_front()`.
2. **Maintain monotonicity** (for non-NaN $v_r$):
   - **Max / Argmax**: Pop back while `back_v <= v_r` (strictly decreasing values; a tied newer value replaces an older equal value so the front always holds the **rightmost / most recent** extreme).
   - **Min / Argmin**: Pop back while `back_v >= v_r` (strictly increasing values; rightmost tie wins).
   - Push `(r, v_r)` to back.
3. **Emit in $O(1)$**:
   - `ts_max` / `ts_min`: `dq.front().map_or(f64::NAN, |&(_, val)| val)`.
   - `ts_argmax` / `ts_argmin`: `dq.front().map_or(f64::NAN, |&(idx, _)| (r - idx) as f64)` (offset from right edge of window, matching `kernels.rs`'s `(n - 1 - best_idx) as f64` bit-for-bit on all finite series).

Each element enters and leaves `dq` at most once → amortized $O(1)$ per cell, $O(T \cdot N)$ total time, $O(w)$ scratch space per active column.

### 3.2 Dual-Regime Order-Statistic Rolling `ts_median` & `ts_quantile`
To preserve bit-for-bit parity with `stable_numeric_sort` (including `-0.0` vs `+0.0` insertion order) while eliminating per-cell heap allocations, `ts_quantile` / `ts_median` splits on window width $w$:

- **Small/Medium Windows ($w \le 128$) — FIFO-Stable L1-Cache Sorted Vector**:
  - Maintains a single contiguous `sorted: Vec<f64>` of capacity $w$ ($\le 1\text{ KiB}$, resident in L1 cache).
  - **Eviction** ($r \ge w$, non-NaN `old = col[r - w]`): binary search lower bound `evict_pos = sorted.partition_point(|&u| u < old)` and `sorted.remove(evict_pos)` (always evicts the **oldest** copy of equal values, including signed zero).
  - **Insertion** (non-NaN `v = col[r]`): binary search upper bound `ins_pos = sorted.partition_point(|&u| u <= v)` and `sorted.insert(ins_pos, v)` (always places newer ties **after** older ties).
  - By induction, equal-value runs in `sorted` stay in exact chronological FIFO order, matching `stable_numeric_sort` bit-for-bit!
  - Complexity: $O(T \cdot (\log w + w))$ with tiny contiguous `memmove` cost ($w \le 128$) and **zero** per-row heap allocation.
- **Large Windows ($w > 128$) — Reusable Scratch Buffer**:
  - Reuses one pre-allocated `buf: Vec<f64>` (capacity $w$), copies non-NaN entries from `col[start..=r]`, calls `stable_numeric_sort(&mut buf)`, and evaluates linear interpolation in $O(T \cdot w \log w)$ with zero per-row allocation.
- **Overflow-safe linear interpolation (`interpolate_finite`)**:
  - Given `pos = q * (m - 1)`, `lo = floor(pos)`, `hi = ceil(pos)`, `frac = pos - lo`: returns `lower` if `frac == 0`, `upper` if `frac == 1`, `frac.mul_add(upper - lower, lower)` when `upper - lower` is finite, and rescaled `frac.mul_add(upper/scale - lower/scale, lower/scale) * scale` (`scale = max(|lower|, |upper|)`) when `upper - lower` would overflow `f64::MAX`.

### 3.3 Strictly Causal Completed-Period Calendar Resampling (`kernels::calendar`)
`resample_calendar(x, freq, agg[, lag_periods])` resamples a daily series onto Gregorian/ISO calendar periods (`"1W"`, `"1M"`, `"1Q"`) with **zero lookahead (`tol = 0.0`)**:
1. **Calendar key projection (`calendar_period_keys`)**: Maps each `TradingDate` (`EPOCH_CE_DAYS = 719_163` + `days`) via `chrono::NaiveDate`:
   - `"1W"` → `(nd.iso_week().year(), nd.iso_week().week())`
   - `"1M"` → `(nd.year(), nd.month())`
   - `"1Q"` → `(nd.year(), (nd.month() - 1) / 3 + 1)`
2. **Causal single-pass state machine (`resample_calendar_series`)**:
   - Maintains `completed: Vec<f64>`, `cur_key: Option<(i32, u32)>`, and `cur_vals: Vec<f64>`.
   - At each trading day $t$ with period key $P(t)$ and value $x_t$:
     1. **Transition check**: If `cur_key != Some(P(t))` and `cur_key.is_some()`, finalize `cur_vals` into `completed.push(finalize_period(&cur_vals, agg))` (supporting all 8 aggregations: `last`, `first`, `sum`, `mean`, `std` (`ddof=1`, $n \ge 2$), `max`, `min`, `prod`; non-finite → `NaN`), clear `cur_vals`, and set `cur_key = Some(P(t))`.
     2. **Causal emit (strictly BEFORE ingesting $x_t$)**: Compute `idx = completed.len().checked_sub(1)?.checked_sub(lag_periods)?` and write `out[t] = completed[idx]` (or `NaN` during warmup).
     3. **Ingest**: If $x_t$ is finite, `cur_vals.push(x_t)`.
   - **Causality proof**: Output at row $t$ depends solely on finalized periods strictly prior to $P(t)$—never on any observation from the current incomplete period $P(t)$ or future dates—making truncation invariance exact (`tol = 0.0`).
- **Recursive EWM counterparts (`kernels::ewm`)**: `ts_ema_dynamic` ($s_t = a_t x_t + (1 - a_t) s_{t-1}$ with optional `[0, 1]` clamping) and `ts_ewm_{var,std,cov,beta,alpha,resid}` ($\alpha = 1 - \exp(-\ln 2 / \text{halflife})$, Welford-style exponential updates with bias correction denominator $1 - \sum w_i^2$ and scale-aware variance floor $\max(10^{-30}, (10^{-12} \cdot \text{ewm}(|x|))^2)$) execute in a single $O(T)$ causal pass per column with $O(1)$ state.

---

## 4. Collapsing the 23 Duplicated Kernel Pairs & Safe `ndarray` Indexing

### 4.1 Baseline Duplication Inventory (23 Operator Pairs)
Pre-ADR-010, `eval.rs` dispatched 23 hot operators to row-major `fast_rolling::panel_*` implementations while retaining 23 separate column-slice (`&[f64]` / `&[Vec<f64>]`) implementations in `kernels.rs` (creating the `kernels <-> fast_rolling` cycle and duplicating the sliding DD state machines twice for 1D vs. 2D):

| Group | Count | Duplicated Operator Pairs (`fast_rolling::panel_*` vs. `kernels::*`) | Target Unified Location & Execution Pattern |
|---|---|---|---|
| **Streaming Row-Major SoA (DD / Exact)** | 10 | `ts_mean`, `ts_sum`, `ts_std`, `ts_cov`, `ts_correlation`, `ts_decay_linear` (`ts_wma`), `ts_slope`, `ts_rsquare`, `ts_resi`, `ts_count` | `kernels::ts` backed by `numerics::{dd, exact}` — **Pattern A (Row-Major SoA)** |
| **Streaming Row-Major Arithmetic** | 3 | `returns`, `ts_delay`, `ts_delta` | `kernels::ts` — **Pattern A (Row-Major Contiguous Slice)** |
| **Stateful Per-Column Rolling** | 3 | `ts_max`, `ts_min`, `ts_quantile` (`ts_median`) (+ `ts_argmax`/`ts_argmin`, `ts_skew`/`ts_kurt`) | `kernels::ts` — **Pattern B (Cache-Blocked Column Strip, `BLOCK = 64`)** |
| **Stateless Cross-Sectional Row** | 7 | `cs_rank`, `cs_rank_pct`, `cs_rank_min_percentile`, `cs_count`, `cs_rank_desc`, `cs_rank_band`, `cs_top_k` | `kernels::cs` — **Pattern C (Direct Contiguous Row Slices)** |
| **Total Collapsed** | **23** | Zero parallel `fast_rolling` duplicates; zero `Vec<Vec<f64>>` full-panel transposes | Single source of truth in `kernels/{ts, cs}` |

### 4.2 Unified Memory-Layout Architecture (Zero Throughput Regression)

```text
Input Panel: Row-Major Contiguous ArrayView2<f64> [T rows × N instruments] (stride = N)

Pattern A — Row-Major SoA Streaming (ts_mean/sum/std/cov/corr/decay/reg/delay/delta/count/returns)
  Outer loop r = 0..T; inner loop i = 0..N over contiguous &[f64] row slices
  State: Structure-of-Arrays vectors of length N (sum_hi[N], sum_lo[N], cum_abs[N], count[N])
  Cache behavior: Sequential L1/L2 prefetch across all N instruments; 0 transpose copies.
  1D adapter: Single-column view ArrayView2::from_shape((T, 1), slice) calls the EXACT SAME code!

Pattern B — Cache-Blocked Column-Strip Transpose (ts_min/max/argmax/argmin/quantile/median/skew/kurt)
  Partition N instruments into strips of BLOCK = 64 columns (64 × 8B = 512B = 8 cache lines/row)
  For each block (in parallel via Rayon when T*N >= 50_000 && n_blocks >= 2):
    1. Transpose T × 64 strip -> contiguous 64 × T column buffer (L2/L3 resident)
    2. Invoke SINGLE canonical 1D kernel `fn(&[f64], &mut [f64])` per column
    3. Write back 64 × T -> contiguous T × 64 row block -> memcpy into output panel
  Cache behavior: Eliminates 40 KiB strided column misses on N=5,000 panels AND eliminates duplicate code!

Pattern C — Direct Row-Major Cross-Sectional Slices (all cs_* kernels)
  Iterate row_in / row_out via `data.chunks_exact(N)` (or Rayon `par_chunks_mut(N)` with `for_each_init` scratch)
  Invoke SINGLE canonical 1D row kernel `fn(&[f64], &mut [f64])` directly on each date's contiguous slice.
  Cache behavior: 0 full-panel transpose (`Vec<Vec<f64>>`), 1 thread-local sort buffer per worker.
```

- **Why 1D tests and Rust callers stay zero-duplication**:
  - For Pattern A, exposing a thin `pub(crate)` 1D helper wrapping `ArrayView2::from_shape((x.len(), 1), x)`—or factoring the per-cell DD update/certify step into `#[inline(always)]` `numerics::dd` accumulator structs invoked by both 1D and SoA loops—guarantees a single audited implementation of every error bound and fallback path while preserving SIMD-friendly SoA memory layout on full `[T × N]` panels.
  - For Pattern B, `eval_column_blocks` directly wraps the canonical 1D column kernel—eliminating the duplicate loop altogether.
  - For Pattern C, every cross-sectional operator reduces to one contiguous row slice function `&[f64] -> &mut [f64]`.
- **Non-contiguous view handling**: If an `ArrayView2` has non-standard strides (`as_slice() == None`), a single shared helper materializes a standard-layout owned copy once before entering Pattern A/B/C—eliminating the fallback branch that previously necessitated maintaining parallel `kernels.rs` implementations solely for non-contiguous views.

### 4.3 Eliminating `ndarray::s![]` to Unlock `#![forbid(unsafe_code)]`
Pre-ADR-010, `crates/alfars-expr` could not enable `#![forbid(unsafe_code)]` solely because `ndarray::s![]` expands internally with `#[allow(unsafe_code)]` at 1 production line (`eval.rs:1195`) and 9 test lines (`reference_compact_tests.rs:1485-1501`):
- **Production replacement (`eval.rs:1195`)**:
  ```rust
  // Before (emits #[allow(unsafe_code)] via ndarray::s![]):
  // Arc::make_mut(panel).slice_mut(ndarray::s![..valid_from, ..]).fill(f64::NAN);

  // After (100% safe, identical zero-copy contiguous prefix fill):
  Arc::make_mut(panel)
      .slice_axis_mut(ndarray::Axis(0), ndarray::Slice::from(0..valid_from))
      .fill(f64::NAN);
  ```
- **Test replacements**:
  - `slice(ndarray::s![..;-1, ..])` → `slice_axis(Axis(0), Slice::new(0, None, -1))`
  - `slice(ndarray::s![..end, ..])` → `slice_axis(Axis(0), Slice::from(0..end))`
  - `slice(ndarray::s![..0, ..])` → `slice_axis(Axis(0), Slice::from(0..0))`
- This enables crate-wide `#![forbid(unsafe_code)]` locked in `tools/policy.toml [unsafe_audit.forbid_crates]` with zero runtime overhead.

---

## 5. Complexity & Precision Summary

Let $T$ be dates, $N$ instruments, $w$ rolling window width, and $k_{\text{fb}} \ll T \cdot N$ the count of cells triggering exact `BigInt` fallback.

| Algorithm / Kernel | Precision Guarantee | Steady-State Time | Worst-Case / Fallback Time | Auxiliary Space |
|---|---|---|---|---|
| 35-limb superaccumulator (`exact_finite_{sum,mean,weighted_mean}`) | Exact single-rounded IEEE-754 ties-to-even; order-independent | $O(w)$ | $O(w)$ | $O(1)$ (`2 × 280 B` stack) |
| `ExactSlidingProduct` (`ts_product`) | Exact single-rounded IEEE-754; zero-precedence | $O(T \cdot L_{\text{limbs}})$ | $O(T \cdot w)$ limb bits | $O(w)$ limbs |
| Certified DD sliding (`ts_sum/mean/std/cov/corr/decay/reg`) | **Bit-exact** parity with `ExactDyadicMoments` | $O(T \cdot N)$ | $+ O(k_{\text{fb}} \cdot w)$ `BigInt` | $O(N)$ SoA state |
| Monotone deque (`ts_min/max/argmax/argmin`) | Exact IEEE-754; rightmost tie on `argmax`/`argmin` | $O(T \cdot N)$ | $O(T \cdot N)$ | $O(\text{BLOCK} \cdot T + w)$ |
| Rolling order statistics (`ts_median`/`ts_quantile`) | Bit-exact parity with `stable_numeric_sort` (incl. `±0.0`) | $O(T \cdot N \cdot w)$ ($w \le 128$) | $O(T \cdot N \cdot w \log w)$ ($w > 128$) | $O(\text{BLOCK} \cdot T + w)$ |
| Calendar resampling (`resample_calendar`) | Strictly causal completed periods (`tol = 0.0`) | $O(T \cdot N)$ | $O(T \cdot N)$ | $O(T)$ per column |
| Recursive EWM (`ts_ema_dynamic`, `ts_ewm_*`) | Strictly causal Welford EWM with bias correction | $O(T \cdot N)$ | $O(T \cdot N)$ | $O(1)$ per column |
