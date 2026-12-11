# `alfars-risk` Configurable Daily Style Engine, `AsiaBarra7` Preset & Dynamic $K$-Factor WLS-SVD Pure Portfolios

> Layer: **L2 Pure-Compute Risk Modeling Plane (`alfars-risk`, Depth 0 Allocation Root)** · Governing ADR: [ADR-012](../../../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md) · Architecture: [alfars-risk.md](../../../architecture/modules/l2/alfars-risk.md)

This document specifies the cross-sectional exposure preprocessing kernels (`styles::preprocess`), the descriptor- and timezone-configurable daily style factor engine with built-in `StyleModelPreset::AsiaBarra7` (`styles::descriptors`), the generalized dynamic $K$-factor WLS-SVD pure-style diagnostic portfolio solver (`styles::pure_portfolios`), and the complete pure-NumPy/stdlib independent oracle verification contract for `py-alfars/tests/oracles/cov_and_neutralize_oracle.py`.

---

## 1. Unified Cross-Sectional Preprocessing (`styles::preprocess`)

Both direct exposure preprocessing (`style_exposures` over `StyleExposureInput`) and daily style standardization (`daily_styles` / `projected_daily_styles`) share the exact same winsorization and standardization mathematics over an active normalization population $P \subseteq \{0, \dots, N - 1\}$.

### 1.1 Discrete Order-Statistic Quantile Winsorization (`winsorize_quantile`)
Given the $m \ge 1$ finite raw values $\{x_i : i \in P\}$ of a factor column and optional tail quantile $q$:

1. **Domain validation**:
   - `ExposurePreprocessDeclaration` (`StyleExposureInput::from_owner_values`): finite $q \in (0.0, 0.5)$ strictly.
   - `DailyStyleDeclaration`: finite $q \in [0.0, 0.5)$ ($q = 0.0$ clamps to $[x_{(0)}, x_{(m-1)}]$, leaving all finite observations unchanged).
2. **Sort & discrete order-statistic bounds ($O(m \log m)$)**:
   Sort the finite peer values ascending via `f64::total_cmp` into $x_{(0)} \le x_{(1)} \le \dots \le x_{(m - 1)}$ and index with $\text{last} = m - 1$:
   $$i_{\text{lo}} = \big\lfloor q \cdot (m - 1) \big\rfloor, \qquad i_{\text{hi}} = \big\lceil (1 - q) \cdot (m - 1) \big\rceil$$
   $$\ell = x_{(i_{\text{lo}})}, \qquad u = x_{(i_{\text{hi}})}$$
   Clamp every peer value (for fitting mean/std) and every target asset value to $[\ell, u]$:
   $$\tilde{x}_i = \operatorname{clamp}(x_i,\ \ell,\ u)$$
3. **Order-statistic vs. linear-interpolation convention**:
   - The `floor` / `ceil` index rule matches `numpy.quantile(x, q, method="lower")` and `numpy.quantile(x, 1 - q, method="higher")` exactly, guaranteeing that both clamp thresholds $(\ell, u)$ are attained by actual peer observations.
   - Unlike `alfars-expr::kernels::cs::sorted_quantile` (which uses linear interpolation between adjacent order statistics; see [cs-fwl-and-qr-solvers.md](../alfars-expr/cs-fwl-and-qr-solvers.md#21-cross-sectional-winsorization-mad-sigma-quantile)), `alfars-risk` intentionally retains exact `lower`/`higher` order-statistic bounds for parity with `daily_styles_reference.py` and `zero_liquidity_reference.py`.

### 1.2 Sample Standardization (`ddof = 1` Z-Score) & Normalization Basis Separation
Over the winsorized finite peer values $\{\tilde{x}_i : i \in P\}$ ($m = |P|$):

$$\bar{x} = \frac{1}{m} \sum_{i \in P} \tilde{x}_i, \qquad s = \sqrt{\frac{1}{m - 1} \sum_{i \in P} (\tilde{x}_i - \bar{x})^2}$$

- **Degenerate / constant cross-section handling**: Standardization requires $m \ge 2$, finite $\bar{x}$ and $s$, and $s > 0.0$:
  - In `style_exposures` (`StyleExposureInput`): fails closed with `RiskError::InvalidInput`.
  - In `daily_styles` / `projected_daily_styles`: sets `values[i, k] = None` and `missing_reasons[i, k] = Some(DailyStyleMissingReason::ConstantCrossSection)` for all assets with a raw value, and records `transforms[k] = None`.
- **Target application**: Every target asset $i \in 0..N$ with a finite raw descriptor receives:
  $$z_{i, k} = \frac{\operatorname{clamp}(x_{i, k},\ \ell,\ u) - \bar{x}}{s}$$
  (recording `UndefinedArithmetic` if the quotient is non-finite).
- **Common normalization basis $S$ (`projected_daily_styles`)**: When an explicit normalization subset $P = \text{eligible\_rows}$ is provided, $(\ell, u, \bar{x}, s)$ and the `NonlinearSize` WLS fit are estimated strictly on $P$ and then applied to all $N$ rows (including held or benchmark-only assets outside $P$). Consequently, `DailyStyleReport::normalization_basis_fingerprint()` depends solely on $P$ and is bit-invariant to carried holdings $H$.

### 1.3 Suspended Zero-Liquidity Clip (`clip_suspended_zero_liquidity`)
When a stock is halted across the entire trailing liquidity window, its effective turnover is `0.0` on every session and $\ln(0.0) = -\infty$ produces `raw_values[i, liq] = None` (`UndefinedArithmetic`). When `clip_suspended_zero_liquidity == true` (which requires `verified_suspensions == true`, `winsorize_quantile.is_some()`, and `StyleDescriptorKind::Liquidity` active):

1. **Strict eligibility predicate** (`zero_liquidity[i] == true`):
   - `h >= liquidity_sessions` and all `liquidity_sessions` effective turnover entries in $[H - L_{\text{liq}}, H)$ are present and equal to `0.0`;
   - `whole_day[(H - 1) * N + i] == true` (verified whole-day suspension on observation end date);
   - `!before_listing[t * N + i]` for all $t \in [H - L_{\text{liq}}, H)$ (already listed across the full window).
2. **Non-contaminating peer estimation**: Because `raw_values[i, liq] == None`, zero-liquidity suspended assets **never enter** the quantile $(\ell, u)$ or $(\bar{x}, s)$ calculation of the positive-turnover peer cross-section.
3. **Lower-bound clip assignment**: After standardizing positive-turnover peers, every qualified `zero_liquidity[i]` asset receives the standardized lower winsorization bound:
   $$z_{i, \text{liq}} = \frac{\ell - \bar{x}}{s}$$
   clearing `missing_reasons[i, liq] = None`, setting `liquidity_clipped[i] = true`, and keeping `raw_values[i, liq] = None` intact for auditability.

---

## 2. Configurable Daily Style Descriptor Engine & `AsiaBarra7` Preset (`styles::descriptors`)

ADR-012 decouples the cross-sectional style-factor engine from hardcoded factor counts (`const K = 7`) and China-only market close times by parameterizing `DailyStyleDeclaration` over an ordered descriptor list `descriptors: Vec<StyleDescriptorKind>` and timezone `market_tz: MarketTz`.

### 2.1 Descriptor Formulas (`StyleDescriptorKind`)
Let $H = \text{dates.len()}$ ($t = 0, \dots, H - 1$, observation end $t_{\text{end}} = H - 1$), $N = \text{instruments.len()}$, effective suspension-aware channels `(close, total_mv, turnover_rate, pb)`, raw close channel `(raw_close, raw_close_missing)`, and market index `index_close[0..H]`.

| `StyleDescriptorKind` | Canonical Name | Exact Raw Formula | Missing / Error Precedence |
|---|---|---|---|
| **`Size`** | `"size"` | $x_{i, \text{size}} = \ln(\text{total\_mv}_{H-1, i})$ | `cap_missing` $\to$ `SourceMissing`; `cap <= 0` or non-finite $\to$ `UndefinedArithmetic` |
| **`NonlinearSize`** | `"nonlinear_size"` | WLS cubic residual of $z^3$ on $[1, z]$ with weights $\sqrt{\text{total\_mv}_{H-1}}$ (Section 2.2) | Inherits `Size` missing reason; $|P_{\text{size}}| < 3 \to$ `InsufficientHistory`; $s_S = 0$ or $S_{xx} \le 0 \to$ `UndefinedArithmetic` |
| **`Beta`** | `"beta"` | OLS slope $\hat{\beta}_i = S_{xy} / S_{xx}$ of stock vs. index simple returns over trailing $L_\beta$ returns (Section 2.3) | $H \le L_\beta \to$ `InsufficientHistory`; invalid non-missing close $\to$ `UndefinedArithmetic`; raw `observed_pairs` $< M_\beta \to$ `InsufficientHistory`; $S_{xx} \le 0 \to$ `UndefinedArithmetic` |
| **`Momentum`** | `"momentum"` | $\ln(C_{H-1-S, i} / C_{H-1-L, i})$, or IPO market+stock composite when `estimate_ipo_momentum` is enabled (Section 2.4) | Pre-listing endpoint (without IPO est.) or $H \le L \to$ `InsufficientHistory`; missing endpoint $\to$ `SourceMissing`; price $\le 0 \to$ `UndefinedArithmetic` |
| **`ResidualVolatility`** | `"residual_volatility"` | OLS residual std (`ddof = 2`): $\sqrt{\frac{1}{m - 2}\sum (y_t - \bar{y} - \hat{\beta}_i(x_t - \bar{x}))^2}$ (Section 2.3) | Identical to `Beta` (computed jointly in one regression pass) |
| **`Liquidity`** | `"liquidity"` | $\ln\!\left(\frac{1}{L_{\text{liq}}} \sum_{t = H - L_{\text{liq}}}^{H - 1} \text{turnover\_rate}_{t, i}\right)$ | $H < L_{\text{liq}} \to$ `InsufficientHistory`; observed $< L_{\text{liq}} \to$ `SourceMissing`; any $< 0$, non-finite, or mean $= 0 \to$ `UndefinedArithmetic` |
| **`BookToPrice`** | `"book_to_price"` | $1 / \text{pb}_{H-1, i}$ (negative `pb` permitted) | `pb_missing` $\to$ `SourceMissing`; `pb == 0` or non-finite $\to$ `UndefinedArithmetic` |

### 2.2 `NonlinearSize` WLS Cubic Residualization & `NonlinearSize => Size` DAG Constraint
`NonlinearSize` orthogonalizes cubed standardized size against linear size under square-root market-capitalization weights:

1. **Structural DAG constraint**: Because `NonlinearSize` depends directly on the peer `Size` vector, `DailyStyleDeclaration` rejects any configuration containing `StyleDescriptorKind::NonlinearSize` without `StyleDescriptorKind::Size`. During execution, `Size` is always evaluated prior to `NonlinearSize` regardless of the user-specified output column order.
2. **Peer standardization & WLS fit**:
   Let $P_{\text{size}} = \{i \in P : x_{i, \text{size}} \text{ finite}\}$. Require $|P_{\text{size}}| \ge 3$ and positive finite `ddof = 1` standard deviation $s_S > 0$ on $\{x_{i, \text{size}} : i \in P_{\text{size}}\}$ with mean $\bar{x}_S$. Define $z_i = (x_{i, \text{size}} - \bar{x}_S) / s_S$ and regression weights $w_i = \sqrt{\text{total\_mv}_{H-1, i}}$ ($W = \sum_{i \in P_{\text{size}}} w_i$):
   $$m_x = \frac{1}{W} \sum_{i \in P_{\text{size}}} w_i z_i, \qquad m_y = \frac{1}{W} \sum_{i \in P_{\text{size}}} w_i z_i^3$$
   $$S_{xx} = \sum_{i \in P_{\text{size}}} w_i (z_i - m_x)^2, \qquad \hat{\beta}_{\text{nl}} = \frac{\sum_{i \in P_{\text{size}}} w_i (z_i - m_x)(z_i^3 - m_y)}{S_{xx}}$$
   Reject with `UndefinedArithmetic` if $S_{xx} \le 0$ or any peer residual is non-finite.
3. **Target evaluation**: For every asset $i \in 0..N$ with finite $x_{i, \text{size}}$, compute $z_i = (x_{i, \text{size}} - \bar{x}_S) / s_S$ and:
   $$x_{i, \text{nlsize}} = z_i^3 - m_y - \hat{\beta}_{\text{nl}}(z_i - m_x)$$
   This equals the exact residual of WLS regression $\min_{\alpha, \beta} \sum_{i \in P_{\text{size}}} w_i (z_i^3 - \alpha - \beta z_i)^2$ (with $\hat{\alpha} = m_y - \hat{\beta}_{\text{nl}} m_x$).

### 2.3 Rolling OLS `Beta` & `ResidualVolatility` (`ddof = 2`, Anti-Fabrication Pair Gate)
Let $L_\beta = \text{beta\_lookback\_sessions} \in [M_\beta, 1250]$, $M_\beta = \text{beta\_minimum\_observations} \ge 3$, and $t_0 = \max(0, H - (L_\beta + 1))$.

1. **Consecutive return pairs**: Collect all $t \in [t_0 + 1, H)$ where both effective `close[t - 1, i]` and `close[t, i]` are non-missing, finite, and $> 0$, forming pairs $(x_t, y_t) = (I_t / I_{t-1} - 1,\; C_{t, i} / C_{t-1, i} - 1)$ of count $m$.
2. **Strict raw observed-pair gate (`observed_pairs`)**: Minimum observation sufficiency is checked strictly against **raw source** `close` (never counting suspension-carried synthetic zero-return days toward `beta_minimum_observations`):
   $$m_{\text{raw}} = \big|\{t \in [t_0 + 1, H) : \text{raw\_close}_{t-1, i},\; \text{raw\_close}_{t, i} \text{ present, finite, and } > 0\}\big| \ge M_\beta$$
   Because $M_\beta \ge 3$, every passing regression satisfies $m \ge m_{\text{raw}} \ge 3$, guaranteeing strictly positive residual degrees of freedom $m - 2 \ge 1$.
3. **Centered OLS normal equations**:
   $$\bar{x} = \frac{1}{m}\sum x_t, \quad \bar{y} = \frac{1}{m}\sum y_t, \quad S_{xx} = \sum (x_t - \bar{x})^2, \quad S_{xy} = \sum (x_t - \bar{x})(y_t - \bar{y})$$
   $$\hat{\beta}_i = \frac{S_{xy}}{S_{xx}}, \qquad \hat{\sigma}_{\epsilon, i} = \sqrt{\frac{1}{m - 2} \sum_{t} \big(y_t - \bar{y} - \hat{\beta}_i (x_t - \bar{x})\big)^2}$$

### 2.4 Lagged `Momentum`, IPO Market-Return Estimation & Suspension Carry-Forward Causality
Let $L = \text{momentum\_lookback\_sessions} \le 1250$ and $S = \text{momentum\_skip\_sessions} < L$, giving endpoints $a = (H - 1) - L$ and $b = (H - 1) - S$.

- **Standard branch**: When $a \ge 0$ and neither endpoint is `before_listing`, $x_{i, \text{mom}} = \ln(C_{b, i} / C_{a, i})$.
- **Causal IPO market-return estimation (`estimate_ipo_momentum == true`)**:
  Requires `verified_suspensions == true`. Activates strictly when $a \ge 0$ and `before_listing[a, i] == true`:
  1. Locate the first listed session in $(a, b]$: $\text{seed} = \min\{t \in [a + 1, b] : \neg\text{before\_listing}[t, i]\}$ (if any), and set $\text{end} = \text{seed}$ when present, else $\text{end} = b$.
  2. Require finite positive index prices $I_a, I_{\text{end}} > 0$ and compute the pre-listing market proxy $r_{\text{mkt}} = \ln(I_{\text{end}} / I_a)$.
  3. If `seed` exists, require non-missing finite positive $C_{\text{seed}, i}, C_{b, i} > 0$ (else `SourceMissing` / `UndefinedArithmetic`) and compute $r_{\text{stk}} = \ln(C_{b, i} / C_{\text{seed}, i})$; otherwise $r_{\text{stk}} = 0.0$.
  4. Emit $x_{i, \text{mom}} = r_{\text{mkt}} + r_{\text{stk}}$ and record `market_estimated_return_counts[i, mom] = end - a`.
  - **Non-fabrication invariant**: The observed `close` channel is never mutated or backfilled, and genuine post-listing data gaps remain `SourceMissing` with zero market-estimated intervals.
- **Suspension-aware effective channel carry-forward (`effective_channel` contract)**:
  Consumed read-only via L0b `DailyStyleObservationsView::effective_channel(field)`. Per asset $i$, a forward-only state machine scans $t = 0 \dots H - 1$ maintaining `previous: Option<f64>`:
  1. `before_listing[t, i]` $\implies$ `previous = None` (never carries across pre-listing).
  2. Raw value observed (`source_missing[t, i].is_none()`) $\implies$ `previous = Some(source[t, i])` (preserving invalid raw observations for domain checks).
  3. Verified whole-day suspension (`known[t, i] && whole_day[t, i]`) $\implies$ for `"turnover_rate"`, derive `0.0`; for `"close"`, `"total_mv"`, `"pb"`, carry forward `previous` if `Some(v)`; clear missing and set `derived[t, i] = true`.
  4. Any other missing observation (unverified gap) $\implies$ `previous = None` (breaks carry-forward chain; **never** bridges unverified missing gaps and **never** backfills from future dates).
  - Three disjoint counters preserve full audit lineage per `(asset, descriptor)`: `observation_counts` (raw observed inputs), `suspension_derived_counts` (carried-forward cells), and `market_estimated_return_counts` (IPO index-estimated intervals).

### 2.5 History Lookback, `MarketTz` Anchoring & `StyleModelPreset::AsiaBarra7`
- **History session bound (`DailyStyleDeclaration::history_sessions()`)**:
  Computes the maximum required lookback strictly across the **active** `declaration.descriptors` (`Beta | ResidualVolatility => beta_lookback_sessions + 1`, `Momentum => momentum_lookback_sessions + 1`, `Liquidity => liquidity_sessions`, `Size | NonlinearSize | BookToPrice => 1`), bounded by `beta_lookback_sessions <= 1250`, `momentum_lookback_sessions <= 1250`, `liquidity_sessions in 1..=1250`, and `suspension_warmup_sessions <= 252`, then adds `suspension_warmup_sessions`:
  $$H_{\text{req}} = \max_{d \in \text{descriptors}} \text{req}(d) + W_{\text{susp}}$$
  For `AsiaBarra7` (all 7 descriptors active), this equals $\max(L_\beta + 1,\; L_{\text{mom}} + 1,\; L_{\text{liq}}) + W_{\text{susp}}$ (`253` with defaults, maximum `1503`), while single-date subsets (e.g., `[Size, BookToPrice]` or `[Size, NonlinearSize]`) require only `1 + suspension_warmup_sessions`.
- **`MarketTz` session-close anchoring**:
  `DailyStyleDeclaration` carries `market_tz: MarketTz` from L0a `alfars_core::time::MarketTz` (`Utc`, `AsiaShanghai`, or `FixedOffsetMinutes(m)` with $-1440 < m < 1440$). All timestamp-to-trading-date projections in `DailyStyleReport::exposures_for_rows`, `style_exposures`, and `PureStylePortfolioReport` resolve via `at.trading_date_in(declaration.market_tz)` instead of hardcoded `AsiaShanghai`, supporting US, European, Japanese, and Chinese trading calendars identically.
- **`StyleModelPreset::AsiaBarra7` & backwards compatibility**:
  `DailyStyleDeclaration::asia_barra7()` (delegated by `DailyStyleDeclaration::default()`) instantiates:
  - `descriptors = [Size, NonlinearSize, Beta, Momentum, ResidualVolatility, Liquidity, BookToPrice]`
  - `market_tz = MarketTz::AsiaShanghai`
  - `beta_lookback_sessions = 252`, `beta_minimum_observations = 50`, `momentum_lookback_sessions = 252`, `momentum_skip_sessions = 21`, `liquidity_sessions = 21`, `winsorize_quantile = Some(0.01)`, `verified_suspensions = false`, `suspension_warmup_sessions = 0`, `estimate_ipo_momentum = false`, `clip_suspended_zero_liquidity = false`.
  Both `descriptors` and `market_tz` carry `#[serde(default)]`, so existing serialized declarations deserialize identically to `AsiaBarra7`.

---

## 3. Dynamic $K$-Factor WLS-SVD Pure-Style Diagnostic Portfolios (`styles::pure_portfolios`)

Pure-style portfolios construct $K$ diagnostic long-short factor-mimicking portfolios (not trading books) where portfolio $k$ has exact unit exposure to style $k$, zero exposure to all other $K - 1$ styles, zero exposure to all $M$ industries, and zero net weight. ADR-012 generalizes the solver from hardcoded `const K = 7` to dynamic $K = \text{styles.style\_names().len()} \ge 1$.

### 3.1 Supported-Row Partition, Design Matrix & Overflow-Safe Cap Weights
Given `styles: DailyStyleReport` ($N$ assets, $K \ge 1$ descriptors) and `membership: &dyn IndustryMembershipView`:

1. **Axis & calendar alignment**: Verify `membership.asset_keys() == styles.asset_keys()` and `membership.as_of() == styles.at().trading_date_in(styles.declaration().market_tz)`.
2. **Supported-row & pinned-row semantics**:
   - **`pure_style_portfolios` (`allow_pins = false`)**: Requires every asset $i \in 0..N$ to have finite exposures across all $K$ styles (`missing_reasons == None`); fails closed on any missing cell.
   - **`pure_style_portfolios_with_pins` (`allow_pins = true`)**: Excludes assets whose missing style cells have reason `SourceMissing` or `InsufficientHistory` into the pinned complement (`weights[i, :] = 0.0`, `regression_weights[i] = 0.0`); still fails closed on `UndefinedArithmetic` or `ConstantCrossSection`.
   - **`projected_pure_style_portfolios`**: Intersects `input.eligible_rows()` with `styles.covariance_rows(input)` (complete finite $K$ styles AND industry membership), projects both `DailyStyleReport` and `IndustryMembershipView` to those exact rows, and runs with `allow_pins = false`.
3. **Active industry basis & design matrix $X \in \mathbb{R}^{n_s \times p}$**:
   Let $n_s = |\text{supported\_rows}|$, let `represented` be the lexicographically sorted (`BTreeSet`) set of industries appearing among `supported_rows` with size $M = |\text{represented}|$, and set $p = M + K$. Require $p \ge K$ and $n_s \ge p$.
   Construct the basis matrix in exact column layout $[D \mid S]$:
   $$X = \big[\, D \in \{0, 1\}^{n_s \times M} \;\big|\; S \in \mathbb{R}^{n_s \times K} \,\big]$$
   where $D_{r, m} = \mathbf{1}[\text{ind}(i_r) = \text{represented}[m]]$ for $m \in 0..M$ and $S_{r, k} = z_{i_r, k}$ for $k \in 0..K$ (occupying columns $p - K \dots p - 1$). Any full-axis industry with zero supported assets is omitted from $D$ (preventing an all-zero rank-deficient column) and receives exact `0.0` exposure in the expanded output.
4. **Dynamic WLS regression weights $W = \operatorname{diag}(q_0, \dots, q_{n_s - 1})$ (root-cap vs. uniform OLS fallback)**:
   - **When `StyleDescriptorKind::Size` is present in `styles.declaration().descriptors` at index `size_col`**: read raw log-market-cap $s_r^{\text{raw}} = \text{raw\_values}[i_r \cdot K + \text{size\_col}] = \ln(\text{total\_mv}_{i_r})$ and compute overflow-safe Barra root-cap weights with $s_{\max} = \max_{0 \le r < n_s} s_r^{\text{raw}}$:
     $$\tilde{q}_r = \exp\!\left(\frac{1}{2}\big(s_r^{\text{raw}} - s_{\max}\big)\right) \in (0, 1], \qquad q_r = \frac{\tilde{q}_r}{\sum_{u=0}^{n_s - 1} \tilde{q}_u} > 0, \qquad \sum_{r=0}^{n_s - 1} q_r = 1$$
     Subtracting $s_{\max}$ before exponentiating prevents `exp()` overflow for arbitrarily large capitalizations while staying bit-identical to baseline `AsiaBarra7` (where `size_col == 0`).
   - **When `StyleDescriptorKind::Size` is absent from `styles.declaration().descriptors`**: use uniform OLS regression weights:
     $$q_r = \frac{1}{n_s} > 0, \qquad \sum_{r=0}^{n_s - 1} q_r = 1$$
     enabling industry-neutral pure-style diagnostic portfolios on arbitrary custom non-`Size` factor slates without failing on a missing `Size` column.

### 3.2 Closed-Form WLS-SVD Derivation & Rank Gate (`solve_weights`)
We seek the $n_s \times K$ holdings matrix $P$ minimizing inverse-cap-weighted specific-variance proxy subject to exact unit style exposure and zero cross-style / industry exposures:

$$\min_{P \in \mathbb{R}^{n_s \times K}} \operatorname{tr}\!\big(P^T W^{-1} P\big) \qquad \text{s.t.} \qquad X^T P = E_S := \begin{bmatrix} 0_{M \times K} \\ I_K \end{bmatrix}$$

Note that because every row of the one-hot industry block $D$ sums to $1$ ($D \mathbf{1}_M = \mathbf{1}_{n_s}$), industry neutrality $D^T P = 0_{M \times K}$ automatically implies exact dollar neutrality:

$$\mathbf{1}_{n_s}^T P = \mathbf{1}_M^T D^T P = 0_{1 \times K}$$

1. **Whitened change of variables**:
   Set $Y = W^{-1/2} P \iff P = W^{1/2} Y$ and $B = W^{1/2} X \in \mathbb{R}^{n_s \times p}$ ($B_{r, j} = \sqrt{q_r} X_{r, j}$). The problem reduces to the minimum-Frobenius-norm right-inverse problem:
   $$\min_{Y \in \mathbb{R}^{n_s \times K}} \|Y\|_F^2 \qquad \text{s.t.} \qquad B^T Y = E_S$$
2. **Thin SVD factorization (avoiding normal-equation squaring)**:
   Compute the thin SVD $B = U \Sigma V^T$ via `nalgebra::DMatrix::try_svd(true, true, 1e-14, 100_000)` where $U \in \mathbb{R}^{n_s \times p}$ ($U^T U = I_p$), $\Sigma = \operatorname{diag}(\sigma_0, \dots, \sigma_{p-1})$ sorted descending, and $V^T \in \mathbb{R}^{p \times p}$ ($V^T V = V V^T = I_p$).
   - **Full-rank cutoff (`RANK_CUTOFF = 1e-12`)**: Fail closed with `"rank-deficient industry/style basis"` if $\sigma_0$ is non-finite or $\le 0$, or if any $\sigma_j$ is non-finite or satisfies:
     $$\sigma_j \le 10^{-12} \cdot \sigma_0$$
   - Solving on $B = W^{1/2} X$ instead of forming normal equations $X^T W X$ avoids squaring the condition number ($\kappa(B)$ vs. $\kappa(B)^2$), maintaining numerical stability up to $\kappa(B) \sim 10^{12}$.
3. **Moore-Penrose minimum-variance holdings**:
   Substituting $B = U \Sigma V^T$ into $Y^* = (B^T)^+ E_S = U \Sigma^{-1} V^T E_S$ yields:
   $$P^* = W^{1/2} U \Sigma^{-1} V^T E_S \quad \Longleftrightarrow \quad P^*_{r, k} = \sqrt{q_r} \sum_{j=0}^{p-1} \frac{U_{r, j} \, (V^T)_{j,\ M + k}}{\sigma_j} \qquad (r \in 0..n_s,\; k \in 0..K)$$
   In classical Barra notation, $P^* = W X (X^T W X)^{-1} E_S$ — the transposed last $K$ rows of the WLS cross-sectional factor-return estimator $(X^T W X)^{-1} X^T W$.
4. **Ex-post exposure residual certification (`EXPOSURE_TOLERANCE = 1e-9`)**:
   Evaluate achieved exposures $A = X^T P^* \in \mathbb{R}^{p \times K}$, net weights $\text{net}_k = \sum_{r=0}^{n_s - 1} P^*_{r, k}$, gross leverage $\text{gross}_k = \sum_{r=0}^{n_s - 1} |P^*_{r, k}|$, and maximum residual:
   $$\epsilon_{\max} = \max\!\Big(\|X^T P^* - E_S\|_\infty,\; \|\text{net}\|_\infty\Big)$$
   Fail closed if any diagnostic value is non-finite or $\epsilon_{\max} > 10^{-9}$. Finally scatter $P^*$ and $q$ back into full length-$N$ arrays (with `0.0` on pinned rows) and expand represented industry exposures onto the full sorted `industry_names` axis (`0.0` on unrepresented industries).

```mermaid
flowchart TB
    IN["DailyStyleReport (N x K) + IndustryMembershipView"] --> SUP["Select supported_rows (len n_s); Pinned rows -> 0 weight"]
    SUP --> MAT["Build X = [D (n_s x M) | S (n_s x K)] and weights q_r (root-cap if Size active, else uniform 1/n_s)"]
    MAT --> SVD["Weighted Thin SVD: B = W^(1/2) X = U Sigma V^T (eps=1e-14, max_niter=100000)"]
    SVD --> RANK{"All sigma_j > 1e-12 * sigma_0 ?"}
    RANK -- "No" --> ERR["Fail Closed: Rank-Deficient Basis"]
    RANK -- "Yes" --> SOL["P* = W^(1/2) U Sigma^-1 V^T E_S (n_s x K)"]
    SOL --> VER{"max(||X^T P* - E_S||_inf, ||1^T P*||_inf) <= 1e-9 ?"}
    VER -- "No" --> ERR2["Fail Closed: Exposure Residual Exceeds Tolerance"]
    VER -- "Yes" --> OUT["Scatter to Full N-Asset Report (weights, exposures, net, gross, singular_values)"]
```

### 3.3 Complexity Summary

Let $N$ be universe size, $H$ history sessions, $K \in [1, 7]$ configured descriptors, $n_s \le N$ supported rows, $M$ represented industries, and $p = M + K$.

| Stage | Time Complexity | Auxiliary Space |
|---|---|---|
| Raw descriptors (`Size`, `BookToPrice`, `Momentum`, `Liquidity`, `Beta`/`ResidualVolatility`) | $O(N \cdot (L_\beta + L_{\text{liq}}))$ | $O(N \cdot K + L_\beta)$ |
| `NonlinearSize` WLS cubic residualization | $O(N)$ | $O(N)$ |
| Cross-sectional winsorization & standardization (`preprocess`) | $O(K \cdot N \log N)$ | $O(N)$ |
| `solve_weights` thin SVD ($n_s \times p$) + back-projection | $O(n_s \cdot p^2 + n_s \cdot p \cdot K)$ | $O(n_s \cdot p + p^2)$ |
| Exposure certification ($X^T P^*$) | $O(n_s \cdot p \cdot K)$ | $O(p \cdot K)$ |

---

## 4. Pure-NumPy Independent Oracle Verification Contract (`cov_and_neutralize_oracle.py`)

Under ADR-012 Stage 3, `py-alfars/tests/oracles/cov_and_neutralize_oracle.py` serves as the offline CI-gated independent mathematical reference for all `alfars-risk` kernels (wired into `py-alfars/tests/test_human_oracles.py`).

### 4.1 Hard Independence & Dependency Rules
- **Allowed imports strictly**: `numpy` and Python standard library (`math`, `dataclasses`, `typing`) only.
- **Strictly forbidden**: `scipy`, `sklearn`, `pandas`, `cvxpy`, and any `alfars` import — guaranteeing hermetic offline execution in minimal CI environments and zero circularity with Rust internals.
- **Algorithmic independence**:
  - Ledoit-Wolf oracle computes $\sum_t \|x_t x_t^T - S\|_F^2$ directly via explicit matrix outer products rather than reusing the row-norm algebraic shortcut.
  - Pure-style neutralization oracle solves $B^T Y = E_S$ via independent NumPy thin QR (`np.linalg.qr(B, mode="reduced")` $\implies Y = Q R^{-T} E_S$, $P = W^{1/2} Y$) or `np.linalg.lstsq`, verifying equivalence against Rust's `nalgebra` thin SVD without sharing a factorization path.

### 4.2 Exact Verification Matrix & Tolerances

| # | Capability Group | Test Cases Required in `cov_and_neutralize_oracle.py` | Metric / Assertion | Tolerance |
|---|---|---|---|---|
| **1** | **Dense & Compact $O(TN)$ Ledoit-Wolf** | Correlated synthetic returns ($T < N$, $T > N$, $T = 2$); $N = 1$ edge case; all-zero / constant returns; scaled-identity $S = \mu I$; random quadratic probes $w^T \hat{\Sigma} w$ | $\hat{\Sigma}$, $\hat{\alpha}$, $w^T \hat{\Sigma} w$, dense-vs-compact parity | `abs_tol = 1e-12`, `rel_tol = 1e-12` (exact `0.0` on $N = 1$ & all-zero) |
| **2** | **Pairwise Masked LW PSD** | Complete returns (`ddof = 1` vs. dense `ddof = 0` $O(1/T)$ check); staggered IPO listings; 3-asset non-PSD $(+1, +1, -1)$ overlap block; disjoint pairs ($m_{ij} < 2 \to 0$) | Entries vs. NumPy pairwise + `np.linalg.eigh`; exact symmetry; $\lambda_{\min} \ge \max(10^{-10}\mu, 10^{-12})$ | `abs_tol = 1e-12`; symmetry delta `0.0` |
| **3** | **EWMA Pairwise PSD** | Complete data (`diag_shrink = 0, 0.1, 1.0`); $100\times$ bond/equity variance ratio diagonal invariance; staggered listing mature-asset invariance; 3-asset non-PSD staggered overlap | Entries vs. explicit $2^{-(T-1-s)/h}$ NumPy reference; diagonal preservation under `diag_shrink`; $\lambda_{\min} \ge \max(10^{-12}\lambda_{\max}, 10^{-12})$ | `abs_tol = 1e-12` (mature variance invariance `< 1e-14`) |
| **4** | **Complete-Case Sample, Diag Masked & `cov::masked`** | Partial-NaN rows dropped for sample cov; staggered listing variance with zero collapse; `count_finite_returns_in_window`; insufficient complete rows returning `MaskedCovarianceEstimate::Warmup`; `expand_to_dense` | Entries vs. `np.cov(..., ddof=1)` & per-column `np.var(..., ddof=1)`; exact finite counts | `abs_tol = 1e-12`; exact integer counts |
| **5** | **Spectral Conditioning & Effective Rank** | Indefinite & slightly asymmetric matrices for `project_psd_in_place(abs_floor, rel_floor)` + Frobenius-nearest check; SPD vs. singular `condition_number`; `shrink_off_diagonal`; `effective_rank_eigen` on rank-1, identity, and equicorrelated $C(\rho)$ | Matrix entries, $\kappa_2(S)$, $N_{\text{eff}}$ vs. $k / (1 + (k - 1)\rho^2)$ | `abs_tol = 1e-12` (`rel_tol = 1e-11` for $\kappa_2$; symmetry `0.0`) |
| **6** | **Ex-Ante Portfolio Risk Attribution** | Long-only, equal-weight, long-short hedged (negative $r_i$), zero-weight asset, all-zero portfolio $w = \mathbf{0}$, and tiny negative roundoff $[-10^{-12}, 0)$ vs. non-PSD ($< -10^{-12}$) | $\sigma_p^2$, $\sigma_p$, $\mathrm{MRC}_i$, $\mathrm{CTR}_i$, $r_i$; Euler sums $\sum \mathrm{CTR}_i = \sigma_p$ and $\sum r_i = 1$ | `abs_tol = 1e-12` (exact `0.0` on $w = \mathbf{0}$) |
| **7** | **Configurable Style Descriptors & `AsiaBarra7`** | All 7 descriptors (including WLS `NonlinearSize`, `ddof = 2` OLS `Beta`/`ResidualVolatility`, IPO `Momentum`, `clip_suspended_zero_liquidity`, negative `pb`); subsets $K \in \{1, 3, 7\}$ (incl. single-date `history_sessions == 1 + warmup`); `NonlinearSize` without `Size` rejection; `MarketTz` date resolution (`Utc`, `AsiaShanghai`, `FixedOffsetMinutes`) | Raw values, discrete `lower`/`higher` winsorized `ddof = 1` z-scores, missing reasons, and `observation`/`derived`/`estimated` counts | `abs_tol = 1e-10`, `rel_tol = 1e-10`; exact reason & count match |
| **8** | **Dynamic $K$-Factor WLS-SVD Pure Portfolios** | $K \in \{1, 3, 7\}$ with $M \in \{2, 5, 10\}$ industries (both `Size`-present root-cap WLS and non-`Size` uniform OLS $q_r = 1 / n_s$); `allow_pins = false` vs. `true` (`SourceMissing`/`InsufficientHistory` pinned to `0`, `UndefinedArithmetic` rejected); unrepresented industry zero exposure; collinear column rank-deficiency rejection | Weights vs. independent NumPy QR solution $W^{1/2} Q R^{-T} E_S$; $\|X^T P^* - E_S\|_\infty$; $\|\mathbf{1}^T P^*\|_\infty$; $q_r$ parity | Weights `abs_tol = 1e-10`, `rel_tol = 1e-10`; exposure & net residuals $\le 10^{-9}$; $q_r$ `abs_tol = 1e-14` |
