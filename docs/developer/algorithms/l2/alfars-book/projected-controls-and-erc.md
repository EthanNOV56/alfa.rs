# `alfars-book` Projected Long-Only Controlled QP, Low-Rank Diagonal-$P$ Lift & Risk Budgeting (ERC)

> Layer: **L2 Pure-Compute Book Construction & Optimization Plane (`alfars-book`, Depth 1 Allocation Pipeline)** · Governing ADR: [ADR-013](../../../decisions/ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md) · Architecture: [alfars-book.md](../../../architecture/modules/l2/alfars-book.md)

This document specifies two core optimization engines in `alfars-book`: (1) the market- and dimension-agnostic projected long-only controlled QP (`controls`: sealed $E/B/H$ universe projection, low-rank diagonal-$P$ Clarabel lift over `CompactCovarianceView`, dynamic $K$-style and industry active-exposure bands, `MarketTz` calendar alignment, `amd` symbolic KKT fill-bound memory preflight, and post-solve `clean_numerical_zero_weights`); and (2) the convex Risk Budgeting / Equal Risk Contribution solver (`erc`: Spinu log-barrier Newton with dense Cholesky and Armijo backtracking, Roncalli CCD fallback, and hierarchical group risk-budget resolution absorbed from `alfars-lab`).

---

## 1. Market- & Dimension-Agnostic Projected Long-Only Controlled QP (`controls`)

Under ADR-013, zero-production-caller dense and unprojected compact control solvers are deleted, leaving `solve_projected_long_only_controls` as the single authoritative institutional long-only controlled optimizer. It delegates Clarabel solver invocation to core `qp` (strictly `ZeroConeT` + `NonnegativeConeT` — zero `SecondOrderConeT` cones) and generalizes both style dimension ($K = \texttt{styles.style\_names().len()} \ge 1$) and trading calendar (`styles.declaration().market_tz`).

### 1.1 Sealed $E / B / H$ Universe Projection, `MarketTz` Alignment & Asset Pinning (`prepare`)

Inputs arrive on a single sorted, deduplicated asset axis of length $N$ (`styles.asset_keys()`, bounded $1 \le N \le 5{,}000$) representing the sealed union of three populations in `DailyStyleProjectionView`:
- **$E$ (`eligible_rows`)**: tradable candidate universe ($|E| \ge 2$) defining the style normalization basis;
- **$B$ (`benchmark_weights`)**: benchmark constituent weights $b \in \mathbb{R}^N$;
- **$H$ (`held_rows` / `previous_weights`)**: carried book support $\{i : h_i \ne 0\}$ (empty on initial deployment).

1. **Dynamic style dimension & `MarketTz` calendar checks (ADR-013 generalization)**:
   - Let $K = \texttt{styles.style\_names().len()}$ and require $1 \le K \le 128$ (retiring the legacy hardcoded `k != 7` check so any `alfars-risk` `StyleDescriptorKind` slate — from single-factor `[Size]` to `AsiaBarra7` — is supported natively; see [configurable-styles-and-pure-portfolios.md](../alfars-risk/configurable-styles-and-pure-portfolios.md)).
   - Resolve trading dates through `tz = styles.declaration().market_tz` (L0a `MarketTz`, retiring hardcoded `MarketTz::AsiaShanghai`).
   - Verify exact provenance and axis joins:
     - `returns.parent_fingerprint() == Some(projection.fingerprint())`, `returns.rebalance_at() == styles.at() == covariance.at()`, and `returns.dates().last() == Some(styles.observation_end())`;
     - `covariance.input_fingerprint() == returns.fingerprint()`, `covariance.rows() == returns.dates().len() == T`, and `returns.asset_keys() == covariance.asset_keys() == [styles.asset_keys()[i] for i in covariance_rows]`;
     - Carried support matches `projection.held_rows()` exactly (or `held_rows().is_empty()` when `previous_weights.is_none()`);
     - `target_positions` $p \in \mathbb{R}^N$ are finite and strictly `0.0` outside `eligible_rows`;
     - Distinct industries $G \le 512$, sorted lexicographically in `groups: Vec<String>`.
   - Parameter validation (`validate_controls`): finite positive `max_position` ($\le 1.0$), `risk_aversion`, `position_tracking_penalty`, `solver.tolerance` ($\le 10^{-4}$); finite nonnegative `one_way_turnover_limit` ($\le 1.0$), `industry_active_bound` ($\le 1.0$), `style_active_bound`, `turnover_penalty`; $1 \le \texttt{solver.max\_iterations} \le 1{,}000{,}000$; $N \cdot w_{\max} \ge 1.0$; and if $h$ is present, finite $h_i \ge 0$, $\sum h_i \le 1 + \text{tol}$, and $|1 - \sum h_i| \le \tau_{\max} + \text{tol}$.

2. **Exact four-case fixed-vs-variable partitioning**:
   Let $\mathcal{C} = \texttt{styles.covariance\_rows(projection)}$ ($n_c = |\mathcal{C}|$) be the rows with complete finite $K$ styles and complete $T$-session returns. For each asset $i \in 0..N$, evaluate:
   - `eligible` $= (i \in E) \wedge \texttt{age\_eligible}[i]$;
   - `complete` $= (i \in \mathcal{C})$;
   - `restricted` $= \texttt{termination\_notices.blocks(symbol[i], observations\_at)}$ (false when notices absent);
   - `has_group` $= \texttt{group}[i].\texttt{is\_some()}$.

| Condition | Partition | Exact Target $w_i$ | Rationale |
|---|---|---|---|
| `!has_group` | Fixed ($\mathcal{F}$) | $w_i^{\text{fix}} = 0.0$ | Must have $b_i = 0$ and $h_i = 0$ (else fail closed `Declaration`) |
| `restricted \|\| !eligible` | Fixed ($\mathcal{F}$) | $w_i^{\text{fix}} = 0.0$ | Forced exit / exclusion for terminated, suspended-ineligible, or age-ineligible assets |
| `eligible && !restricted && !complete` | Fixed ($\mathcal{F}$) | $w_i^{\text{fix}} = b_i$ | Pins to benchmark so missing style exposures contribute exact zero active exposure ($w_i - b_i = 0$) |
| `eligible && !restricted && complete` | Variable ($\mathcal{V}$) | Free $w_i \in [0, w_{\max}]$ | Active optimization variable ($n = |\mathcal{V}|$, note $\mathcal{V} \subseteq \mathcal{C}$) |

   - **Fail-closed safety checks**:
     - If `!complete && fixed[i] != Some(b[i])`: fail closed (`Declaration` — an unavailable style cannot carry nonzero fixed active exposure).
     - If any fixed target $w_i^{\text{fix}} > w_{\max}$: fail closed (`InfeasibleSet` — fixed target exceeds stock cap).
   - **Shortcut paths**:
     - If `one_way_turnover_limit == 0.0` and `previous_weights = Some(h)`: skip Clarabel and validate the singleton carried book $h$ directly through `report` (enforcing bit-exact agreement with all fixed targets and every constraint).
     - If $\mathcal{V} = \emptyset$ (all assets fixed): skip Clarabel and validate $w^{\text{fix}}$ directly through `report`.

### 1.2 Low-Rank Diagonal-$P$ Clarabel Lift ($O(N^2) \to O(n + T)$ Nonzeros)

Over the full axis $w \in \mathbb{R}^N$ (with $w_i = w_i^{\text{fix}}$ for $i \in \mathcal{F}$), the controlled portfolio program minimizes:

$$\min_{w_{\mathcal{V}} \in \mathbb{R}^n} \; \frac{\lambda_r}{2} (w_{\mathcal{C}} - b_{\mathcal{C}})^\top \hat{\Sigma}_{\mathcal{C}} (w_{\mathcal{C}} - b_{\mathcal{C}}) + \frac{\lambda_p}{2} \sum_{i=0}^{N-1} (w_i - p_i)^2 + \gamma_{\text{to}} \sum_{i=0}^{N-1} |w_i - h_i|$$

where $\lambda_r = \texttt{risk\_aversion} > 0$, $\lambda_p = \texttt{position\_tracking\_penalty} > 0$, $\gamma_{\text{to}} = \texttt{turnover\_penalty} \ge 0$ (dropped when $h$ is `None`), and `CompactCovarianceView` stores the analytical Ledoit-Wolf shrinkage matrix in low-rank centered-return form (see [covariance-and-shrinkage.md](../alfars-risk/covariance-and-shrinkage.md#13-compact-ot2-n-gram-identity--otn-quadratic-form-compactcovarianceview)):

$$\hat{\Sigma}_{\mathcal{C}} = \underbrace{\frac{1 - \hat{\alpha}}{T}}_{s = \texttt{scale}} X^\top X + \underbrace{\hat{\alpha} \mu}_{d = \texttt{diagonal}} I_{n_c}, \qquad X \in \mathbb{R}^{T \times n_c}$$

**Auxiliary return-projection lift $z = X(w_{\mathcal{C}} - b_{\mathcal{C}}) \in \mathbb{R}^T$**:
Crucially, complete fixed rows $\mathcal{F} \cap \mathcal{C}$ (e.g., terminated or ineligible names with complete return history) retain covariance cross-terms with $\mathcal{V}$. Writing $w_i^{\text{fix}} := 0$ for $i \in \mathcal{V}$ gives the exact $T$ linear equalities:

$$\sum_{j=0}^{n-1} X_{r, \mathcal{V}_j} w_{\mathcal{V}_j} - z_r = \sum_{i \in \mathcal{C}} X_{r, i} \big(b_i - w_i^{\text{fix}}\big) \qquad (r = 0, \dots, T - 1)$$

which enforces $z = X(w_{\mathcal{C}} - b_{\mathcal{C}})$ identically (never dropping $\mathcal{F} \cap \mathcal{C}$ cross-terms). Substituting $z$ separates the quadratic risk term completely:

$$\frac{\lambda_r}{2} (w_{\mathcal{C}} - b_{\mathcal{C}})^\top \hat{\Sigma}_{\mathcal{C}} (w_{\mathcal{C}} - b_{\mathcal{C}}) = \frac{\lambda_r d}{2} \|w_{\mathcal{V}} - b_{\mathcal{V}}\|_2^2 + \frac{\lambda_r s}{2} \|z\|_2^2 + \text{const}$$

Let $p = \mathbf{1}[h \text{ present}] \in \{0, 1\}$, `ordinary` $= n(1 + p)$, and `variables` $= n(1 + p) + T$ over decision vector $y = (w_{\mathcal{V}},\; [u_{\mathcal{V}}],\; z)$:

- **Strictly diagonal Clarabel Hessian $P$** (under Clarabel's $\min \frac{1}{2} y^\top P y + q^\top y$ standard form — note the $\frac{1}{2}$ matches the objective's $\frac{\lambda_r}{2}$ and $\frac{\lambda_p}{2}$ directly without an extra factor of 2; under an unscaled $y^\top Q y$ convention $Q = \frac{1}{2}P$ and $2Q = P$):
  $$P = \operatorname{diag}\!\Big(\underbrace{(\lambda_r \hat{\alpha}\mu + \lambda_p) I_n}_{w_{\mathcal{V}}},\;\; \underbrace{0_{pn \times pn}}_{u_{\mathcal{V}} \text{ (omitted)}},\;\; \underbrace{\lambda_r \tfrac{1 - \hat{\alpha}}{T} I_T}_{z}\Big)$$
  Total nonzeros in $P$: **strictly $n + T$** (reducing from $\frac{1}{2}n(n + 1) \approx 1.25 \times 10^7$ at $n = 5{,}000$ to $5{,}060$ — a **$> 2{,}400\times$ reduction**).
- **Linear vector $q \in \mathbb{R}^{n(1 + p) + T}$**:
  $$q_j = -\lambda_r \hat{\alpha}\mu b_{\mathcal{V}_j} - \lambda_p p_{\mathcal{V}_j} \;\; (0 \le j < n), \qquad q_{n + j} = \gamma_{\text{to}} \;\; (p = 1,\; 0 \le j < n), \qquad q_{\text{ordinary} + r} = 0 \;\; (0 \le r < T)$$
- **Constraint matrix $A$ and polyhedral cones $\mathcal{K} = \texttt{ZeroConeT}(1 + T) \times \texttt{NonnegativeConeT}(m_{\text{ineq}})$**:

| Row Block | Cone | Row Count | Exact Linear Constraint |
|---|---|---|---|
| `0` | `ZeroConeT` | $1$ | $\sum_{j=0}^{n-1} w_{\mathcal{V}_j} = 1 - \sum_{i \in \mathcal{F}} w_i^{\text{fix}}$ |
| `1 .. 1+T` | `ZeroConeT` | $T$ | $X_{\mathcal{V}} w_{\mathcal{V}} - z = X_{\mathcal{C}}(b_{\mathcal{C}} - w_{\mathcal{C}}^{\text{fix}})$ |
| `lower .. upper` | `NonnegativeConeT` | $n$ | $-w_{\mathcal{V}_j} \le 0$ |
| `upper .. industry_start` | `NonnegativeConeT` | $n$ | $w_{\mathcal{V}_j} \le w_{\max}$ |
| `industry_start .. style_start` | `NonnegativeConeT` | $2G$ | $\pm \sum_{j \in \mathcal{V} \cap \text{ind}_g} w_{\mathcal{V}_j} \le \delta_{\text{ind}} \pm \sum_{i \in \text{ind}_g}(b_i - w_i^{\text{fix}})$ |
| `style_start .. absolute_start` | `NonnegativeConeT` | $2K$ | $\pm \sum_{j=0}^{n-1} Z_{\mathcal{V}_j, s} w_{\mathcal{V}_j} \le \delta_{\text{sty}} \pm \sum_{i \in \mathcal{C}} Z_{i, s}(b_i - w_i^{\text{fix}})$ |
| `absolute_start .. rows - 1` | `NonnegativeConeT` | $2pn$ | $w_{\mathcal{V}_j} - u_j \le h_{\mathcal{V}_j}, \quad -w_{\mathcal{V}_j} - u_j \le -h_{\mathcal{V}_j}$ |
| `rows - 1` (if $p = 1$) | `NonnegativeConeT` | $p$ | $\sum_{j=0}^{n-1} u_j \le 2\tau_{\max} - \big|1 - \sum_{i=0}^{N-1} h_i\big| - \sum_{i \in \mathcal{F}} |w_i^{\text{fix}} - h_i|$ |

- **Exact turnover-budget feasibility guard**: If $p = 1$ and the final RHS is $< -2 \cdot \texttt{solver.tolerance}$, reject immediately with `FeasibilityError::InfeasibleSet` (`"fixed trades exceed the turnover budget"`).
- **Exact structural dimensions**:
  $$\text{variables} = n(1 + p) + T, \qquad \text{rows} = 1 + T + 2n + 2G + 2K + p(2n + 1)$$
  $$\text{nnz}(A) = n(T + 5 + 2K + 5p) + T$$

```mermaid
flowchart TB
    IN["DailyStyleProjectionView (E/B/H) + DailyStyleReport (N x K, MarketTz) + CompactCovarianceView (T x n_c)"] --> PREP["prepare(): Axis/Date/Fingerprint Joins & 4-Case Pinning (V vs F)"]
    PREP --> LIFT["Build Diagonal-P (n+T nnz) & Sparse A (n(T+5+2K+5p)+T nnz) over (w_V, [u_V], z)"]
    LIFT --> AMD["amd::order() Symbolic KKT Fill Preflight (dense *= 1.5) & Checked Memory Cap"]
    AMD --> SOLVE["Shared core::qp Clarabel QDLDL Solve (ZeroConeT + NonnegativeConeT; presolve=false)"]
    SOLVE --> WIT{"Verify nnzA == kkt_entries and nnzL <= factor_entries ?"}
    WIT -- "No" --> ERR["Fail Closed: Factorization Preflight Mismatch"]
    WIT -- "Yes" --> REP1["report(raw): Independent Verification of Sum, Box, G Industries, K Styles, Turnover & Exact Pins"]
    REP1 --> CLN["clean_numerical_zero_weights(w_V): Require negative mass <= min(tol, 1e-12), snap <0 -> 0.0"]
    CLN --> REP2["report(effective): Re-verify All Constraints & Exact Objective"]
```

### 1.3 Symbolic `amd` KKT Fill-Bound Preflight & Clarabel Settings (`controls_compact`)

Clarabel's single-threaded direct QDLDL linear solver factors the symmetric indefinite KKT matrix of dimension $D = \text{variables} + \text{rows}$:

$$K = \begin{bmatrix} P + \epsilon I & A^\top \\ A & -D_s - \epsilon I \end{bmatrix} \in \mathbb{R}^{D \times D}$$

1. **Exact symbolic KKT graph**: Because $P$ is strictly diagonal (`row == col` verified before ordering) and Clarabel is invoked with `presolve_enable = false` and `input_sparse_dropzeros = false`, every column of the upper triangle of $K$ has exact structural nonzero count:
   $$\text{kkt\_entries} = D + \text{nnz}(A) = \text{variables} + \text{rows} + n(T + 5 + 2K + 5p) + T$$
2. **Exact `amd` fill-bound computation**: Assemble the upper-triangular CSC adjacency `(colptr, rowval)` of $K$, configure `amd::Control::default()` with `control.dense *= 1.5` (matching Clarabel's internal QDLDL AMD setting), and call `amd::order(D, &colptr, &rowval, &control)` to obtain the exact symbolic Cholesky/LDL factor fill upper bound `info.lnz` (requiring `info.n == D` and `info.lnz <= D(D - 1) / 2`).
3. **Checked 64-bit allocation admission (`Plan::before_factorization`)**: Using `checked_add` / `checked_mul` strictly (requiring 64-bit `usize`):
   $$\text{graph} = 32 \cdot \text{kkt\_entries} + 128 \cdot D, \qquad \text{numeric} = 64 \cdot \text{kkt\_entries} + 128 \cdot D + 4 \cdot \text{info.lnz}$$
   $$\text{bytes} = \text{owners} + 8 \cdot \max(\text{graph},\; \text{numeric})$$
   Rejects with `FeasibilityError::ResourceLimit` before instantiating Clarabel if `bytes > max_task_allocation_bytes`.
4. **Tight internal Clarabel tolerances & post-construction witness check**:
   - Configure Clarabel via shared `qp` helper: `tol_feas = 0.01 * tol`, `tol_gap_abs = tol_gap_rel = min(0.01 * tol, 1e-15)`, `presolve_enable = false`, `input_sparse_dropzeros = false`, `static_regularization_constant = 1e-10`, `max_threads = 1`, `direct_solve_method = "qdldl"`.
   - Immediately after `DefaultSolver::new`, verify `solver.info.linsolver.nnzA == bound.kkt_entries && solver.info.linsolver.nnzL <= bound.factor_entries`, guaranteeing that actual factorization memory never exceeds the admitted preflight bound. Require `SolverStatus::Solved` strictly.

### 1.4 Two-Stage Independent Verification & `clean_numerical_zero_weights`

1. Reconstruct full length-$N$ weights from `fixed[i]` and `solver.solution.x[0..n]`.
2. **Raw audit (`report`)**: Independently verifies finiteness, bit-exact preservation of all fixed targets (`f.to_bits() == w.to_bits()`), full investment $|\sum w_i - 1|$, bounds $\max(-w_i, w_i - w_{\max})$, all $G$ industry active sums, all $K$ style active sums over $\mathcal{C}$, and 1-way turnover $\frac{1}{2}\big(\sum |w_i - h_i| + |1 - \sum h_i|\big)$ against `solver.tolerance`.
3. **Negative-epsilon cleanup (`numerics::clean_numerical_zero_weights`)**: Applied strictly to variable weights $w_{\mathcal{V}}$: counts `count = #{j : w_j < 0}` and sums `mass = sum_{w_j < 0} (-w_j)`. Fails closed (`InfeasibleSet`) if `!mass.is_finite() || mass > min(tol, 1e-12)`; otherwise snaps every $w_j < 0$ to `+0.0`.
4. **Effective audit (`report`)**: Re-verifies every constraint and recomputes the exact objective $\frac{\lambda_r}{2} (w_{\mathcal{C}} - b_{\mathcal{C}})^\top \hat{\Sigma}_{\mathcal{C}} (w_{\mathcal{C}} - b_{\mathcal{C}}) + \frac{\lambda_p}{2}\|w - p\|_2^2 + \gamma_{\text{to}} \|w - h\|_1$ using `CompactCovarianceView::quadratic`, attaching `numerical_zero_count` and `numerical_zero_mass` to `LongOnlyControlOutput`.

---

## 2. Convex Risk Budgeting & Equal Risk Contribution Solver (`erc`)

The `erc` module solves long-only Risk Budgeting (including Equal Risk Contribution when $b_i = 1/m$) via Spinu's (2013) strictly convex log-barrier formulation with automatic Roncalli (2013) cyclical coordinate descent fallback, and absorbs hierarchical group risk-budget expansion from `alfars-lab` under ADR-013.

### 2.1 Spinu (2013) Log-Barrier Formulation & Positive-Budget Active Set (`solve_risk_budget`)

Given a row-major covariance matrix $\Sigma \in \mathbb{R}^{n \times n}$, risk budgets $b \in \mathbb{R}^n$, target investment sum $S \ge 0$, tolerance $\text{tol} > 0$, and iteration limit `max_iter >= 1`:

1. **Fast paths & active positive-budget set $\mathcal{A}$**:
   - $n = 0$: returns empty `"empty"` solution; $S = 0$: returns all-zero `"zero_target"` solution.
   - Partition active positive-budget assets:
     $$\mathcal{A} = \big\{i \in 0..n : b_i \text{ is finite and } b_i > 0\big\}, \qquad m = |\mathcal{A}| \ge 1$$
     Assets outside $\mathcal{A}$ (`b[i] <= 0` or `NaN` / `±∞`) are pinned to exact $w_i = 0.0$ and $\text{RC}_i = 0.0$.
   - Normalize active budgets: $\tilde{b}_a = b_{\mathcal{A}_a} / \sum_{k \in \mathcal{A}} b_k > 0$ ($\sum_{a=0}^{m-1} \tilde{b}_a = 1$).
   - Extract and explicitly symmetrize the active $m \times m$ submatrix $S_{ab} = S_{ba} = \frac{1}{2}(\Sigma_{\mathcal{A}_a, \mathcal{A}_b} + \Sigma_{\mathcal{A}_b, \mathcal{A}_a})$. Reject fail-closed if any diagonal $S_{aa} \le 0$ or non-finite (`InfeasibleSet`) or any off-diagonal is non-finite (`Declaration`).
   - Single active asset ($m = 1$): exact closed form $w_{\mathcal{A}_0} = S$, $\text{RC}_{\mathcal{A}_0} = 1.0$, $\sigma_p = S \sqrt{S_{00}}$, `method = "closed_form"`, `iterations = 0`.
2. **Spinu strictly convex program ($m \ge 2$)**:
   $$\min_{y \in \mathbb{R}_{++}^m} \; f(y) := \frac{1}{2} y^\top S y - \sum_{a=0}^{m-1} \tilde{b}_a \ln y_a$$
   with gradient and Hessian:
   $$g(y) = S y - \tilde{b} \oslash y, \qquad H(y) = S + \operatorname{diag}\!\left(\frac{\tilde{b}_a}{y_a^2}\right)$$
   Whenever $S \succeq 0$ and $\tilde{b}_a > 0$, $H(y) \succ 0$ everywhere on $\mathbb{R}_{++}^m$, guaranteeing a **unique** global minimizer $y^* > 0$ satisfying $y_a^* (S y^*)_a = \tilde{b}_a$ and $(y^*)^\top S y^* = \sum_a \tilde{b}_a = 1$. Rescaling $w_{\mathcal{A}_a}^* = S_{\text{target}} \cdot y_a^* / \sum_{k=0}^{m-1} y_k^*$ preserves relative risk contributions identically by degree-0 homogeneity:
   $$\frac{w_a^* (S w^*)_a}{(w^*)^\top S w^*} = \frac{y_a^* (S y^*)_a}{(y^*)^\top S y^*} = \tilde{b}_a$$
3. **Exact diagonal initialization**:
   $$y_a^{(0)} = \sqrt{\frac{\tilde{b}_a}{S_{aa}}}, \qquad y^{(0)} \leftarrow \frac{y^{(0)}}{\sqrt{(y^{(0)})^\top S y^{(0)}}}$$
   When $S$ is diagonal, $y^{(0)}$ is already the exact global optimum ($g(y^{(0)}) = 0$, terminating at iteration 0).

### 2.2 Phase 1: Spinu Damped Newton with Dense Cholesky & Armijo Backtracking

For `iter in 0..max_iter`:
1. **Euler budget-error & gradient stationarity check**:
   $$\epsilon_{\text{rc}}(y) = \max_{0 \le a < m} \left|\frac{y_a (Sy)_a}{y^\top S y} - \tilde{b}_a\right|, \qquad \epsilon_g(y) = \max_{0 \le a < m} \left|(Sy)_a - \frac{\tilde{b}_a}{y_a}\right|$$
   Converged (`method = "spinu_newton"`) when $\epsilon_{\text{rc}}(y) \le \text{tol}$ and $\epsilon_g(y) \le \max(\text{tol}, 10^{-9})$.
2. **Dense Cholesky Hessian solve (`nalgebra`)**:
   Form $H = S + \operatorname{diag}(\tilde{b}_a / y_a^2)$ and factor via `DMatrix::cholesky()` to solve $H \, \Delta y = -g$. Abort to Phase 2 (`newton_failed = true`) if Cholesky fails, any $\Delta y_a$ is non-finite, or the directional derivative $g^\top \Delta y \ge 0$.
3. **Positivity guard (fraction-to-the-boundary rule)**:
   $$\alpha_0 = \min\!\left(\{1.0\} \cup \left\{0.99 \cdot \frac{-y_a}{\Delta y_a} : \Delta y_a < 0\right\}\right)$$
4. **Armijo backtracking line search**:
   Try up to **50 halvings** ($\alpha \leftarrow 0.5\alpha$, stopping if $\alpha < 10^{-16}$), accepting the first $\alpha$ with $y_{\text{trial}} = y + \alpha \Delta y > 0$ and:
   $$f(y + \alpha \Delta y) \le f(y) + 10^{-4} \cdot \alpha \cdot (g^\top \Delta y)$$
   On rejection, abort to Phase 2; on finishing the loop without abort, re-check $\epsilon_{\text{rc}}(y) \le \text{tol}$.

### 2.3 Phase 2: Roncalli (2013) Cyclical Coordinate Descent (CCD) Fallback & Final Attribution

When Phase 1 fails (e.g., nearly collinear or mildly indefinite Hessian) or does not converge within `max_iter`, Phase 2 runs Roncalli CCD for up to `max_iter.max(500)` sweeps (`method = "roncalli_ccd"`):

1. Re-seed $y_a = \sqrt{\tilde{b}_a / S_{aa}}$ if any entry is non-positive or non-finite, and compute $Sy$.
2. **Exact 1D coordinate update with cancellation-free Citardauq root**:
   Holding all $y_j$ ($j \ne i$) fixed, setting $\partial f / \partial y_i = 0$ yields the scalar quadratic $a_i y_i^2 + c_i y_i - \tilde{b}_i = 0$ where $a_i = S_{ii} > 0$ and $c_i = (Sy)_i - a_i y_i = \sum_{j \ne i} S_{ij} y_j$. Compute the unique positive root without catastrophic cancellation:
   $$\Delta = \sqrt{\max(c_i^2 + 4 a_i \tilde{b}_i,\; 0)}, \qquad y_i^{\text{new}} = \begin{cases} \dfrac{2 \tilde{b}_i}{c_i + \Delta} & \text{if } c_i \ge 0 \\[8pt] \dfrac{-c_i + \Delta}{2 a_i} & \text{if } c_i < 0 \end{cases}$$
   Update $y_i \leftarrow y_i^{\text{new}}$ and incrementally maintain $Sy \leftarrow Sy + S_{:, i}(y_i^{\text{new}} - y_i)$ in $O(m)$ time ($O(m^2)$ per sweep).
3. **Periodic drift refresh**: Recompute full `matvec(S, y)` every **25 iterations** (`total_iters % 25 == 0`) to eliminate accumulated incremental roundoff, and break as soon as $\epsilon_{\text{rc}}(y) \le \text{tol}$.
4. **Final weight normalization & Euler risk-contribution audit**:
   Scatter $w_{\mathcal{A}_a} = \max(S_{\text{target}} \cdot y_a / \sum_k y_k,\; 0.0)$ (`0.0` outside $\mathcal{A}$), then delegate final $\sigma_p^2$, $\sigma_p$, and fractional risk contributions $\mathrm{rc}_a = w_a (S w)_a / (w^\top S w)$ to L2 Depth-0 `alfars_risk::{portfolio_variance, portfolio_vol, risk_contributions}` (see [spectral-and-risk-attribution.md](../alfars-risk/spectral-and-risk-attribution.md)), setting `max_budget_error = max_a |rc_a - b_norm_a|` and `converged = (max_budget_error <= tol)`.

### 2.4 Hierarchical Group Risk-Budget Expansion (`resolve_group_risk_budgets`)

Absorbed vertically from `alfars-lab/src/research_opt.rs` (reserved in ADR-012) to co-locate group risk-budget expansion directly with `solve_risk_budget`:

- **`normalize_group_key(raw: &str) -> String`**: Trims whitespace; if the trimmed text parses as a finite `f64` with zero fractional part (`v.fract() == 0.0`) inside `[i64::MIN, i64::MAX]`, canonicalizes to integer decimal text (`"1.0"`, `" 2.00 "` → `"1"`, `"2"`); otherwise returns the trimmed string verbatim.
- **`group_labels_row_from_ids(group_ids, group_labels, group_map)`**: Maps each integer `gid` to `Option<String>`: returns `group_labels.get(&gid)` if present; maps `gid == -1` to `None` whenever `-1` is an unmapped sentinel (not an explicit key in `group_labels` or value in `group_map`); otherwise formats `gid.to_string()`.
- **`resolve_group_risk_budgets(rb, act_idx, group_ids_row)`** over active eligible indices `act_idx`:
  - **`EqualGroup`**: Counts active members $n_g > 0$ per distinct non-`None` group label (`BTreeMap<&str, usize>`). Letting $K_{\text{act}}$ be the number of active groups (error if $K_{\text{act}} = 0$), assigns each active asset $i$ in group $g$:
    $$b_i = \frac{1}{K_{\text{act}} \cdot n_g} \qquad \text{(and } b_i = 0.0 \text{ if group is } \texttt{None}\text{)}$$
  - **`GroupMap(map)`**: Indexes both exact keys `k` and `normalize_group_key(k)`. For each active group $g$ with $n_g > 0$, looks up $w_g$ (trying exact label then normalized key, defaulting to `0.0`), retains finite $w_g > 0$, accumulates $W = \sum_{g: w_g > 0} w_g$ (error if $W \le 0$ or non-finite), and assigns:
    $$b_i = \begin{cases} \dfrac{w_g / W}{n_g} & \text{if } g \text{ active and } w_g > 0 \\ 0.0 & \text{if } w_g \le 0, \text{ missing, or } \texttt{None} \end{cases}$$
    Dynamic renormalization across active groups guarantees $\sum_{i \in g} b_i = w_g / W$ and $\sum_i b_i = 1$ even when some groups have zero eligible constituents on date $t$, while zero-budget assets are cleanly excluded by `solve_risk_budget`.

---

## 3. Complexity, Tolerances & Edge-Case Summary

Let $N$ be full universe size, $n = |\mathcal{V}| \le N$ variable assets, $T$ compact return sessions, $K \ge 1$ style factors, $G$ industries, $p \in \{0, 1\}$ carried-book flag, and $m = |\mathcal{A}|$ active positive-budget ERC assets.

| Kernel | Time Complexity | Auxiliary Space |
|---|---|---|
| `controls::prepare` (pinning, axis/date/fingerprint joins) | $O(N \log N + T \cdot n_c + N \cdot K)$ | $O(N + G)$ |
| `controls` diagonal-$P$ & sparse-$A$ assembly | $O(n(T + K))$ | $O(n(T + K))$ (vs. $O(n^2)$ dense $P$) |
| `amd::order` symbolic KKT fill preflight | $O(D + \text{nnz}(K))$ heuristic minimum-degree | $O(\text{kkt\_entries} + D)$ |
| `controls` Clarabel QDLDL solve (low-rank lift) | $O(I_{\text{ipm}} \cdot (n(T + K)^2 + (T + K)^3))$ | $O(\text{kkt\_entries} + \text{info.lnz})$ |
| `erc::solve_risk_budget` (Phase 1 Spinu Newton) | $O(I_{\text{newt}} \cdot m^3)$ ($I_{\text{newt}} \approx 5\text{--}12$ quadratic conv.) | $O(m^2)$ |
| `erc::solve_risk_budget` (Phase 2 Roncalli CCD fallback) | $O(I_{\text{ccd}} \cdot m^2)$ ($I_{\text{ccd}} \le \max(\text{max\_iter}, 500)$) | $O(m^2)$ |
| `erc::resolve_group_risk_budgets` | $O(|\text{act\_idx}| \log G)$ | $O(|\text{act\_idx}| + G)$ |

| Invariant / Edge Case | Exact Rule / Tolerance |
|---|---|
| `controls` Clarabel internal tolerances | `tol_feas = 0.01 * tol`, `tol_gap_abs = tol_gap_rel = min(0.01 * tol, 1e-15)`, `static_regularization_constant = 1e-10` |
| `controls` independent post-solve acceptance | `max_constraint_violation <= solver.tolerance` on both raw and cleaned effective weights; fixed pins bit-exact |
| `numerics::clean_numerical_zero_weights` | Fails closed if total negative mass $> \min(\text{tol}, 10^{-12})$ or non-finite |
| `erc` Newton convergence criterion | $\epsilon_{\text{rc}}(y) \le \text{tol} \;\wedge\; \epsilon_g(y) \le \max(\text{tol}, 10^{-9})$ (Armijo $c_1 = 10^{-4}$, boundary cap $0.99$, $\le 50$ halvings) |
| `erc` diagonal / single-asset / zero-target edge cases | Exact closed form in `0` iterations (`"closed_form"`, `"zero_target"`, `"empty"`, or diagonal $y^{(0)}$) |
| `erc` zero / negative / `NaN` budget entries | Excluded cleanly ($w_i = 0.0, \text{RC}_i = 0.0$); remaining active budgets renormalized to sum to `1.0` |
| `erc` oracle verification tolerance | `atol = 1e-8` on weights and fractional risk contributions vs. pure-NumPy Spinu Newton oracle (see [prep-heuristic-and-qp-oracle.md](./prep-heuristic-and-qp-oracle.md#3-independent-offline-pure-numpy-reference-oracle-contract-qp_optimizer_oraclepy)) |
