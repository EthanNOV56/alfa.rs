# `alfars-strat` Strictly Causal Online Expert Stacking & Live-Row Parity

> Layer: **L2 Pure-Compute Alpha Modeling Plane (`alfars-strat`)** · Governing ADR: [ADR-011](../../../decisions/ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md) · Architecture: [alfars-strat.md](../../../architecture/modules/l2/alfars-strat.md)

This document specifies the strictly point-in-time (PIT) online expert stacking engine (`online`: **Fixed-Share** and **Discounted-MWU**), its monotone delayed-feedback cursor enforcing zero-drift truncation invariance, cross-sectional Rank-IC loss evaluation with exact average-rank tie handling, summary diagnostics (`N_eff` and one-way weight turnover), and bit-exact batch-to-live inference and stateless blending (`synthesis::blend_live_rows`).

---

## 1. Strict PIT Causality Invariant (`s + purge_gap <= t`)

Online expert stacking combines $K \ge 1$ lagged (`lag_sessions == 1`) cross-sectional factor or model score panels over $T$ trading dates and $N$ instruments starting from `start_idx`.

### 1.1 Label Settlement & Minimum Purge Derivation
- At panel row $t$, every input expert panel `experts[k][t, :]` contains signals formed strictly from market data through the close of session $t - 1$.
- A training label `labels[s, :]` evaluated at panel row $s$ settles at the close of session $s + h_{\text{label}}$, where $h_{\text{label}} = \text{required\_purge\_sessions}$ is derived from the label AST (`h` for `fwd_ret(price, h)`, `0` for `fwd_ret_c2c` or same-day `close / prev_close - 1`; see [purged-walkforward-and-linear-solvers.md](./purged-walkforward-and-linear-solvers.md#22-purged-forward-return-target-construction-compute_fwd_ret_plane)).
- For realized feedback from row $s$ to be causally observable when computing weights for decision row $t$ (at close of $t - 1$), settlement must occur on or before $t - 1$:
  $$s + h_{\text{label}} \le t - 1 \iff s + (h_{\text{label}} + 1) \le t$$
- Accordingly:
  - `OnlineExpertConfig::validate()` enforces `purge_gap >= 1` (plus `eta > 0`, `alpha_share in [0, 1]`, `discount in (0, 1]`, `min_obs >= 2`).
  - Research and live orchestration enforce `min_online_purge_gap = required_purge_sessions + 1` and fail closed with a lookahead error if an explicit user override satisfies `purge_gap < min_online_purge_gap`.

### 1.2 Monotone Delayed-Feedback Cursor & Zero-Drift Truncation Invariance
`run_online_expert` maintains an integer release cursor `next_update_s = start_idx` paired with mutable `OnlineExpertState`. For each scoring date $t = \text{start\_idx} \dots T - 1$:

```mermaid
flowchart LR
    T["Scoring Date t (start_idx .. T-1)"] --> Q{"next_update_s + purge_gap <= t ?"}
    Q -- "Yes" --> U["Apply realized feedback at s = next_update_s; next_update_s += 1"]
    U --> Q
    Q -- "No (all settled dates released)" --> R["Record weights[t, :] and n_eff[t]"]
    R --> S["Score row t via score_row_into (optional post_zscore)"]
```

- **Prefix-only causal dependency**: At date $t$, `state.weights` depends exclusively on expert rows $[\text{start\_idx} ..= t - \text{purge\_gap}]$ and labels $[\text{start\_idx} ..= t - \text{purge\_gap}]$, and `scores[t, :]` additionally reads only `experts[:, t, :]` and `mask[t, :]`.
- **Bit-exact truncation invariance (`audit_truncation(..., tol=0.0)`)**: Truncating the input panels at any intermediate cutoff $T_{\text{cut}} \le T$ executes the **exact same sequence of IEEE-754 floating-point instructions** in identical order for every $t < T_{\text{cut}}$, guaranteeing `to_bits()`-identical `weights`, `n_eff`, and `scores` across all $t < T_{\text{cut}}$.
- **Purge-gap isolation**: Perturbing all labels on dates $s > t_{\text{probe}} - \text{purge\_gap}$ leaves `weights`, `n_eff`, and `scores` at every $t \le t_{\text{probe}}$ bit-for-bit unchanged.
- **Degenerate `start_idx >= n_dates`**: Returns all-`NaN` output planes with `n_updates = 0` without error.

---

## 2. Expert Plane Alignment & Cross-Sectional Loss Computation

### 2.1 Expert Plane Assembly (`build_expert_planes`)
Before running `run_online_expert`, `build_expert_planes` constructs $K$ row-major `(run_dates, N)` score planes, a unified boolean `active_mask`, and per-cell `cell_missing: Vec<Option<MissingReason>>`:

1. **Unified eligibility precedence** (per cell):
   - Explicit mask excluded (`resolved_mask[cell] == false`) $\implies$ `Some(MissingReason::NotInUniverse)`, `active = false`.
   - Any expert carries `Some(MissingReason::NotTradable)` $\implies$ `Some(MissingReason::NotTradable)`, `active = false`.
   - Any expert carries `Some(MissingReason::NotInUniverse)` $\implies$ `Some(MissingReason::NotInUniverse)`, `active = false`.
   - Otherwise `None`, `active = true`.
2. **Per-expert cross-sectional standardization**: For each expert $k \in 0..K$ and date $d \in 0..\text{run\_dates}$, copies finite values where `active_mask[cell] && f_miss[cell].is_none()` (leaving inactive/missing entries as `f64::NAN`), then invokes `transform_cs_row_in_place(row, feature_transform)` (`None`, `CsRank`, `CsZScore`, or `CsRankGauss`). Missing expert cells are **never imputed**; scoring renormalizes strictly over finite experts per asset.

### 2.2 Bounded Rank-IC Loss (`OnlineLossKind::RankIc`) & Average-Rank Ties
`OnlineLossKind` is defined as an extensible enum with `RankIc` (`"rank_ic"`) as its sole implemented variant in ADR-011:

$$\ell_{s, k} = \operatorname{clip}\!\left(\frac{1 - \rho_{\text{Spearman}}(e_{s, k},\ y_s)}{2},\ 0.0,\ 1.0\right) \in [0, 1]$$

so perfect cross-sectional monotonicity ($\rho = +1$) incurs $\ell = 0.0$, zero correlation ($\rho = 0$) incurs neutral loss $\ell = 0.5$, and perfect inversion ($\rho = -1$) incurs $\ell = 1.0$.

1. **Exact average-rank tie handling (`average_ranks`)**:
   - Given finite slice `values` of length $m$, initializes index permutation `order = (0..m)` and sorts stably by `values[a].total_cmp(&values[b])` in $O(m \log m)$.
   - Partitions `order` into maximal equal-value tie runs $[i, j)$ (`values[order[j]] == values[order[i]]`) and assigns every member the 1-based mid-rank:
     $$\bar{r} = \frac{(i + 1) + j}{2}$$
2. **Spearman correlation (`spearman_rank_ic`)**:
   - Computes Pearson correlation on `(rx, ry) = (average_ranks(xs), average_ranks(ys))`:
     $$\rho = \operatorname{clip}\!\left(\frac{\sum_{i=1}^m (r_{x,i} - \bar{r}_x)(r_{y,i} - \bar{r}_y)}{\sqrt{v_x \cdot v_y}},\ -1.0,\ 1.0\right)$$
   - Returns `None` if $m < 2$, `xs.len() != ys.len()`, or either rank sum-of-squares is degenerate ($v_x \le 10^{-18}$ or $v_y \le 10^{-18}$).

### 2.3 Two-Tier Skip & Neutral-Loss Rules (`update_for_date`)
Realized feedback on mature date $s$ follows two strict guards to prevent missing data or constant cross-sections from distorting weights:

1. **Date-level skip (no state update; `weights`, `cum_loss`, and `n_updates` unchanged)**:
   - Collect all assets $i \in 0..N$ with `mask[s, i] == true` (when present) and finite $y_{s, i}$ into `(valid_indices, valid_y)`.
   - Skip the entire date if `valid_indices.len() < config.min_obs` (default `min_obs = 5`, minimum `2`).
   - Skip the entire date if the realized label vector is constant (`valid_y.iter().all(|&v| v == valid_y[0])`).
   - After scanning all $K$ experts, skip the entire date if **no** expert produced a valid non-degenerate Rank-IC (`!any_valid_expert`).
2. **Per-expert neutral fallback (when at least one other expert on date $s$ is valid)**:
   - For each expert $k$, intersect `valid_indices` with finite `experts[k][s, i]` into reusable buffers `(xs, ys)`.
   - If `xs.len() < config.min_obs` or `spearman_rank_ic(&xs, &ys)` returns `None`, assign neutral loss $\ell_{s, k} = 0.5$ — neither penalizing nor rewarding temporary expert unavailability.

---

## 3. Fixed-Share vs. Discounted-MWU Updates & Diagnostics

`OnlineExpertState::new(K)` initializes uniform simplex weights $w_0 = (1/K, \dots, 1/K)$, cumulative losses $L_0 = (0, \dots, 0)$, reusable $O(K)$ scratch buffers (`scratch_logits`, `scratch_v`), and `n_updates = 0`.

### 3.1 Numerically Stabilized Softmax (`softmax_in_place`)
Both update rules normalize exponential weights in log-space to eliminate overflow and underflow:

$$L_{\max} = \max_{1 \le k \le K} z_k, \qquad e_k = \exp(z_k - L_{\max}), \qquad Z = \sum_{k=1}^K e_k$$
$$\operatorname{softmax}(z)_k = \begin{cases} e_k / Z & \text{if } Z > 0 \text{ and } Z \text{ is finite} \\ 1 / K & \text{otherwise (safe uniform fallback)} \end{cases}$$

### 3.2 `OnlineExpertMethod::FixedShare` (Herbster & Warmuth 1998)
Designed for fast adaptation across non-stationary alpha regime shifts (core defaults: `eta = 2.0`, `alpha_share = 0.05`; pipeline defaults: `eta = 1.0`, `alpha_share = 0.05`):

1. **Log-space multiplicative loss update** (flooring $w_k$ at $10^{-300}$ so $\ln(w_k)$ never evaluates $\ln(0) = -\infty$):
   $$z_k = \ln\!\big(\max(w_{t, k},\ 10^{-300})\big) - \eta \cdot \ell_{s, k}, \qquad v = \operatorname{softmax}(z)$$
2. **Uniform share-mixing pool**:
   $$w_{t+1, k} = (1 - \alpha_{\text{share}}) \cdot v_k + \frac{\alpha_{\text{share}}}{K}$$

- **Invariants**: Preserves $\sum_{k=1}^K w_{t+1, k} = 1$ (up to $O(\epsilon_{\text{mach}})$) and maintains a strict positive lower floor $w_{t+1, k} \ge \alpha_{\text{share}} / K$. Even after a prolonged losing streak, a recovering expert regains dominance within a few sessions rather than suffering exponential weight death.

### 3.3 `OnlineExpertMethod::DiscountedMwu`
Designed for smooth exponential forgetting without uniform floor drag (core default: `discount = 0.95`; pipeline default: `discount = 0.98`, $\gamma \in (0, 1]$):

$$L_{t+1, k} = \gamma \cdot L_{t, k} + \ell_{s, k}, \qquad w_{t+1} = \operatorname{softmax}(-\eta \cdot L_{t+1})$$

- **Invariants**: Since $\ell_{s, k} \in [0, 1]$, discounted cumulative losses stay strictly bounded in $[0,\ \frac{1}{1 - \gamma}]$ whenever $\gamma < 1$, preventing unbounded log-weight growth over multi-decade histories while providing an effective memory half-life of $\ln(0.5) / \ln(\gamma)$ update sessions.

### 3.4 Combined Row Scoring & Summary Diagnostics (`OnlineExpertOutput::summarize`)
1. **Cross-sectional scoring (`score_row_into`)**:
   - For each asset $i \in 0..N$: if `mask_row[i] == false`, write `f64::NAN`. Otherwise renormalize across finite experts:
     $$\hat{s}_{t, i} = \frac{\sum_{k:\, e_{t, k, i} \text{ finite}} w_{t, k} \cdot e_{t, k, i}}{\sum_{k:\, e_{t, k, i} \text{ finite}} w_{t, k}}$$
     emitting `f64::NAN` whenever the finite-weight denominator is $\le 0.0$.
   - When `config.post_zscore == true`, applies `transform_cs_row_in_place(out, FeatureTransformKind::CsZScore)` (`ddof = 1`, `relative_floor = 1e-12`).
2. **Effective number of experts ($N_{\text{eff}}$)**:
   $$N_{\text{eff}}(t) = \begin{cases} \left(\sum_{k=1}^K w_{t, k}^2\right)^{-1} & \text{if } \sum_{k=1}^K w_{t, k}^2 > 0 \\ 0.0 & \text{otherwise} \end{cases} \in [1, K]$$
   where $N_{\text{eff}} = K$ indicates equal weighting and $N_{\text{eff}} \to 1$ indicates concentration in a single expert.
3. **Summary metrics over active scored range $[\text{score\_start}, \text{score\_end}]$**:
   - `mean_n_eff` and `min_n_eff` aggregate all finite $N_{\text{eff}}(t)$ in `score_start..=score_end` (both `NaN` if none are finite).
   - **One-way daily weight turnover**:
     $$\text{weight\_turnover} = \begin{cases} \dfrac{1}{|P|} \sum_{t \in P} \dfrac{1}{2} \sum_{k=1}^K |w_{t, k} - w_{t-1, k}| & |P| > 0 \\ 0.0 & |P| = 0 \end{cases}$$
     where $P$ is the set of dates $t \in [\text{score\_start} + 1,\ \text{score\_end}]$ for which both $w_{t-1}$ and $w_t$ are all-finite.

---

## 4. Batch vs. Live-Row Parity & Stateless Blending

### 4.1 Bit-Exact Live Parity (`live_weights_as_of`, `predict_online_live_row`, `score_online_expert_live_row`)
Batch replay (`run_online_expert`) and single-step close-of-day live inference share the **exact same state transition and scoring primitives**, yielding bit-identical (`to_bits()`) outputs:

- **`live_weights_as_of(..., as_of_idx, config)`**: Runs the identical loop `while s < n_dates && s + config.purge_gap <= as_of_idx { state.update_for_date(...); s += 1; }` on a fresh `OnlineExpertState::new(K)`.
  - For any historical index $t < T$, passing `as_of_idx = t` replays the exact same sequence of updates as `run_online_expert` before scoring row $t$.
  - At the live edge (close of session `as_of_idx`, targeting next-open execution $t_{\text{exec}} = \text{as\_of\_idx} + 1$), `research_online_live_row` passes `hist_dates = as_of_idx + 1` and horizon `as_of_idx + 1`, incorporating every realized label satisfying $s + \text{purge\_gap} \le \text{as\_of\_idx} + 1$ (i.e., settled by close of `as_of_idx`) and zero future rows.
- **`predict_online_live_row`**: Validates lengths and delegates directly to `score_row_into(...)` — the exact inner kernel invoked per date by `run_online_expert`.
- **`score_online_expert_live_row`**: Orchestrates optional `feature_transform` preprocessing around `live_weights_as_of` + `predict_online_live_row` and returns `LiveOnlineExpertOutcome { scores, weights, n_eff, n_updates }`:
  - Fast path when `feature_transform == FeatureTransformKind::None`: zero copies of historical or live slices.
  - Otherwise transforms every historical date row and every live expert row through `transform_and_impute_cs_row(row, mask, feature_transform, ImputePolicy::Drop)` so inactive/masked entries stay `NaN` and CS transforms match `build_expert_planes` bit-for-bit.

### 4.2 Stateless Live Blending (`synthesis::blend_live_rows` vs. `preview_ext`)
For static/fixed-weight multi-model or multi-factor ensembles, `blend_live_rows` (absorbed into `synthesis`) matches `preview_ext(..., MissingPolicy::Renormalize)` bit-for-bit on a single unlagged bar-`as_of` row:

| Method Name / Alias | Per-Signal Row Transform | Missingness & Normalization |
|---|---|---|
| `rank_average` / `rank_avg` | `CsRank` ($[-0.5, +0.5]$) | $\sum w_j \tilde{x}_{j,i} / \sum |w_j|$ over finite signals (`den > 1e-12`) |
| `zscore_average` / `zscore_avg` / `zscore_weighted` | `CsZScore` (`ddof = 1`) | Renormalized by $\sum |w_j|$ over finite signals |
| `rank_gauss_average` / `rank_gauss_avg` | `CsRankGauss` (Blom $\Phi^{-1}$) | Renormalized by $\sum |w_j|$ over finite signals |
| `equal_weight` / `average` | `None` (mask-sanitized finite) | Renormalized by $\sum |w_j|$ over finite signals |
| `weighted_sum` / `linear` | `None` (mask-sanitized finite) | Unnormalized $\sum w_j x_{j, i}$ (emitted when $\sum |w_j| > 10^{-12}$) |

---

## 5. Complexity & Independent Oracle Verification

Let $T$ be dates, $K$ experts, and $N$ assets.

| Operation | Time Complexity | Auxiliary Working Space |
|---|---|---|
| `build_expert_planes` (`None` / `CsZScore` vs. `CsRank` / `CsRankGauss`) | $O(T \cdot K \cdot N)$ / $O(T \cdot K \cdot N \log N)$ | $O(T \cdot K \cdot N)$ output |
| `update_for_date` (`spearman_rank_ic` + `average_ranks` + weight update) | $O(K \cdot N \log N)$ per mature date | $O(N + K)$ |
| `run_online_expert` (full causal trajectory) | **$O(T \cdot K \cdot N \log N)$** | $O(N + K)$ scratch $+ O(T \cdot N + T \cdot K)$ output |
| `live_weights_as_of` + `predict_online_live_row` | $O(T_{\text{hist}} \cdot K \cdot N \log N)$ | $O(N + K)$ |
| `OnlineExpertOutput::summarize` | $O(T \cdot K)$ | $O(1)$ |
| `blend_live_rows` | $O(K \cdot N \log N)$ (or $O(K \cdot N)$) | $O(K \cdot N)$ |

- **Independent oracle gate (`py-alfars/tests/oracles/walk_forward_oracle.py`, ADR-011 Stage 3)**: Implements Fixed-Share and Discounted-MWU with average-rank Spearman Rank-IC purely in NumPy/SciPy (zero `alfars` imports), asserting `abs_tol = 1e-12` on `weights`, `n_eff`, `scores`, and `weight_turnover`, exact NaN mask agreement, and `tol = 0.0` bit-exact truncation invariance (see [verification-and-oracles.md](../../../architecture/verification-and-oracles.md)).
