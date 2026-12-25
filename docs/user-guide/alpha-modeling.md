# Alpha Modeling & Walk-Forward Learning (`alfars-learn`, `alfars-strat`)

Alpha modeling separates pure numerical/tensor causal learning (**L2a `alfars-learn`**) from financial domain workflows (**L2b `alfars-strat`**): `alfars-learn` owns domain-neutral purged walk-forward scheduling, penalized linear solvers (`StatOxide 0.7.0`), causal cross-impact walk-forward CV, pure-Rust `ArborSum 0.2.1` GBDT, and optional `burn 0.22.1` neural training; `alfars-strat` binds financial factor panels, missing-value semantics, online expert stacking, signal blending, and ecological role guardrails (`Feature` / `AlphaScore` / `DirectWeights`).

All modeling workflows share a single authoritative date-index scheduler (`RefitCadence::TradingDays` or `RefitCadence::CalendarYear`), identical cross-sectional preprocessing kernels (delegated to `alfars-expr`), and bit-exact batch-to-live inference parity.

## Modeling Workflows

### 1. Walk-Forward Penalized Linear Models (`LinearSpec` / `lab.strat.research_linear`)

Fits cross-sectional linear combinations over purged expanding or rolling windows using $O(p^2)$ prefix-Gram sufficient statistics (`GramStats` / `PrefixGrams`) and date-grouped purged TimeSeriesSplit cross-validation:

- **Supported models**: `ols`, `ridge`, `ridge_cv`, `lasso`, `lasso_cv`, `elastic_net`, `elastic_net_cv`, and label-free `equal_weight` (optionally with explicit `weights`).
- **Constraints & post-processing**: non-negativity (`positive=True`), intercept fitting (`fit_intercept=True`), L1 weight normalization (`l1_normalize=True`), box-constrained simplex projection (`min_feature_weight` / `max_feature_weight`), cross-sectional feature transforms (`none`, `cs_rank`, `cs_zscore`, `cs_rank_gauss`), missing-value imputation (`zero`, `median`, `drop`), and optional `post_zscore=True`.
- **Canonical fingerprinting**: `LinearSpec.fingerprint` exposes a deterministic 16-character canonical SHA-256 hex digest matching `LgbmSpec.fingerprint` and `OnlineExpertSpec.fingerprint`.

```python
import alfars as al

res = lab.strat.research_linear(
    {"mom": "cs_zscore(ts_delta(close, 20) / ts_delay(close, 20))", "rev": "-ts_delta(close, 5) / ts_delay(close, 5)"},
    model="ridge",
    alpha=1.0,
    label="cs_rank_gauss(fwd_ret(vwap, 5))",
    fit_window=("2023-01-03", "2023-06-30"),
    inference_window=("2023-07-03", "2023-12-29"),
    cadence_days=20,
    fit_mode="rolling",
    rolling_window_days=120,
    purge_gap=5,
    feature_transform="cs_rank",
    impute="median",
)
```

### 2. Strictly Causal Online Expert Stacking (`OnlineExpertSpec` / `lab.strat.research_online`)

Dynamically reweights $K \ge 1$ lagged factor or model score streams day by day using regret-minimizing multiplicative updates over bounded cross-sectional Spearman Rank-IC loss $\ell_{s,k} = (1 - \rho_{\text{Spearman}}(e_{s,k}, y_s)) / 2 \in [0, 1]$:

- **Algorithms**:
  - `fixed_share` (Herbster–Warmuth): log-space multiplicative loss update followed by uniform share mixing $w'_{k} = (1 - \alpha_{\text{share}}) v_k + \alpha_{\text{share}} / K$, preserving a positive weight floor for rapid recovery across regime shifts.
  - `discounted_mwu`: exponentially discounted cumulative loss $L_{t+1, k} = \gamma L_{t, k} + \ell_{s, k}$ mapped through max-shifted softmax $\operatorname{softmax}(-\eta L_{t+1})$.
- **Diagnostics & direct interoperability**: `OnlineExpertResult` exposes integer epoch-day `.dates` alongside ISO `.date_strs` (matching `StratPreview`, `StratLinearResearch`, and `StratLgbmResearch`), daily `.weights`, effective expert count `.n_eff` ($1 / \sum w_k^2$), one-way `.weight_turnover`, and `.n_updates`. It passes directly into `lab.backtest(...)`, `lab.backtest_quantiles(...)`, `lab.opt.optimize(...)`, `lab.opt.backtest(...)`, and downstream `lab.strat.*` calls without `.to_factor()`.

```python
online = lab.strat.research_online(
    {"lin": res, "mom": "cs_rank(ts_delta(close, 20) / ts_delay(close, 20))"},
    fit_window=("2023-07-03", "2023-09-29"),
    inference_window=("2023-10-09", "2023-12-29"),
    method="fixed_share",
    eta=1.5,
    alpha_share=0.05,
    label="fwd_ret(vwap, 1)",
    purge_gap=2,
)
bt = lab.backtest(online, top_k=10)
```

### 3. Pure-Rust Walk-Forward GBDT (`LgbmSpec` / `lab.strat.research_lgbm`)

Runs deterministic walk-forward GBDT training and inference through pure-Rust, `#![forbid(unsafe_code)]` [`arborsum-core` / `arborsum-gbdt 0.2.1`](https://crates.io/crates/arborsum-gbdt) isolated strictly inside L2a `alfars-learn::gbdt` (zero C++/CMake build dependency and zero Python LightGBM runtime in the production path, with exact LightGBM v4 `.txt` model export/import interop):

- Supports `regression`/`l2`, `l1`/`mae`, `huber`, `quantile`, `poisson`, `tweedie`, `binary`, `multiclass`/`softmax` (with `num_class >= 3`), **listwise/pairwise cross-sectional ranking** (`lambdarank`, `rank_xendcg`, with per-date query groups constructed automatically and configurable `ndcg_truncation`), `boosting_type` (`"gbdt"` or `"goss"`), and named or positional `monotone_constraints` validated against active feature ordering.
- Supports `refit_cadence` (`"calendar_year"` or trading-day cadence), per-row `sample_weight_expr`, chronological validation splits (`eval_frac`) with `early_stopping_rounds`, and whole-date `train_stride` subsampling.
- Guarantees bit-exact (`0`-ULP) `1T == NT` thread-count determinism under `deterministic=True`.
- Preserves native feature `NaN`s for split routing while propagating `MissingReason::NotInUniverse` and `MissingReason::NotTradable` masks unchanged.

### 4. Optional Pure-Rust Walk-Forward Neural Models (`NeuralSpec` / `lab.strat.research_neural`)

`NeuralSpec` and `lab.strat.research_neural` are **unconditionally exposed** on the Python and Rust surfaces regardless of build flags so research configs stay portable across wheels. Check `al.compiled_features()["nn"]` at runtime; builds without `--features nn` fail closed cleanly with `RuntimeError` (`optional feature 'nn' is disabled`).

When built with `--features nn` (`just build-nn`, backed by pure-Rust `burn 0.22.1` `burn-flex`+`simd`+`rayon`, or `--features nn-cuda` / `nn-wgpu`):

- **Architectures**: `ConditionedMlp` (with optional causal macro-series LSTM encoder) and `CausalConvTransformer` (causal depthwise temporal convolution + attention over rolling sequences with contiguous `train → eval` history warmup across purge gaps).
- **Differentiable Subspace Projection**: `SubspaceProjectionKind` (`"none"`, `"intercept_only"`, `"basis_matrix"`) projects predictions orthogonally against precomputed per-date rank-revealing SVD bases $Q_t$ ($P_t = I - Q_t Q_t^\top$) inside the autodiff graph and in full `f64` precision at OOS evaluation.
- **Financial & General Losses**: `mse`, `huber`, `projected_sharpe` (smooth overlap-pair turnover + L2), `net_sharpe` (mask-outside-sqrt smooth L1 turnover & shorting cost), and `moment_minimax` (adversarial pricing-error minimization with detached saddle updates).
- **Deterministic Multi-Seed Averaging**: Per-seed parameter initialization is serialized under a process-global RNG lock and averaged across configured `seeds` after exact `f64` projection and loss-matched scaling.

### 5. Three-Ecological-Slot `Pipeline` (`Feature` · `AlphaScore` · `DirectWeights`)

Every supervised model spec (`LinearSpec`, `LgbmSpec`, `OnlineExpertSpec`, `NeuralSpec`) accepts `role="feature" | "alpha_score" | "direct_weights"` (default `"alpha_score"` for full backward compatibility):

1. **Slot 1 — `role="feature"` (`Pipeline(learned_features=...)`)**: Runs purged walk-forward models **before** downstream factors and models, registering each strictly causal OOS prediction as a lagged `FactorValueRecord` addressable by downstream factor expressions and models.
2. **Slot 2 — `role="alpha_score"` (`Pipeline(models=...)`)**: Standard alpha signal workflow feeding `BlendSpec` → `BookSpec` (`kkt`/`qp`/`admm`/`erc`) → `ExecutionSpec`.
3. **Slot 3 — `role="direct_weights"` (`Pipeline(..., direct_weights_guardrail=al.DirectWeightsGuardrail(...))`)**: End-to-end weight-predicting models bypass `BookSpec` optimization (setting both `DirectWeights` and `optimizer=` fails closed) and pass through exact 2-multiplier KKT Euclidean projection (`|w_i| <= max_abs_weight`, `sum |w_i| <= max_gross_exposure`, `lo <= sum w_i <= hi`, optional `long_only`, and PIT `zero_non_tradable`) directly into explicit-weight execution. All three slots are certified under `lab.audit_truncation(..., tol=0.0)`.

### 6. Stateless Signal Blending (`BlendSpec` / `lab.strat.preview`)

Combines multiple factors or model outputs cross-sectionally without training labels:

- **Methods**: `rank_average` (`[-0.5, +0.5]`), `zscore_average` (`ddof = 1`), `rank_gauss_average` (Blom $\Phi^{-1}$), and `equal_weight`.
- **Missing policies**: `renormalize` (reweight across available finite signals per asset), `zero`, or `drop`.
- Convert to a `lag_sessions == 1` factor via `preview.to_factor(name=None)`.

## Purged Causal Boundary & Truncation-Invariance Proof

`alfars-expr` enforces a causal firewall rejecting forward-looking operators during feature evaluation; forward-return training targets enter exclusively through `alfars-strat::preprocess::compute_fwd_ret_plane` over AST-checked `LabelFwdNode` terms (`fwd_ret(price, h)` with settlement offset $h$, or `fwd_ret_c2c(price, h)` with offset $0$):

- **Walk-forward linear & LightGBM**: every window enforces $\text{train\_end}_k + \text{effective\_purge} < \text{inf\_start}_k$, where `effective_purge >= required_purge_sessions` (explicit overrides smaller than the label horizon fail closed with `LookaheadError`).
- **Online experts**: every weight update at decision date $t$ incorporates feedback strictly from past rows $s$ satisfying $s + \text{purge\_gap} \le t$, with `purge_gap >= required_purge_sessions + 1 >= 1`.
- **Single-row live parity (`predict_live` / `run_pseudo_prod`)**: close-of-day live inference at session `as_of` targets next-session execution $t_{\text{exec}} = \text{as\_of} + 1$ using the exact same preprocessing, scheduling (`AnchoredCadence`, `FixedFitWindow`, `LatestExpanding`), and scoring kernels as batch walk-forward evaluation.
- **Mechanical zero-lookahead proof**: verify any `Pipeline` containing `LinearSpec`, `OnlineExpertSpec`, `LgbmSpec`, or `BlendSpec` with:

```python
audit = lab.audit_truncation(
    pipe,
    fit_window=("2023-01-03", "2023-06-30"),
    inference_window=("2023-07-03", "2023-12-29"),
    trunc_dates=["2023-09-15", "2023-11-15"],
    tol=0.0,
)
assert audit.passed and audit.max_abs_diff == 0.0
```

## Independent Verification

Walk-forward linear solvers (explicit raw-slice NumPy regression without prefix-Gram differencing), bounded-simplex projections, strictly causal Fixed-Share and Discounted-MWU online expert updates, cross-sectional transforms, and preview blending are continuously cross-checked in CI against the zero-`alfars`-import reference oracle [`py-alfars/tests/oracles/walk_forward_oracle.py`](../../py-alfars/tests/oracles/walk_forward_oracle.py) (`tests/test_human_oracles.py`).
