# Upstream Math, Tree & Statistics Migration Checklist (`LinearSpan` / `ArborSum` / `StatOxide`)

> **Status**: `WIP` — Repository-wide audit across all `21` Rust workspace crates (`crates/*`) and the production Python package (`py-alfars/alfars/`, excluding `tests/oracles/`).
>
> **Ecosystem Policy**:
> 1. **Domain-neutral primitives sink into in-house upstream infrastructure** (`LinearSpan` for linear algebra, `ArborSum` for tree models, `StatOxide` for statistics, inference & numerical optimization) — including L1 `alfars-data` rollup statistics and `alfars-expr` exact/DD arithmetic.
> 2. **Quant-specialized semantics remain in `alfa.rs`** as thin domain wrappers (PIT/causality, panel SoA + `MissingReason` masks, trading/execution/risk/valuation contracts, financial derivatives lattices, GP symbolic ASTs), calling domain-neutral upstream base primitives.
> 3. **Uniform ecosystem switch**: Upstream (`StatOxide` included) and `alfa.rs` converge onto in-house `LinearSpan`, `ArborSum`, and `StatOxide`.
> 4. **Panel storage & zero-copy matrix views (cross-sectional first)**: Keep `PanelCore` (`channel_date_instrument_c`) flat contiguous `(dates × symbols)` = `(T × N)` row-major so each trading date's cross-section `&buf[t*N..(t+1)*N]` stays L1/L2 cache-contiguous and zero-copy with NumPy C-order (and byte-identical to `(N × T)` column-major for zero-copy `LinearSpan` views). Retire `ndarray` from `alfars-expr` (the sole Rust compute crate depending on it) in favor of a thin row-major flat buffer (optionally backed by `linearspan::core::AlignedVec<f64>` for 64B SIMD alignment & `try_reserve` OOM guards) + zero-copy `linearspan::{MatRef, MatMut}` views across all L2 compute crates; keep `ndarray` strictly quarantined at the L4 `alfars-py` / `pyo3-numpy` FFI boundary.

---

## 0. Audit Posture & Upstream Issue Index

| Domain | Upstream Repo | Current `alfa.rs` Pin | Latest Upstream | Posture Summary |
|---|---|---|---|---|
| **Linear Algebra** | [`EthanNOV56/LinearSpan`](https://github.com/EthanNOV56/LinearSpan) | Not yet wired (`so-linalg 0.6.0` / `ndarray 0.17`) | `v0.1.2` | Many core primitives (`SmallQr`, `WeightedMgsBasis`, `syrk_plus_diag_into`, `SymEig::nearest_psd_in_place` / `effective_rank`, `ThinSvd`, `CscMat::from_triplets`, `strict_lnz_for_order`, `ExactAccumulator`) are **already shipped** in `v0.1.2`; remaining gaps tracked in [`LinearSpan#14`](https://github.com/EthanNOV56/LinearSpan/issues/14) & [`LinearSpan#15`](https://github.com/EthanNOV56/LinearSpan/issues/15) (plus existing [`LinearSpan#8`](https://github.com/EthanNOV56/LinearSpan/issues/8), [`#9`](https://github.com/EthanNOV56/LinearSpan/issues/9), [`#12`](https://github.com/EthanNOV56/LinearSpan/issues/12)). |
| **Tree Models** | [`EthanNOV56/ArborSum`](https://github.com/EthanNOV56/ArborSum) | `0.1.0` (isolated in `alfars-strat`) | `v0.1.3` | **Zero hand-written ML tree models / decision trees / HRP** remain workspace-wide. Sequential allocation-free predict already shipped in [`ArborSum#7`](https://github.com/EthanNOV56/ArborSum/issues/7); remaining glue tracked in [`ArborSum#15`](https://github.com/EthanNOV56/ArborSum/issues/15). |
| **Statistics & Optimization** | [`EthanNOV56/StatOxide`](https://github.com/EthanNOV56/StatOxide) | `0.6.0` (`finmath`, `diag`, `risk`, `strat`) | `v0.6.0` (+ `main`) | `so-multivar` low-rank/pairwise Ledoit-Wolf, `ewma_cov`, `hill_estimator`, `so-tsa` Hannan-Rissanen ARMA & stationary bootstrap are **already shipped** in `v0.6.0` ([`StatOxide#8`](https://github.com/EthanNOV56/StatOxide/issues/8)); equilibrated `SymEigSolver` queued on `main` ([`StatOxide#10`](https://github.com/EthanNOV56/StatOxide/issues/10)). Remaining domain-neutral gaps tracked in [`StatOxide#13`](https://github.com/EthanNOV56/StatOxide/issues/13), [`StatOxide#14`](https://github.com/EthanNOV56/StatOxide/issues/14), and [`StatOxide#15`](https://github.com/EthanNOV56/StatOxide/issues/15). |

**Clean / Zero-Finding Crates & Production Python**:
- `alfars-core`, `alfars-contracts`, `alfars-persistence`, `alfars-distributed`, `alfars-server`, `alfars`, `py-alfars/alfars/`
- `alfars-portfolio`, `alfars-executor`, `alfars-audit`, `alfars-warehouse`, `alfars-cli` (domain accounting, execution, reconciliation, and ops monitoring only).

---

## 1. Tier 0 — Immediate Internal Cleanups (Zero Upstream Blockers)

Redundant fallbacks and cross-layer duplications that can be eliminated immediately within `alfa.rs`:

- [ ] **Remove 24-line hand-written `average_ranks` fallback** behind `so_stats::rank_data` — [`crates/alfars-diag/src/stats.rs:16-47`](../../../crates/alfars-diag/src/stats.rs#L16-L47).
- [ ] **Remove 8 `.unwrap_or_else(...)` hand-written `mean`/`std` fallbacks** behind `so_stats` — [`crates/alfars-diag/src/performance.rs:93-238`](../../../crates/alfars-diag/src/performance.rs#L93-L238), [`crates/alfars-diag/src/ic.rs:187`](../../../crates/alfars-diag/src/ic.rs#L187), [`crates/alfars-diag/src/quantile.rs:859-866`](../../../crates/alfars-diag/src/quantile.rs#L859-L866).
- [ ] **Deduplicate `pearson_corr` and `pearson_corr_opt`** (~169 LOC near-identical pair) — [`crates/alfars-diag/src/stats.rs:56-232`](../../../crates/alfars-diag/src/stats.rs#L56-L232).
- [ ] **Delegate PBO `logit_mean` / `logit_median`** to `so_stats::mean` and `linear_quantile_sorted` — [`crates/alfars-diag/src/multiple_testing.rs:576-583`](../../../crates/alfars-diag/src/multiple_testing.rs#L576-L583).
- [ ] **Unify `average_ranks + pearson_corr` calls** onto `stats::rank_ic` (`so_stats::spearman_corr`) — [`crates/alfars-diag/src/verify.rs:221-235`](../../../crates/alfars-diag/src/verify.rs#L221-L235), [`crates/alfars-diag/src/quantile.rs:766-768`](../../../crates/alfars-diag/src/quantile.rs#L766-L768).
- [ ] **Deduplicate `SplitMix64` PRNG** — [`crates/alfars-diag/src/multiple_testing.rs:319`](../../../crates/alfars-diag/src/multiple_testing.rs#L319) vs [`crates/alfars-diag/src/quantile.rs:39-55`](../../../crates/alfars-diag/src/quantile.rs#L39-L55).
- [ ] **Deduplicate `summarize_active_excess` vs `summarize_excess_returns`** — [`crates/alfars-diag/src/quantile.rs:838-874`](../../../crates/alfars-diag/src/quantile.rs#L838-L874) vs [`crates/alfars-diag/src/performance.rs:293-339`](../../../crates/alfars-diag/src/performance.rs#L293-L339).
- [ ] **Switch `alfars-strat` median imputation** from `alfars_expr::kernels::cs::sorted_quantile` to `so_stats::quantile_sorted` — [`crates/alfars-strat/src/preprocess.rs:175`](../../../crates/alfars-strat/src/preprocess.rs#L175), [`crates/alfars-strat/src/preprocess.rs:299`](../../../crates/alfars-strat/src/preprocess.rs#L299).
- [ ] **Eliminate 6 L3/L4 duplications of L2 `alfars-diag`**:
  - Expose `std_rank_ic` / `icir` / `t_stat` from `alfars_diag::ic::summarize_ic_slice` and delete inline std/t-stat in [`crates/alfars-lab/src/execution/tearsheet.rs:299-313`](../../../crates/alfars-lab/src/execution/tearsheet.rs#L299-L313) and [`crates/alfars-py/src/diag.rs:248-269`](../../../crates/alfars-py/src/diag.rs#L248-L269).
  - Replace drawdown loop in [`crates/alfars-lab/src/execution/tearsheet.rs:1469-1492`](../../../crates/alfars-lab/src/execution/tearsheet.rs#L1469-L1492) with `alfars_diag::performance::compute_drawdown`.
  - Replace tracking error in [`crates/alfars-lab/src/pipeline/runner/pseudo_types.rs:598-605`](../../../crates/alfars-lab/src/pipeline/runner/pseudo_types.rs#L598-L605) with `alfars_diag::performance::summarize_excess_returns`.
  - Consolidate cross-trial Sharpe `std` and `n_eff_corr` from [`crates/alfars-lab/src/execution/reports.rs:826-837`](../../../crates/alfars-lab/src/execution/reports.rs#L826-L837) and [`crates/alfars-lab/src/governance/trial_ledger.rs:947-974`](../../../crates/alfars-lab/src/governance/trial_ledger.rs#L947-L974) into `alfars-diag::multiple_testing`.
  - Reuse `alfars_diag::ic::summarize_rank_autocorr` in [`crates/alfars-lab/src/governance/warehouse_diag.rs:206-277`](../../../crates/alfars-lab/src/governance/warehouse_diag.rs#L206-L277).
  - Reuse `alfars-diag::quantile` coverage summary in [`crates/alfars-lab/src/execution/t2_weights/quantiles.rs:92-115`](../../../crates/alfars-lab/src/execution/t2_weights/quantiles.rs#L92-L115).
- [ ] **Move inline linear batch dot-product scoring** from [`crates/alfars-lab/src/modeling/linear.rs:422-429`](../../../crates/alfars-lab/src/modeling/linear.rs#L422-L429) into L2 `alfars-strat`.

---

## 2. Linear Algebra Checklist (`LinearSpan`)

### 2.1 Ready to Adopt Now (`LinearSpan v0.1.2` Already Shipped)

- [ ] **Retire `ndarray` from `alfars-expr` (sole Rust compute crate using `ndarray`)** → replace 2D row-major `Array2<f64>` / `ArrayView2<f64>` panels with a thin row-major flat buffer (`Vec<f64>` or `linearspan::core::AlignedVec<f64>`) + zero-copy `linearspan::{MatRef::from_row_major_slice, MatMut}` views, preserving `(dates × symbols)` row-major cross-sectional contiguity (byte-identical to `(N × T)` col-major) and keeping `ndarray` quarantined strictly at the L4 `alfars-py` / `pyo3-numpy` boundary — [`crates/alfars-expr/Cargo.toml:20`](../../../crates/alfars-expr/Cargo.toml#L20), [`crates/alfars-expr/src/kernels.rs:55`](../../../crates/alfars-expr/src/kernels.rs#L55).
- [ ] **Column-equilibrated full-rank Householder QR (`qr_solve_full_rank`, ~139 LOC)** → `linearspan::dense::SmallQr` (`SmallQr::DEFAULT_RANK_TOL = 1e-10`) — [`crates/alfars-expr/src/numerics/qr.rs:15-153`](../../../crates/alfars-expr/src/numerics/qr.rs#L15-L153).
- [ ] **Two-pass weighted & unweighted MGS orthogonalization / projection (~401 LOC)** → `linearspan::dense::{WeightedMgsBasis, weighted_mgs_project}` — [`crates/alfars-expr/src/kernels/cs/neutralize.rs:24-292`](../../../crates/alfars-expr/src/kernels/cs/neutralize.rs#L24-L292), [`crates/alfars-expr/src/kernels/cs/neutralize.rs:379-510`](../../../crates/alfars-expr/src/kernels/cs/neutralize.rs#L379-L510).
- [ ] **4-way unrolled `dot`, parallel blocked `syrk` / `syrk_plus_diag` (`B^T B + diag(d)`), thin Gram `B B^T` & `V^T B` (~218 LOC)** → `linearspan::blas::{dot, syrk_into, syrk_plus_diag_into, gemm_into}` — [`crates/alfars-risk/src/cov/dense.rs:23-166`](../../../crates/alfars-risk/src/cov/dense.rs#L23-L166), [`crates/alfars-risk/src/cov/dense.rs:217-230`](../../../crates/alfars-risk/src/cov/dense.rs#L217-L230), [`crates/alfars-risk/src/cov/dense.rs:1093-1163`](../../../crates/alfars-risk/src/cov/dense.rs#L1093-L1163).
- [ ] **Dense symmetric `symv` & quadratic form `w^T Σ w` (~96 LOC duplicated across 4 sites)** → `linearspan::blas::{symv_into, quad_form, axpy}` — [`crates/alfars-risk/src/attribution.rs:33-92`](../../../crates/alfars-risk/src/attribution.rs#L33-L92), [`crates/alfars-risk/src/cov.rs:221-254`](../../../crates/alfars-risk/src/cov.rs#L221-L254), [`crates/alfars-book/src/erc.rs:41-48`](../../../crates/alfars-book/src/erc.rs#L41-L48), [`crates/alfars-book/src/qp.rs:546-556`](../../../crates/alfars-book/src/qp.rs#L546-L556).
- [ ] **Equilibrated `SymEig`, `nearest_psd_in_place`, `effective_rank` / `participation_ratio`, `symmetrize_in_place` (~230 LOC)** → `linearspan::dense::SymEig` & `linearspan::core::norm::exact_pow2_scale` — [`crates/alfars-risk/src/spectral.rs:11-211`](../../../crates/alfars-risk/src/spectral.rs#L11-L211), [`crates/alfars-risk/src/spectral.rs:279-317`](../../../crates/alfars-risk/src/spectral.rs#L279-L317).
- [ ] **WLS-SVD pseudoinverse & `X^T W` verification GEMM (~57 LOC)** → `linearspan::dense::ThinSvd` + `linearspan::blas::gemm_into` — [`crates/alfars-risk/src/styles/pure_portfolios.rs:134-169`](../../../crates/alfars-risk/src/styles/pure_portfolios.rs#L134-L169), [`crates/alfars-risk/src/styles/pure_portfolios.rs:345-365`](../../../crates/alfars-risk/src/styles/pure_portfolios.rs#L345-L365).
- [ ] **CSC triplet builder & AMD fill-bound ordering** → `linearspan::sparse::{CscMat::from_triplets, amd_order_csc, strict_lnz_for_order}` (retires direct `amd` dependency) — [`crates/alfars-book/src/qp.rs:117-141`](../../../crates/alfars-book/src/qp.rs#L117-L141), [`crates/alfars-book/src/controls.rs:780-844`](../../../crates/alfars-book/src/controls.rs#L780-L844).
- [ ] **Complete-case correlation graph `U^T U` Gram product (~40 LOC)** → `linearspan::blas::syrk_into` — [`crates/alfars-expr/src/kernels/peer_graph.rs:208-295`](../../../crates/alfars-expr/src/kernels/peer_graph.rs#L208-L295).
- [ ] **35-limb exact summation & `two_sum`/`two_prod` EFT primitives** → migrate onto `linearspan::core::exact::{ExactAccumulator, two_sum, two_prod, dd_add_with_err}` — [`crates/alfars-expr/src/numerics/exact.rs:23-250`](../../../crates/alfars-expr/src/numerics/exact.rs#L23-L250).

### 2.2 Waiting on Upstream `LinearSpan` Issues

- [ ] **Symmetric spectral condition number, `LowRankPlusDiag` matvec/quad_form, and symmetric KKT CSC pattern helper** — tracked in [`EthanNOV56/LinearSpan#14`](https://github.com/EthanNOV56/LinearSpan/issues/14)
  - Targets: [`crates/alfars-risk/src/spectral.rs:217-246`](../../../crates/alfars-risk/src/spectral.rs#L217-L246), [`crates/alfars-risk/src/cov/compact.rs:133-153`](../../../crates/alfars-risk/src/cov/compact.rs#L133-L153), [`crates/alfars-book/src/qp.rs:569-580`](../../../crates/alfars-book/src/qp.rs#L569-L580), [`crates/alfars-book/src/controls.rs:780-844`](../../../crates/alfars-book/src/controls.rs#L780-L844).
- [ ] **106-bit Double-Double (`Dd`) arithmetic, rounding-enclosure certification, and exact ratio/sqrt rounding on `ExactAccumulator`** — tracked in [`EthanNOV56/LinearSpan#15`](https://github.com/EthanNOV56/LinearSpan/issues/15) (and [`LinearSpan#12`](https://github.com/EthanNOV56/LinearSpan/issues/12) for compensated dot)
  - Targets: [`crates/alfars-expr/src/numerics/dd.rs:21-226`](../../../crates/alfars-expr/src/numerics/dd.rs#L21-L226), [`crates/alfars-expr/src/numerics/exact.rs:290-571`](../../../crates/alfars-expr/src/numerics/exact.rs#L290-L571).
  - *Note*: Bareiss `BigInt` exact normal-equation solve in [`crates/alfars-expr/src/numerics/regression.rs:87-142`](../../../crates/alfars-expr/src/numerics/regression.rs#L87-L142) stays in `alfars-expr` unless an arbitrary-precision backend is adopted upstream, since `linearspan-core` is strictly zero-dependency.

### 2.3 Quant-Specialized Linear Algebra (Stays in `alfa.rs` Over Upstream Primitives)

- `alfars-expr`: Rolling/CS OLS & FWL neutralization wrappers ([`qr.rs:161-595`](../../../crates/alfars-expr/src/numerics/qr.rs#L161-L595), [`regression.rs:184-327`](../../../crates/alfars-expr/src/numerics/regression.rs#L184-L327), [`neutralize.rs`](../../../crates/alfars-expr/src/kernels/cs/neutralize.rs)).
- `alfars-book`: Spinu Newton / Roncalli CCD risk budgeting ([`erc.rs`](../../../crates/alfars-book/src/erc.rs)), Clarabel QP & projected long-only controls ([`qp.rs`](../../../crates/alfars-book/src/qp.rs), [`controls.rs`](../../../crates/alfars-book/src/controls.rs)).
- `alfars-risk`: Euler risk attribution ([`attribution.rs:98-166`](../../../crates/alfars-risk/src/attribution.rs#L98-L166)), `AsiaBarra7` pure-factor portfolio construction ([`pure_portfolios.rs:264-427`](../../../crates/alfars-risk/src/styles/pure_portfolios.rs#L264-L427)).
- `alfars-strat` / `alfars-diag` / `alfars-finmath` / `alfars-lab`: Prefix-Gram walk-forward scheduling ([`linear.rs:473-500`](../../../crates/alfars-strat/src/linear.rs#L473-L500)), `MissingReason`-preserving factor synthesis ([`synthesis.rs`](../../../crates/alfars-strat/src/synthesis.rs)), ex-post neutrality verification ([`verify.rs:51-146`](../../../crates/alfars-diag/src/verify.rs#L51-L146)), Merton 2×2 Jacobian ([`credit.rs:55-68`](../../../crates/alfars-finmath/src/credit.rs#L55-L68)), `CircMvNl` basis assembly ([`postprocess_kernel.rs:275-339`](../../../crates/alfars-lab/src/factors/postprocess_kernel.rs#L275-L339)).

---

## 3. Tree Models Checklist (`ArborSum`)

> **Status**: **0 hand-written ML tree models, GBDT trainers, histogram quantizers, or HRP trees** exist across all 21 crates. Core GBDT training, 2-pass streaming quantization, inference, LightGBM `.txt` interop, and gain importance are already 100% delegated to `arborsum-core` / `arborsum-gbdt` inside `alfars-strat::lgbm`.

### 3.1 Ready to Adopt Now (`ArborSum v0.1.3` Already Shipped)

- [ ] **Upgrade `arborsum-core` / `arborsum-gbdt` from `0.1.0` → `0.1.3`** and switch `FittedLgbmPredictor::predict` onto the allocation-free sequential predict API shipped in [`ArborSum#7`](https://github.com/EthanNOV56/ArborSum/issues/7) (removes per-call `ThreadPool::new(1)` at [`crates/alfars-strat/src/lgbm/booster.rs:118`](../../../crates/alfars-strat/src/lgbm/booster.rs#L118)).

### 3.2 Waiting on Upstream `ArborSum` Issues

- [ ] **Adopt `estimate_training_bytes` and `BoostingConfig::from_lightgbm_params`** — tracked in [`EthanNOV56/ArborSum#15`](https://github.com/EthanNOV56/ArborSum/issues/15)
  - Replaces hardcoded internal buffer sizing in [`crates/alfars-strat/src/lgbm/booster.rs:60-81`](../../../crates/alfars-strat/src/lgbm/booster.rs#L60-L81) and ~450 LOC of general-purpose LightGBM/sklearn parameter alias parsing in [`crates/alfars-strat/src/lgbm/params.rs:356-919`](../../../crates/alfars-strat/src/lgbm/params.rs#L356-L919).

### 3.3 Quant-Specialized & Non-ML Tree Structures (Stays in `alfa.rs`)

- `alfars-strat::lgbm` / `alfars-lab::modeling::lgbm`: Production safe-profile allowlist (`LgbmTrainingDecl`), banned ranking-mode policy, named-feature monotone resolution, `{-1, 0, +1}` ordinal alpha reduction, bit-exact restart replay audit, and PIT walk-forward thread-cap orchestration.
- **Non-ML trees (unrelated to `ArborSum`)**:
  - Tsiveriotis-Fernandes convertible-bond binomial lattice (~150 LOC) — [`crates/alfars-finmath/src/convertible.rs:26-175`](../../../crates/alfars-finmath/src/convertible.rs#L26-L175).
  - Genetic programming symbolic expression AST evolution (~700 LOC) — [`crates/alfars-mine/src/gp.rs:35-765`](../../../crates/alfars-mine/src/gp.rs#L35-L765).

---

## 4. Statistics & Optimization Checklist (`StatOxide`)

### 4.1 Ready to Adopt Now (`StatOxide v0.6.0` / `main` Already Shipped)

- [ ] **Delegate L1 `alfars-data` rollup & event aggregations (`mean`, `std`, `skew`, `kurt`, `quantile`, `median`, `cov`, `corr`)** to `so-stats` (~320 LOC) — [`crates/alfars-data/src/panel/align/common.rs:504-706`](../../../crates/alfars-data/src/panel/align/common.rs#L504-L706), [`crates/alfars-data/src/panel/align/joins_intraday.rs:532-558`](../../../crates/alfars-data/src/panel/align/joins_intraday.rs#L532-L558), [`crates/alfars-data/src/panel/align/joins_event.rs:820-1105`](../../../crates/alfars-data/src/panel/align/joins_event.rs#L820-L1105). *(Note: lock `skew`/`kurt` bias flag parity when migrating `common.rs`.)*
- [ ] **Adopt `so_multivar::ewma_cov` (complete-case dense)**, **`so_multivar::evt::hill_estimator`**, **`so_tsa::{is_ar_stationary, hannan_rissanen_arma}`**, and **`so_special::logsumexp`** — [`crates/alfars-risk/src/cov/dense.rs:1170-1185`](../../../crates/alfars-risk/src/cov/dense.rs#L1170-L1185), [`crates/alfars-expr/src/kernels/tail_econ.rs:19-379`](../../../crates/alfars-expr/src/kernels/tail_econ.rs#L19-L379), [`crates/alfars-expr/src/kernels/microstructure.rs:315-491`](../../../crates/alfars-expr/src/kernels/microstructure.rs#L315-L491).
- [ ] **Adopt `so_stats::{weighted_mean, weighted_variance, winsorize, mad, rank_data, quantile_sorted, skewness, kurtosis}`** across:
  - [`crates/alfars-lab/src/factors/postprocess_kernel.rs:322-339`](../../../crates/alfars-lab/src/factors/postprocess_kernel.rs#L322-L339) (weighted mean/variance/z-score)
  - [`crates/alfars-book/src/prep.rs:111-187`](../../../crates/alfars-book/src/prep.rs#L111-L187) (`transform_alpha`: z-score & average-tie rank)
  - [`crates/alfars-expr/src/kernels/cs/transform.rs:19-115`](../../../crates/alfars-expr/src/kernels/cs/transform.rs#L19-L115), [`crates/alfars-expr/src/kernels/ts/rank_decay.rs:1013-1040`](../../../crates/alfars-expr/src/kernels/ts/rank_decay.rs#L1013-L1040)
  - [`crates/alfars-risk/src/styles/preprocess.rs:24-97`](../../../crates/alfars-risk/src/styles/preprocess.rs#L24-L97)
- [ ] **Retire manual isotropic Ledoit-Wolf override** once aligned with [`StatOxide#12`](https://github.com/EthanNOV56/StatOxide/issues/12) canonical `shrinkage = 1.0` convention — [`crates/alfars-risk/src/cov.rs:341-397`](../../../crates/alfars-risk/src/cov.rs#L341-L397).

### 4.2 Waiting on Upstream `StatOxide` Issues

- [ ] **`so-optim` / `so-reg`: Owned `GramAccumulator`, `project_box_simplex`, `solve_l1_capped_simplex`, `solve_ridge_gram_path` + alpha grids + positive fallback, `softmax_in_place` + `FixedShare`/`DiscountedMwu`** — tracked in [`EthanNOV56/StatOxide#13`](https://github.com/EthanNOV56/StatOxide/issues/13)
  - Targets: [`crates/alfars-strat/src/linear.rs:264-469`](../../../crates/alfars-strat/src/linear.rs#L264-L469), [`crates/alfars-strat/src/linear.rs:537-736`](../../../crates/alfars-strat/src/linear.rs#L537-L736), [`crates/alfars-strat/src/online.rs:364-516`](../../../crates/alfars-strat/src/online.rs#L364-L516), [`crates/alfars-book/src/numerics.rs:47-178`](../../../crates/alfars-book/src/numerics.rs#L47-L178), [`crates/alfars-book/src/kkt.rs:67-272`](../../../crates/alfars-book/src/kkt.rs#L67-L272).
- [ ] **`so-multivar`: Configurable `ddof` for Ledoit-Wolf, `ewma_cov_pairwise_nan`, `ewma_cov_low_rank`, `sample_cov_low_rank`, and `EvtMethod::Mom` on `GpdFit`** — tracked in [`EthanNOV56/StatOxide#14`](https://github.com/EthanNOV56/StatOxide/issues/14)
  - Targets: [`crates/alfars-risk/src/cov/dense.rs:200-279`](../../../crates/alfars-risk/src/cov/dense.rs#L200-L279), [`crates/alfars-risk/src/cov/dense.rs:394-601`](../../../crates/alfars-risk/src/cov/dense.rs#L394-L601), [`crates/alfars-risk/src/cov/dense.rs:739-1239`](../../../crates/alfars-risk/src/cov/dense.rs#L739-L1239), [`crates/alfars-expr/src/kernels/tail_econ.rs:388-453`](../../../crates/alfars-expr/src/kernels/tail_econ.rs#L388-L453).
- [ ] **`so-stats` / `so-infer` / `so-special`: NaN-aware slice stats/corr/FDR, `ols_1d`/`wls_1d`, `qcut`/`rank_data_into`/winsorize/zscore, tail risk & 1D EWM, multivariate stationary bootstrap, `statistical_power`, scalar `norm_pdf`/`student_t_cdf`** — tracked in [`EthanNOV56/StatOxide#15`](https://github.com/EthanNOV56/StatOxide/issues/15)
  - Targets: [`crates/alfars-diag/src/stats.rs:56-285`](../../../crates/alfars-diag/src/stats.rs#L56-L285), [`crates/alfars-diag/src/multiple_testing.rs:60-107`](../../../crates/alfars-diag/src/multiple_testing.rs#L60-L107), [`crates/alfars-diag/src/multiple_testing.rs:319-413`](../../../crates/alfars-diag/src/multiple_testing.rs#L319-L413), [`crates/alfars-diag/src/multiple_testing.rs:601-617`](../../../crates/alfars-diag/src/multiple_testing.rs#L601-L617), [`crates/alfars-diag/src/quantile.rs:595-743`](../../../crates/alfars-diag/src/quantile.rs#L595-L743), [`crates/alfars-diag/src/tearsheet_metrics.rs:533-600`](../../../crates/alfars-diag/src/tearsheet_metrics.rs#L533-L600), [`crates/alfars-diag/src/tearsheet_metrics.rs:906-941`](../../../crates/alfars-diag/src/tearsheet_metrics.rs#L906-L941), [`crates/alfars-expr/src/kernels/cs/group_agg.rs:25-88`](../../../crates/alfars-expr/src/kernels/cs/group_agg.rs#L25-L88), [`crates/alfars-expr/src/kernels/ewm.rs`](../../../crates/alfars-expr/src/kernels/ewm.rs), [`crates/alfars-expr/src/kernels/ts/rolling.rs:51-167`](../../../crates/alfars-expr/src/kernels/ts/rolling.rs#L51-L167), [`crates/alfars-risk/src/styles/descriptors.rs:887-976`](../../../crates/alfars-risk/src/styles/descriptors.rs#L887-L976), [`crates/alfars-data/src/panel/align/joins_intraday.rs:487-531`](../../../crates/alfars-data/src/panel/align/joins_intraday.rs#L487-L531), [`crates/alfars-lab/src/factors/corr.rs:66-80`](../../../crates/alfars-lab/src/factors/corr.rs#L66-L80), [`crates/alfars-finmath/src/dist.rs:13-62`](../../../crates/alfars-finmath/src/dist.rs#L13-L62).

### 4.3 Quant-Specialized Statistics (Stays in `alfa.rs` Over Upstream Primitives)

- `alfars-expr`: Causal rolling/expanding/EWM/CS/grouped/calendar panel operators (SoA layout, causal NaN masking, `min_samples`, CR-202 rounding contracts) plus microstructure Volume-Clock VPIN & EKOP 3-state Poisson EM ([`microstructure.rs`](../../../crates/alfars-expr/src/kernels/microstructure.rs)).
- `alfars-data`: PIT event-window dedup, intraday slot grouping, option total-variance IV interpolation ([`joins_options.rs:64-99`](../../../crates/alfars-data/src/panel/align/joins_options.rs#L64-L99)).
- `alfars-risk`: `AsiaBarra7` descriptors ([`descriptors.rs`](../../../crates/alfars-risk/src/styles/descriptors.rs)) & masked trailing-window dispatch ([`masked.rs`](../../../crates/alfars-risk/src/cov/masked.rs)).
- `alfars-book`: KKT turnover glidepaths, min-lot dust swaps ([`kkt.rs:279-1325`](../../../crates/alfars-book/src/kkt.rs#L279-L1325)), and dollar-neutral rank heuristic ([`heuristic.rs:265-325`](../../../crates/alfars-book/src/heuristic.rs#L265-L325)).
- `alfars-diag`: Backtest KPI contracts, underwater episodes, Ulcer Index, Bailey-Lopez de Prado DSR, CSCV-PBO, Patton-Timmermann MR monotonicity test, streaming RankIC/autocorr.
- `alfars-lab`: PIT multi-date masked factor correlation orchestration ([`corr.rs:297-459`](../../../crates/alfars-lab/src/factors/corr.rs#L297-L459)), warehouse window hygiene ([`warehouse_eval.rs:241-297`](../../../crates/alfars-lab/src/governance/warehouse_eval.rs#L241-L297)).
