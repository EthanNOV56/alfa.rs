# ADR-016: First-Principles L2 Pure-Compute Ex-Post Diagnostics Plane (`alfars-diag`) Decomposition, 6-of-8 Legacy Domino Exit, `statrs` Elimination & Cross-Workspace Absorption

Status: Accepted (Phase 0A Architecture — Implementation Pending; amends [ADR-001](ADR-001-layered-rust-workspace.md), [ADR-006](ADR-006-orthogonal-primitives-and-vertical-workflows.md), [ADR-007](ADR-007-l0-core-contracts-decomposition.md), and [ADR-012](ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md); coordinates with [ADR-008](ADR-008-l1-data-plane-decomposition.md) through [ADR-015](ADR-015-l2-pure-compute-execution-simulation-plane-decomposition.md))

## Problem

With L0 decomposed into three strict crates ([ADR-007](ADR-007-l0-core-contracts-decomposition.md)), L1 split into two bidirectionally independent planes (`alfars-data` under [ADR-008](ADR-008-l1-data-plane-decomposition.md) and `alfars-persistence` under [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md)), and the first six L2 crates decomposed (`alfars-expr` under [ADR-010](ADR-010-l2-pure-compute-expression-plane-decomposition.md), `alfars-strat` under [ADR-011](ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md), Depth-0 `alfars-risk` under [ADR-012](ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md), Depth-1 `alfars-book` under [ADR-013](ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md), Depth-2 `alfars-portfolio` under [ADR-014](ADR-014-l2-pure-compute-portfolio-construction-plane-decomposition.md), and Depth-3 `alfars-executor` under [ADR-015](ADR-015-l2-pure-compute-execution-simulation-plane-decomposition.md)), Route B refactoring (`alfars-expr → alfars-strat → alfars-risk → alfars-book → alfars-portfolio → alfars-executor → alfars-diag`) reaches its final L2 crate: Depth-4 **`crates/alfars-diag`** — the workspace's read-only, pure-compute ex-post analytics sink.

A first-principles baseline audit of `crates/alfars-diag` at commit `b530f89` (**`5` `src/` files / `8,331` Rust LOC** comprising `6,339` production + `1,992` unit-test LOC, plus **`1` `tests/multiple_testing_and_tearsheet.rs` / `527` LOC** = **`8,858` total Rust LOC**; `0` `mod.rs`, `0` `#[path]`, **`2` `pub use *` globs** at `src/lib.rs:12–13`) exposes six structural defects:

1. **Monolithic `src/lib.rs`, split `DiagEngine` impls, upward `super::` back-edges & `~700+` LOC of 0-caller dead surface**:
   - `src/lib.rs` is a **`3,607`-LOC monolith** (`2,442` production + `1,165` unit-test LOC) that splits inherent `impl DiagEngine` blocks across `lib.rs` and `strat.rs` while `factor_evidence.rs` and `strat.rs` reach upward through `super::` back-edges into the crate root.
   - Roughly **`~700+` LOC** inside `src/lib.rs` is dead zero-caller surface:
     - **11 of 14 `DiagEngine` methods** have zero external callers (including `portfolio_cmp`, which contains a production `todo!("DEBT-046")`);
     - **7 of 9 `MeasurementInput` variants** have zero callers anywhere in the workspace — crucially including `MeasurementInput::Risk(alfars_risk::legacy::book_compat::RiskAssessment)`, which is the **sole remaining workspace anchor** keeping `crates/alfars-risk/src/legacy.rs` and `crates/alfars-risk/src/legacy/book_compat.rs` alive after ADR-013 retired `DEBT-081`;
     - `HypothesisLedger` plus **39** dead DTOs, **4** dead root contract re-exports, and **11** dead free functions (`bh_fdr`, `bonferroni`, `two_sample_ks`, etc.).
2. **Completely broken `--lib` unit tests, private disk/fixture coupling & external `Rscript` dependency**:
   - `cargo test -p alfars-diag --lib` **fails to compile with `7` `E0433` errors**, referencing an undeclared `parquet::` crate at `src/lib.rs:3297–3370`.
   - `src/lib.rs:3357` reads a private local tick file (`.data/tick/20251231/600731.SH/trades.parquet`), `src/lib.rs:3489` reads a nonexistent `tests/golden/math_dossier/fdr_golden.json`, and `src/factor_evidence.rs:1778` spawns `Command::new("Rscript")` asserting pinned CRAN package versions (`sandwich == 3.1.3` and `lmtest == 0.9.40`).
   - As a result, all **50** `--lib` unit tests are completely omitted from `Makefile` and CI (only the `8` integration tests in `tests/multiple_testing_and_tearsheet.rs` execute).
3. **Heaviest L2 dependency footprint (`14 prod / 4 dev`), `8` consumed legacy allowlists & workspace-wide `statrs` bloat**:
   - `crates/alfars-diag/Cargo.toml` carries **`14` production dependencies** (`alfars-book`, `alfars-contracts`, `alfars-core`, `alfars-data`, `alfars-executor`, `alfars-expr`, `alfars-finmath`, `alfars-risk`, `alfars-strat`, `chrono`, `serde`, `serde_json`, `sha2`, `statrs`) — the heaviest dependency graph in L2, dragging transitive `clarabel`, `amd`, `nalgebra`, and `lightgbm3`/`lightgbm3-sys` C++ builds into diagnostics.
   - All **`4` dev dependencies** (`alfars-data[test-support]`, `approx`, `proptest`, `tempfile`) are completely unused or referenced only by the broken `parquet`/disk unit test.
   - `alfars-diag` consumes **`8` separate `tools/policy.toml` legacy quarantine allowlists**: `alfars_risk::legacy::book_compat` (sole workspace consumer), `alfars_executor::legacy::matching`, `alfars_book::legacy::neutral_qp`, `alfars_strat::legacy::factor_warehouse`, `alfars_expr::legacy::qcut`, `alfars_executor::legacy::research`, `alfars_data::legacy::research`, and `alfars_executor::legacy::serial_matrix`.
   - `statrs = "0.17"` has **only `2` production lines across the entire 21-crate workspace**: `crates/alfars-diag/src/factor_evidence.rs:1236` (`Normal::new(0.0, 1.0).expect(...).cdf(...)`, duplicating L0 `alfars_finmath::norm_cdf`) and `crates/alfars-warehouse/src/diag.rs:7129` (`inverse_cdf`, duplicating L0 `alfars_finmath::norm_inv_scalar`), plus an unused declaration in `crates/alfars-lab/Cargo.toml:44`. Direct `sha2` similarly duplicates L0a `alfars_core::codec::canonical_json::Sha256Sink`.
4. **Safety/lint debt & intra-crate algorithm duplication**:
   - Although `#![forbid(unsafe_code)]` is already active, `alfars-diag` is the sole remaining L2 crate not locked into `tools/policy.toml [strict_lint_ratchet]`. It carries **`6` production `.expect()` calls**, **`1` production `todo!()`** (`portfolio_cmp`), **`17` bare `#[allow(...)]` attributes** (`0` with `reason = "..."`), and **`2` `pub use *` globs** (`src/lib.rs:12–13`).
   - Core mathematical routines are duplicated inside the crate with subtle divergence: `average_ranks` (including a `-0.0` handling bug in `src/strat.rs`), **`3`** separate Pearson correlation routines, **`2`** BH-FDR routines, **`2`** normal p-value helpers, **`2`** return-moment loops, and a **`79`-LOC** hand-rolled `inv_norm_cdf` duplicating L0 `alfars_finmath::norm_inv_scalar`.
5. **Cross-workspace ex-post analytics fragmentation (`~2,000` prod LOC across `alfars-lab`, `alfars-py`, `alfars-warehouse`, `alfars-mine`, and `alfars-executor::legacy`)**:
   - Because `alfars-diag` remained a monolithic L1/L2-coupled harness rather than a lean slice-based analytics library, seven clusters of pure ex-post mathematics accumulated across upper and sibling crates:
     1. **Backtest KPI summarizers & drawdown (`~385` prod LOC)**: `3` copy-pasted KPI loops in `alfars-lab/src/t2_weights.rs`, `alfars-lab/src/reports.rs::compute_drawdown`, and `alfars-executor::legacy::research::compute_report`;
     2. **Quantile bucket assignment (`~305` prod LOC, reserved in ADR-013)** with deterministic tie-breaking;
     3. **Decile geometry, Patton-Timmermann MR stationary bootstrap, role classification & active excess (`~470` prod LOC)** in `alfars-lab/src/t2_weights.rs` — currently leaking an L2→L3 dependency on `alfars_mine::gp::xorshift64` for a 6-line PRNG;
     4. **Streaming Rank IC, multi-horizon HAC t-stat & rank autocorrelation (`~410` prod LOC)** in `alfars-lab/src/t2_weights.rs`;
     5. **Multiple-testing consolidation (`~175` prod LOC across `4` files)**: `4` duplicate BH/BY-FDR implementations, directional `normal_p_value`, `2` duplicate Deflated Sharpe Ratios (DSR), and `statistical_power`;
     6. **Return moments & distribution/correlation helpers (`~260` prod LOC across `6` files)**: `pipeline_runner.rs`, `alfars-py/src/lab_backtest.rs`, `factor_corr.rs`, `trial_ledger.rs`, `declarative_warehouse_diag.rs`, `strat_factor_benchmarks.rs`, and `alfars-mine/src/panel.rs`;
     7. **Duplicate `acklam_norm_inv` (`~120` prod LOC)** in `alfars-lab/src/ml_bundle.rs` and `alfars-diag/src/multiple_testing.rs`, both duplicating L0 `alfars_finmath::norm_inv_scalar`.
6. **Python surface bugs, zero standalone diagnostic functions, missing independent oracle & documentation gaps**:
   - The Python `alfars` surface exposes **zero** standalone pure-compute diagnostic entrypoints.
   - Audited Python/stub defects include: `BacktestResult.periodic_table` `.pyi` advertises `"Q"` whereas Rust rejects `"Q"` and accepts `"W"`; an `rf` `Mapping` key-iteration bug; missing validation on `periods_per_year`, `rolling_window`, `pbo`, and `DiagConfig.inference_lag`; misplaced `FactorTestReport` `.pyi` docstrings; missing `__repr__` across `DiagConfig`, `FactorTestReport`, `StratBenchmarkComparison`, `QuantileReport`, `QuantileReportCollection`, `BacktestComparison`, and diagnostic views; and bare `#[allow]` attributes in `reports.rs` / `trial_ledger.rs`.
   - There is **zero independent pure-NumPy diagnostics oracle** (`py-alfars/tests/oracles/diag_stats_oracle.py`), **zero dedicated user guide** (`docs/user-guide/diagnostics-and-tearsheet.md`), and stale architectural documentation in [`overview.md`](../architecture/overview.md) (false `statrs` heavy-dep claim and missing `alfars-diag` row in the Single Authoritative Capability Ownership table).

## Decision

Decompose L2 Depth-4 `alfars-diag` — completing **100% of Route B L2 decomposition** — into a strictly clean two-tier boundary: an **acyclic 8-module, zero-L1, zero-sibling-L2, zero-`statrs`, `#![forbid(unsafe_code)]` Rust 2024 pure-compute ex-post analytics core** (`error`, `stats`, `multiple_testing`, `performance`, `tearsheet_metrics`, `ic`, `quantile`, `verify`) paired with **two one-way policy-quarantined `legacy/*` submodules** (`legacy::factor_evidence` and `legacy::screen`) that confine all remaining `alfars-data` and `alfars-executor::legacy::serial_matrix` callers until L3 refactors retire them. Direct-delete `~700+` LOC of dead surface, trigger a **6-of-8 legacy domino exit** that **100% deletes `crates/alfars-risk/src/legacy*`** (making `alfars-risk` the workspace's first 100% legacy-free L2 crate), eliminate **`statrs` workspace-wide** in favor of L0 `alfars-finmath`, shrink `Cargo.toml` from `14 prod / 4 dev` to **`8 prod / 0 dev` deps** (dropping `alfars-risk`, `alfars-book`, `alfars-strat`, `alfars-expr`, `statrs`, `sha2`, and all `4` dev deps), vertically absorb **`~2,000` prod LOC** across seven fragmented ex-post clusters (`Replace-Don't-Append`), lock `alfars-diag` as the **11th** 7/7 `[strict_lint_ratchet]` crate (**100% of L0 + L1 + L2 locked**), revive offline `--lib` CI tests, repair and expand the 3-place Python surface (`alfars.evaluate_rank_ic`, `alfars.evaluate_multiple_testing`), deliver an independent pure-NumPy/stdlib reference oracle (`diag_stats_oracle.py`), and publish `docs/user-guide/diagnostics-and-tearsheet.md`.

### 1. 6-of-8 Legacy Domino Exit, Historic `alfars-risk::legacy` 100% Retirement & Workspace-Wide `statrs` Elimination (D1)

- **Historic `alfars-risk::legacy` 100% deletion (First 100% Legacy-Free L2 Crate)**:
  - Deleting dead `MeasurementInput::Risk(alfars_risk::legacy::book_compat::RiskAssessment)` removes the final workspace reference to `alfars_risk::legacy::book_compat`.
  - Delete `crates/alfars-risk/src/legacy.rs` and `crates/alfars-risk/src/legacy/book_compat.rs` (`37` LOC) outright, remove `"alfars_risk::legacy::book_compat"` from `tools/policy.toml [architecture.legacy_quarantine]`, and remove `"crates/alfars-risk/src/legacy"` from `[architecture.legacy_forbid_inherent_impls]`. **`alfars-risk` becomes the workspace's first 100% legacy-free L2 crate** (amending [ADR-012](ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md)'s temporary quarantine).
- **6-of-8 legacy quarantine exits from `alfars-diag`**:
  1. `alfars_risk::legacy::book_compat` → **deleted workspace-wide** (`1 → 0` crates);
  2. `alfars_executor::legacy::matching` → **exited** (dead `MeasurementInput` variants deleted);
  3. `alfars_book::legacy::neutral_qp` → **exited** (`verify::verify_opt_neutrality` accepts pure slice `OptNeutralityInput`, zero `alfars-book` dep);
  4. `alfars_strat::legacy::factor_warehouse` → **exited** (`verify::compare_strat_benchmarks` accepts pure slice `StratBenchmarkInput`, zero `alfars-strat` dep);
  5. `alfars_expr::legacy::qcut` → **exited** (`3 → 2` crates: `alfars-lab`, `alfars-py`; `legacy::factor_evidence` accepts borrowed `QcutLabelsView<'_>`, zero `alfars-expr` dep);
  6. `alfars_executor::legacy::research` → **exited** (`legacy::screen` owns CR-068 screen contracts without importing `alfars_executor::legacy::research`).
  - Only **`2` legacy allowlists** remain consumed by `alfars-diag` (`alfars_data::legacy::research` and `alfars_executor::legacy::serial_matrix`), both strictly confined inside `alfars-diag::legacy/*` with **zero legacy allowlist usage in core**.
- **Workspace-wide `statrs` elimination & `14 prod / 4 dev` → `8 prod / 0 dev` Cargo diet**:
  - Replace the workspace's only two production `statrs` lines — `crates/alfars-diag/src/factor_evidence.rs:1236` (`Normal::cdf`) and `crates/alfars-warehouse/src/diag.rs:7129` (`Normal::inverse_cdf`) — with L0 `alfars_finmath::norm_cdf` and `alfars_finmath::norm_inv_scalar`.
  - Remove `statrs` from `crates/alfars-diag/Cargo.toml`, `crates/alfars-lab/Cargo.toml`, `crates/alfars-warehouse/Cargo.toml`, and the root workspace `Cargo.toml` (amending [ADR-001](ADR-001-layered-rust-workspace.md) / [`overview.md`](../architecture/overview.md)'s `statrs` isolation claim).
  - Drop **4 sibling L2 crates** (`alfars-risk`, `alfars-book`, `alfars-strat`, `alfars-expr` — cutting transitive `clarabel`, `amd`, `nalgebra`, and `lightgbm3-sys` C++ builds), replace `sha2` with L0a `alfars_core::codec::canonical_json::Sha256Sink`, and drop all **`4` dev dependencies** (`alfars-data[test-support]`, `approx`, `proptest`, `tempfile`).
  - Target `crates/alfars-diag/Cargo.toml`: strictly **`8` production dependencies** (`alfars-core`, `alfars-contracts`, `alfars-finmath`, `chrono`, `serde`, `serde_json`, plus `alfars-data` and `alfars-executor` strictly confined to `legacy/`) and **`0` dev dependencies**.

### 2. Break Monolith → Strictly Acyclic 8-Module Zero-L1/Zero-L2 Core DAG + 2 Quarantined `legacy/*` Submodules (D2)

- **Clean quantitative pipeline separation**:
  - `alfars-expr` (label-free factors) → `alfars-strat` (supervised alpha models) → `alfars-risk` (ex-ante risk & style models) → `alfars-book` (single-book weight construction) → `alfars-portfolio` (multi-book blending, MTM valuation, deadzone, lot rounding & rebalance planning) → `alfars-executor` (execution simulation, settlement & intraday LOB matching) → **`alfars-diag` (read-only ex-post statistical inference, IC/HAC, multiple testing, backtest performance & tearsheet metrics, quantile/decile/MR diagnostics, and pure neutrality/benchmark verification)**.
- **Direct-delete `~700+` LOC of zero-caller dead surface**:
  - Delete all `11` dead `DiagEngine` methods (including `todo!("DEBT-046")` `portfolio_cmp`), all `7` dead `MeasurementInput` variants (including `MeasurementInput::Risk`), `HypothesisLedger`, all `39` dead DTOs, `4` dead root contract re-exports, and all `11` dead free functions (`bh_fdr`, `bonferroni`, `two_sample_ks`, etc.). Dissolve the split `DiagEngine` monolith across `lib.rs` and `strat.rs` into focused domain functions and eliminate both `pub use *` globs (`lib.rs:12–13`) and all `super::` back-edges.
- **Strictly acyclic 8-module Rust 2024 core DAG (`0` cycles, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, ZERO `alfars-data`, ZERO `alfars-executor`, ZERO sibling L2 deps, ZERO `statrs`, ZERO `std::fs`)**:
  - **`error`** (pure leaf, `0` internal deps): native `DiagError`.
  - **`stats`** (pure leaf, `0` internal deps): `average_ranks` (fixing the `-0.0` tie/ordering bug from `strat.rs`), `pearson_corr`, `rank_ic`, `ols_slope`, `return_moments`, and `linear_quantile_sorted` — consolidating all intra-crate and cross-workspace duplicate stat kernels.
  - **`multiple_testing`** (`→ stats`, `alfars-finmath`): `two_sided_normal_p`, `one_sided_normal_p`, `normal_p_value`, `inv_norm_cdf` (delegating directly to L0 `alfars_finmath::norm_inv_scalar`, retiring the `79`-LOC duplicate), `bh_fdr_nan_safe`, `by_fdr_nan_safe`, `deflated_sharpe_from_moments`, `deflated_sharpe_ratio`, `probability_of_backtest_overfitting`, and `statistical_power`.
  - **`performance`** (`→ {error, stats}`): `BacktestSummary`, `summarize_backtest_series`, `compute_drawdown`, `compute_backtest_report`, and `excess_return_metrics`.
  - **`tearsheet_metrics`** (`→ stats`, `chrono`): `BacktestSeriesInput`, `PeriodicFreq`, `compute_periodic_table`, `compute_monthly_matrix`, `compute_rolling_metrics`, and `compute_pm_tearsheet` (zero `.expect()`).
  - **`ic`** (`→ {error, stats, multiple_testing}`): `hac_inference`, `YearlyRankIc`, `RankIcSummary`, `RankAutocorrSummary`, `compute_t_stats`, `summarize_ic_slice`, `summarize_rank_ic_streaming`, and `summarize_rank_autocorr`.
  - **`quantile`** (`→ {error, stats}`): `QuantileAssignment`, `QuantileCoverage`, `QuantileMinObsPolicy`, `build_quantile_assignment` (using a self-contained 11-line FNV-1a/SplitMix64 `tie_break_hash`, zero `alfars-book` dep), `RoleThresholds`, `DecileRole`, `DecileGeometrySummary`, `DecileGeometryBlock`, `LongOnlyExcessSummary`, `MrBootstrapInput`, `compute_mr_stationary_bootstrap` (using a self-contained 6-line `xorshift64*`, eliminating L2→L3 `alfars_mine::gp::xorshift64` leakage), `compute_decile_geometry`, `classify_decile_role`, `summarize_active_excess`, and `build_long_only_excess`.
  - **`verify`** (`→ {error, stats}`): pure-slice `OptNeutralityInput` / `verify_opt_neutrality` (zero `alfars-book` dep) and pure-slice `StratBenchmarkInput` / `StratBenchmarkScore` / `StratBenchmarkComparison` / `compare_strat_benchmarks` (zero `alfars-strat` dep).
- **Policy-quarantined `alfars-diag::legacy/*` (`tools/policy.toml [architecture.legacy_quarantine]`)**:
  - Organize legacy harnesses under Rust 2024 layout (`src/legacy.rs` + `src/legacy/{factor_evidence, screen}.rs`, `0` root re-exports, `0` `core → legacy` back-edges, `legacy_forbid_inherent_impls` locking every core nominal type):
    1. **`alfars_diag::legacy::factor_evidence`** (`allowlist = ["alfars-lab", "alfars-mine", "alfars-py", "alfars-warehouse"]`): confines `alfars-data` and `alfars_executor::legacy::serial_matrix`, uses a borrowed `QcutLabelsView<'_>` (eliminating `alfars-expr` completely), and delegates all statistical math one-way to core `stats`, `ic`, and `multiple_testing`.
    2. **`alfars_diag::legacy::screen`** (`allowlist = ["alfars-lab", "alfars-py"]`): confines CR-068 `factor_test` and `ScreenSection` / `ScreenFreezeEvent` (eliminating `alfars_executor::legacy::research` completely), delegating all math one-way to core `stats` and `performance`.

#### Target Core Topology (ADR-016 — Phase 0A Architecture, Implementation Pending)

```mermaid
flowchart TB
    subgraph CORE["L2 Core · alfars-diag (Acyclic 8-Module Rust 2024 DAG · Zero L1 / Zero Sibling L2 / Zero statrs / Zero Disk IO · #![forbid(unsafe_code)])"]
        err["error (Native DiagError · Pure Leaf)"]
        st["stats (average_ranks [-0.0 safe] · pearson_corr · rank_ic · ols_slope · return_moments · linear_quantile_sorted · Pure Leaf)"]
        mt["multiple_testing (two_sided/one_sided/normal_p_value · inv_norm_cdf→finmath · bh/by_fdr_nan_safe · DSR · PBO · power)"]
        perf["performance (BacktestSummary · summarize_backtest_series · compute_drawdown · compute_backtest_report · excess_return_metrics)"]
        ts["tearsheet_metrics (BacktestSeriesInput · PeriodicFreq · periodic_table · monthly_matrix · rolling_metrics · pm_tearsheet)"]
        ic["ic (hac_inference · YearlyRankIc · RankIcSummary · RankAutocorrSummary · compute_t_stats · streaming IC & autocorr)"]
        qtl["quantile (build_quantile_assignment [FNV-1a/SplitMix64] · decile_geometry · MR bootstrap [xorshift64*] · role & active_excess)"]
        ver["verify (OptNeutralityInput · verify_opt_neutrality · StratBenchmarkInput/Score/Comparison · compare_strat_benchmarks)"]

        mt --> st
        perf --> err
        perf --> st
        ts --> st
        ic --> err
        ic --> st
        ic --> mt
        qtl --> err
        qtl --> st
        ver --> err
        ver --> st
    end

    subgraph LEGACY["alfars-diag::legacy (Policy-Quarantined · Zero Core Back-Edges · Zero Root Re-Exports · 0 mod.rs · 0 pub use *)"]
        leg_fe["legacy::factor_evidence (Allowlist: lab/mine/py/warehouse · QcutLabelsView · Zero alfars-expr)"]
        leg_sc["legacy::screen (Allowlist: lab/py · CR-068 factor_test · ScreenSection/ScreenFreezeEvent · Zero legacy::research)"]
    end

    subgraph UP_CORE["Core Upstream Deps (Zero L1 · Zero Sibling L2 · Zero statrs)"]
        l0_fin["L0 alfars-finmath (norm_cdf · norm_inv_scalar · Exclusive libm)"]
        l0b["L0b alfars-contracts (NetPositionView · BacktestReport · Fill · DecisionFacts)"]
        l0a["L0a alfars-core (TradingDate · Timestamp · Sha256Sink · Provenance)"]
    end

    subgraph UP_LEG["Legacy-Only Upstream Deps (Strictly Forbidden in Core)"]
        l1_data["L1 alfars-data (legacy::research Panel Views)"]
        l2_exec["L2 alfars-executor::legacy::serial_matrix (Date-Serial Factor Matrix Harness)"]
    end

    leg_fe --> st
    leg_fe --> ic
    leg_fe --> mt
    leg_sc --> st
    leg_sc --> perf

    CORE --> l0_fin
    CORE --> l0b
    CORE --> l0a
    leg_fe --> l1_data
    leg_fe --> l2_exec
    leg_sc --> l1_data
    LEGACY --> l0b
    LEGACY --> l0a
```

### 3. Vertical Cross-Workspace Absorption (`~2,000` Prod LOC, Replace-Don't-Append) & Scope Boundaries (D3)

Absorb seven fragmented pure ex-post analytics clusters vertically across `alfars-lab`, `alfars-py`, `alfars-warehouse`, `alfars-mine`, and `alfars-executor::legacy` (**`~2,000` prod LOC**), deleting every original duplicate in place in Stage 2 (plus converging duplicate `acklam_norm_inv` and `statrs` normal CDF/ICDF call sites onto L0 `alfars-finmath`):

| # | Source Ex-Post Capability Replaced | Scattered Sites Replaced | Target Module | Convergence Outcome |
|---|---|---|---|---|
| **1** | **Backtest KPI summarizers & drawdown** (`~385` prod LOC) | `alfars-lab/src/t2_weights.rs` (`3` copy-pasted KPI loops), `alfars-lab/src/reports.rs::compute_drawdown`, `alfars-executor::legacy::research::compute_report` | `alfars-diag::performance` | Single canonical backtest KPI, drawdown, and excess-return summary engine across T1/T2/NAV/report paths |
| **2** | **Quantile bucket assignment** (`~305` prod LOC, reserved in ADR-013) | `alfars-lab/src/t2_weights.rs` & quantile allocation helpers | `alfars-diag::quantile` | Pure slice `build_quantile_assignment` with local 11-line FNV-1a/SplitMix64 `tie_break_hash`, `QuantileCoverage`, `QuantileMinObsPolicy` (zero `alfars-book` dep) |
| **3** | **Decile geometry, Patton-Timmermann MR stationary bootstrap, role classification & active excess** (`~470` prod LOC) | `alfars-lab/src/t2_weights.rs` (eliminating L2→L3 `alfars_mine::gp::xorshift64` leakage) | `alfars-diag::quantile` | Unified decile geometry, MR stationary bootstrap with local 6-line `xorshift64*`, `classify_decile_role`, `summarize_active_excess`, and `build_long_only_excess` |
| **4** | **Streaming Rank IC, multi-horizon HAC t-stat & rank autocorrelation** (`~410` prod LOC) | `alfars-lab/src/t2_weights.rs` | `alfars-diag::ic` | Single streaming Rank IC, yearly breakdown, multi-horizon Newey-West HAC, and rank autocorrelation engine |
| **5** | **Multiple-testing consolidation** (`~175` prod LOC across `4` files) | `4` duplicate BH/BY-FDR implementations, directional `normal_p_value`, `2` duplicate DSRs, and `statistical_power` across `alfars-lab` / `alfars-warehouse` / `alfars-diag` | `alfars-diag::multiple_testing` | One NaN-safe BH/BY-FDR, directional normal p-value, DSR, PBO, and statistical-power authority |
| **6** | **Return moments & distribution/correlation helpers** (`~260` prod LOC across `6` files) | `pipeline_runner.rs`, `alfars-py/src/lab_backtest.rs`, `factor_corr.rs`, `trial_ledger.rs`, `declarative_warehouse_diag.rs`, `strat_factor_benchmarks.rs`, `alfars-mine/src/panel.rs` | `alfars-diag::stats` | Unified `average_ranks` (`-0.0` normalized), `pearson_corr`, `rank_ic`, `ols_slope`, `return_moments`, and `linear_quantile_sorted` |
| **7** | **Duplicate `acklam_norm_inv` & `statrs` normal CDF/ICDF** (`~120` prod LOC + `2` `statrs` sites) | `alfars-lab/src/ml_bundle.rs`, `alfars-diag/src/multiple_testing.rs` (`79` LOC), `alfars-diag/src/factor_evidence.rs:1236`, `alfars-warehouse/src/diag.rs:7129` | L0 `alfars-finmath` (`multiple_testing::inv_norm_cdf` delegates) | Eliminates `statrs` workspace-wide and converges all normal CDF/ICDF math onto L0 `alfars-finmath::{norm_cdf, norm_inv_scalar}` |

- **Explicitly Reserved in L3 / L4 (Must NOT Enter `alfars-diag`)**:
  - L3 `alfars-lab/src/factor_board.rs`, SVG/HTML rendering in `tearsheet.rs`, text/table formatting in `reports.rs`, persistence in `trial_ledger.rs`, lifecycle orchestration in `declarative_warehouse.rs`, named research economics in `local_mine_named_economics.rs`, optimization summary orchestration in `research_opt::build_opt_summary`, and multi-factor I/O coordination in `factor_corr.rs`.
- **Explicitly Rejected from `alfars-diag` (Wrong Layer / Domain)**:
  - `alfars-mine` GPU similarity and genetic-programming search kernels → L3 `alfars-mine`;
  - `t2_weights` execution simulation & weight-trading loops → Depth-3 `alfars-executor` ([ADR-015](ADR-015-l2-pure-compute-execution-simulation-plane-decomposition.md));
  - `ml_bundle::transform_cs_slice` ex-ante cross-sectional feature transforms → Depth-0 `alfars-expr` / Depth-1 `alfars-strat`;
  - `alfars-warehouse` artifact promotion and registry state machines → L3 `alfars-warehouse`.

### 4. 11th 7/7 `[strict_lint_ratchet]` Crate (100% of L0 + L1 + L2 Locked!) & Revived Offline `--lib` CI Tests (D4)

- **Zero-debt panic safety & 11th `[strict_lint_ratchet]` lockdown**:
  - Retain `#![forbid(unsafe_code)]`; eliminate all **`6` production `.expect()`**, **`1` production `todo!()`** (`portfolio_cmp` `DEBT-046`), **`17` bare `#[allow(...)]`**, and **`2` `pub use *` globs** (`lib.rs:12–13`).
  - Lock `"crates/alfars-diag/src/lib.rs"` into `tools/policy.toml [strict_lint_ratchet]` (**7/7 required lints**), making `alfars-diag` the **`11th / 21`** locked workspace crate — completing **7/7 L2 crates** and **100% of L0 + L1 + L2**!
- **Revived offline `--lib` unit tests & external contract suite in CI**:
  - Eliminate all **`7` `--lib` `E0433` compiler errors** (`parquet::` references at `lib.rs:3297–3370`), delete the private local-disk test (`lib.rs:3357`) and missing golden-JSON test (`lib.rs:3489`), and replace the external `Command::new("Rscript")` test (`factor_evidence.rs:1778`) with deterministic offline synthetic Rust tests plus the pure-NumPy reference oracle.
  - Author `crates/alfars-diag/tests/public_api_contract.rs` and wire `cargo test -p alfars-diag --lib` alongside `--test public_api_contract` and `--test multiple_testing_and_tearsheet` into `Makefile` and `.github/workflows/ci.yml`.

### 5. Python Surface Expansion & Bug Fixes, Pure-NumPy `diag_stats_oracle.py` & User Guide (D5)

- **Synchronized 3-place Python diagnostics surface (`crates/alfars-py/src/lib.rs`, `py-alfars/alfars/__init__.py`, `py-alfars/alfars/__init__.pyi`)**:
  - Expose standalone pure-compute entrypoints **`alfars.evaluate_rank_ic`** and **`alfars.evaluate_multiple_testing`** synchronized across all three files.
  - Fix every audited Python surface & validation defect:
    - Fix `BacktestResult.periodic_table` `.pyi` frequency union (`"Q"` → `"W"` to match Rust acceptance);
    - Fix the `rf` `Mapping` key-iteration bug;
    - Add input validation for `periods_per_year`, `rolling_window`, `pbo`, and `DiagConfig.inference_lag`;
    - Relocate misplaced `FactorTestReport` `.pyi` docstrings;
    - Add `__repr__` implementations across `DiagConfig`, `FactorTestReport`, `StratBenchmarkComparison`, `QuantileReport`, `QuantileReportCollection`, `BacktestComparison`, and diagnostic views;
    - Resolve bare `#[allow]` attributes in `reports.rs` and `trial_ledger.rs`.
- **Independent pure-NumPy/stdlib reference oracle (`diag_stats_oracle.py`) & offline CI coverage**:
  - Author offline **`py-alfars/tests/oracles/diag_stats_oracle.py`** using pure NumPy and Python stdlib only (zero `scipy`, zero `statsmodels`, zero `pandas`, zero `alfars` runtime imports) cross-checking **six statistical families**: (1) tie-normalized ranks, Pearson correlation & Rank IC; (2) Newey-West HAC variance & multi-horizon t-statistics; (3) BH/BY-FDR, directional normal p-values, DSR, PBO & statistical power; (4) return moments, drawdown, backtest KPIs & tearsheet periodic/monthly/rolling metrics; (5) quantile bucket assignment, decile geometry & Patton-Timmermann MR stationary bootstrap; and (6) pure-slice neutrality & strategy benchmark verification.
  - Add offline **`py-alfars/tests/test_diag_core.py`** and diagnostics oracle suites in `py-alfars/tests/test_human_oracles.py`, wired into `Makefile` & CI and verified under the `sys.meta_path` optional-dep import blocker.
- **Dedicated user guide & 100% L2 documentation closeout**:
  - Author `docs/user-guide/diagnostics-and-tearsheet.md` and synchronize all living developer docs (`overview.md`, `modules/l2/README.md`, `modules/l2/alfars-diag.md`, `modules/l2/alfars-risk.md`, `verification-and-oracles.md`, `engineering-workflow.md`) at Stage 3 closeout to mark **100% L2 Route B completion**.

### 6. Non-Negotiable Structural Invariants

1. **Strict Acyclic 8-Module Zero-L1/Zero-L2 Core DAG & Rust 2024 Layout**: `error` and `stats` are pure leaves; `multiple_testing` → `stats` (+ `alfars-finmath`); `performance` → `{error, stats}`; `tearsheet_metrics` → `stats` (+ `chrono`); `ic` → `{error, stats, multiple_testing}`; `quantile` → `{error, stats}`; `verify` → `{error, stats}`; `0` internal cycles, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, and **zero `alfars-data`, zero `alfars-executor`, zero sibling L2 deps, zero `statrs`, and zero `std::fs` inside core modules**.
2. **6-of-8 Legacy Domino Exit, 100% `alfars-risk::legacy` Deletion & Workspace-Wide `statrs` Elimination**: `crates/alfars-risk/src/legacy*` and `"alfars_risk::legacy::book_compat"` are deleted completely (making `alfars-risk` the first 100% legacy-free L2 crate); `alfars-diag` drops `alfars-risk`, `alfars-book`, `alfars-strat`, `alfars-expr`, `statrs`, `sha2`, and all `4` dev deps to reach **`8 prod / 0 dev` deps**; `statrs` is removed from the entire 21-crate workspace in favor of L0 `alfars-finmath`.
3. **One-Way Policy-Guarded `legacy/*` Quarantine**: All remaining `alfars-data` and `alfars-executor::legacy::serial_matrix` callers live strictly inside `alfars_diag::legacy::{factor_evidence, screen}` (`0` root re-exports, `0` `core → legacy` back-edges, per-submodule `tools/policy.toml [architecture.legacy_quarantine]` allowlists, `legacy_forbid_inherent_impls` on every core nominal type), with `legacy::factor_evidence` using `QcutLabelsView<'_>` (zero `alfars-expr`) and `legacy::screen` carrying zero `alfars_executor::legacy::research` imports.
4. **Single Authoritative Ex-Post Analytics Owner (Replace-Don't-Append)**: All seven fragmented ex-post clusters (`~2,000` prod LOC) converge into `alfars-diag` core modules with zero parallel duplicates retained in `alfars-lab`, `alfars-py`, `alfars-warehouse`, `alfars-mine`, or `alfars-executor::legacy`, and zero L2→L3 leakage (`xorshift64*` is local to `quantile`), while L3 rendering/formatting/orchestration and ex-ante/mining kernels remain strictly outside `alfars-diag`.
5. **11th 7/7 `[strict_lint_ratchet]` Crate (100% L0 + L1 + L2 Locked) & Offline `--lib` CI**: `#![forbid(unsafe_code)]`, locked in `tools/policy.toml [strict_lint_ratchet]` (`11/21` crates, `7/7` L2 crates), zero prod `.unwrap()`/`.expect()`/`todo!()`/bare `#[allow]`/`pub use *`, zero disk/`Rscript` unit tests, with offline `--lib`, `tests/public_api_contract.rs`, and `tests/multiple_testing_and_tearsheet.rs` green in `Makefile` & CI.
6. **Synchronized 3-Place Python Surface, Pure-NumPy Oracle & User Guide**: `alfars.evaluate_rank_ic` and `alfars.evaluate_multiple_testing` plus all repaired diagnostic Python classes & `.pyi` stubs remain 3-place synchronized; offline pure-NumPy `diag_stats_oracle.py` and `test_diag_core.py` pass under the `sys.meta_path` optional-dep blocker in CI; and `docs/user-guide/diagnostics-and-tearsheet.md` stays synchronized with core semantics.

## Alternatives Rejected

- **Keeping dead `MeasurementInput::Risk` (and `crates/alfars-risk/src/legacy*`) alive for backward compatibility**: `MeasurementInput::Risk` has zero callers anywhere in the workspace, yet keeping it alive forces `alfars-diag` to depend on `alfars-risk` and blocks retiring the last `37` LOC of `alfars-risk::legacy::book_compat`. Direct deletion both prunes dead code and achieves the workspace's first 100% legacy-free L2 crate.
- **Retaining `statrs = "0.17"` as an isolated heavy dependency of `alfars-diag`**: Across all 21 crates, `statrs` provides exactly two lines of normal CDF/ICDF math (`factor_evidence.rs:1236` and `alfars-warehouse/src/diag.rs:7129`) that L0 `alfars-finmath` (`norm_cdf`, `norm_inv_scalar`) already computes with zero external crate bloat. Removing `statrs` workspace-wide shrinks build time, lockfile footprint, and supply-chain surface cleanly.
- **Keeping `alfars-expr`, `alfars-strat`, `alfars-book`, or `alfars-risk` in `alfars-diag/Cargo.toml` to reuse legacy wrapper structs (or depending on `alfars-mine` for `xorshift64`)**: Drags heavy upstream crates (`clarabel`, `amd`, `nalgebra`, `lightgbm3-sys`, 43k-LOC `alfars-expr`) — or an illegal L2→L3 dependency — into read-only diagnostics solely for passive DTO wrappers and a 6-line PRNG. Pure slice inputs (`OptNeutralityInput`, `StratBenchmarkInput`, `QcutLabelsView<'_>`) and local 6–11 line deterministic hash/PRNG primitives eliminate four sibling L2 dependencies and six legacy allowlists immediately.
- **Forcing zero crate-wide L1 dependencies in ADR-016 by rewriting L3 `alfars-lab`/`alfars-warehouse`/`alfars-mine` factor-evidence callers inline**: `legacy::factor_evidence` and `legacy::screen` still bridge `AssembledDataEnv` and `serial_matrix` callers across four L3/L4 crates; rewriting L3 session workflows inside an L2 crate ADR violates vertical scope discipline. Achieving a **100% zero-L1, zero-sibling-L2 core DAG** while quarantining the two active L1 harnesses inside policy-guarded `legacy/*` mirrors [ADR-015](ADR-015-l2-pure-compute-execution-simulation-plane-decomposition.md)'s proven pattern and sets up clean L3 retirement.
- **Absorbing L3 report rendering (`factor_board.rs`, SVG/HTML `tearsheet.rs`, `reports.rs` table formatting, `trial_ledger.rs` persistence) or ex-ante/mining logic into `alfars-diag`**: Mixes Business/Presentation/Persistence plane responsibilities with pure-compute L2 statistical inference and violates ADR-006 plane separation.
- **Validating HAC/FDR/DSR via external `Rscript` (`sandwich`/`lmtest`) or `scipy`/`statsmodels`/`pandas` in CI**: Breaks hermetic offline CI environments (as demonstrated by `factor_evidence.rs:1778` pinning `sandwich == 3.1.3` and `lmtest == 0.9.40`). Independent pure-NumPy/stdlib `diag_stats_oracle.py` verified under the `sys.meta_path` import blocker provides reproducible, zero-optional-dep mathematical verification in every environment.

## Staged Vertical Implementation Plan (Stages 1–3 — Pending)

Implementation will proceed vertically across three stages after Phase 0B caller-first specifications (`docs/developer/specifications/l2/alfars-diag/`) and algorithm design notes (`docs/developer/algorithms/l2/alfars-diag/`) are ratified, keeping `make check` and `make test` green at every stage:

| Stage | Scope | Status & Target Exit Gate |
|---|---|---|
| **Stage 1: Dead-Code Pruning, 100% `alfars-risk::legacy` Retirement, 6-of-8 Domino Exit, Workspace `statrs` Removal, Core/Legacy Split, Zero-Debt Safety & 11th Strict Lint Ratchet** | Direct-delete `~700+` LOC of dead code (`portfolio_cmp` `todo!("DEBT-046")`, `11` dead `DiagEngine` methods, `7` dead `MeasurementInput` variants, `HypothesisLedger`, `39` dead DTOs, `4` re-exports, `11` free fns); delete `crates/alfars-risk/src/legacy*` & retire `"alfars_risk::legacy::book_compat"` (`alfars-risk` = first 100% legacy-free L2 crate); exit `6/8` legacy allowlists; drop `alfars-risk`, `alfars-book`, `alfars-strat`, `alfars-expr`, workspace-wide `statrs` (→ L0 `alfars-finmath`), `sha2` (→ L0a `Sha256Sink`), and all `4` dev deps → **`8 prod / 0 dev` deps**; break monolith into Stage-1 core (`error`, `stats` [fixing `-0.0` `average_ranks`], `multiple_testing` [delegating `inv_norm_cdf` → `alfars-finmath`], `tearsheet_metrics`, `verify`, `performance` KPI core, `ic` HAC core) + policy-quarantined `legacy::{factor_evidence, screen}`; zero out all `6` prod `.expect()`, `1` `todo!()`, `17` bare `#[allow]`, `2` `pub use *`; fix all `7` `--lib` `E0433` compile errors & remove disk/`Rscript` tests; lock `alfars-diag` as the **11th / 21** 7/7 `[strict_lint_ratchet]` crate (**100% L0+L1+L2**); wire `--lib` + `tests/public_api_contract.rs` into `Makefile` & CI. | **Pending** (`0` cycles, `8 prod / 0 dev` deps, `0` `statrs` workspace-wide, `alfars-risk` legacy-free, `11/21` `[strict_lint_ratchet]`, offline `--lib` CI green). |
| **Stage 2: Vertical Cross-Workspace Absorption (`~2,000` Prod LOC, Replace-Don't-Append) & `legacy_forbid_inherent_impls` Lockdown** | Vertically implement remaining core capabilities and replace all `7` fragmented ex-post clusters in place across `alfars-lab`, `alfars-py`, `alfars-warehouse`, `alfars-mine`, and `alfars-executor::legacy`: (1) `performance` (backtest KPIs, drawdown, `compute_backtest_report`, `excess_return_metrics`); (2) `quantile` (`build_quantile_assignment` w/ local FNV-1a/SplitMix64, decile geometry, Patton-Timmermann MR stationary bootstrap w/ local `xorshift64*`, role classification & active excess); (3) `ic` (streaming Rank IC, multi-horizon HAC, rank autocorrelation); (4) `multiple_testing` (BY-FDR, directional `normal_p_value`, DSR, `statistical_power`); (5) `stats` (return moments, quantiles, correlation helpers); (6) redirect `ml_bundle::acklam_norm_inv` → L0 `alfars-finmath::norm_inv_scalar`; lock every core nominal type in `tools/policy.toml [architecture.legacy_forbid_inherent_impls]`. | **Pending** (`~2,000` prod LOC absorbed with `0` retained duplicates, `0` zero-caller new `pub` symbols, `0` L2→L3 PRNG leakage, `make check && make test` green). |
| **Stage 3 (Closeout): Python 3-Place Surface, Pure-NumPy `diag_stats_oracle.py`, CI Wiring, User Guide & 100% L2 Completion** | Expose 3-place synced `alfars.evaluate_rank_ic` and `alfars.evaluate_multiple_testing`; repair all audited Python classes & `.pyi` bugs (`BacktestResult.periodic_table` `"Q"` → `"W"`, `rf` `Mapping` bug, `periods_per_year`/`rolling_window`/`pbo`/`DiagConfig.inference_lag` validation, `FactorTestReport` `.pyi` docstrings, `__repr__` across all diagnostic classes/views, bare `#[allow]` in `reports.rs`/`trial_ledger.rs`); deliver offline zero-optional-dep pure-NumPy/stdlib `py-alfars/tests/oracles/diag_stats_oracle.py` (6 statistical families) + `py-alfars/tests/test_diag_core.py` + `test_human_oracles.py` suites wired into CI (verified under `sys.meta_path` import blocker); author `docs/user-guide/diagnostics-and-tearsheet.md` and close out all living docs for **100% L2 Route B completion**. | **Pending** (`make check && make test && make demo` + blocked-import pytest + `tools/check_policy.py --diff` 100% green). |

## Consequences

- **Expected Benefits**:
  - Completes **100% of Route B L2 decomposition (`7/7` L2 crates)** and locks **100% of L0 + L1 + L2 (`11/21` workspace crates)** under the 7/7 `[strict_lint_ratchet]`.
  - Produces a landmark workspace domino effect: **100% deletes `crates/alfars-risk/src/legacy*`** (the first completely legacy-free L2 crate), exits **6 of 8** legacy quarantine allowlists, drops **4 sibling L2 crates** (severing `clarabel`, `amd`, `nalgebra`, `lightgbm3-sys` from diagnostics builds), and **eliminates `statrs` across the entire 21-crate workspace**.
  - Consolidates **`~2,000` prod LOC** of duplicated ex-post statistics across `alfars-lab`, `alfars-py`, `alfars-warehouse`, `alfars-mine`, and `alfars-executor::legacy` into a single audited, zero-L1, zero-sibling-L2 8-module core DAG, fixing the `-0.0` `average_ranks` bug and severing L2→L3 `xorshift64` leakage.
  - Restores all offline `--lib` unit tests into CI (replacing broken `parquet`/private-disk/`Rscript` tests), fixes real `.pyi`/runtime Python surface bugs, establishes 6-family independent pure-NumPy oracle verification (`diag_stats_oracle.py`), and ships the missing diagnostics user guide.
- **Trade-offs & Risks**:
  - **Retaining `alfars-data` and `alfars-executor` strictly inside `legacy/*`**: Because `legacy::factor_evidence` and `legacy::screen` still service four active L3/L4 callers (`alfars-lab`, `alfars-mine`, `alfars-py`, `alfars-warehouse`), `alfars-diag`'s Cargo manifest retains `alfars-data` and `alfars-executor` solely for `legacy/*` rather than reaching crate-wide zero-L1 in ADR-016. Core's 8-module DAG is 100% zero-L1 and zero-sibling-L2, and mechanical `tools/policy.toml` quarantine prevents any regression while setting up clean L3 drainage.
  - **Cross-workspace touchpoints across L0/L2/L3/L4**: Deleting `alfars-risk::legacy`, eliminating `statrs` workspace-wide, migrating `legacy::factor_evidence`/`screen` callers, and replacing `~2,000` prod LOC across seven clusters touches `alfars-risk`, `alfars-executor`, `alfars-lab`, `alfars-warehouse`, `alfars-mine`, and `alfars-py`; mitigated by caller-first Phase 0B specs, three vertical stages, deterministic parity tests, and `tools/check_policy.py`.
  - **Numerical tie & PRNG parity during Stage 2 absorption**: Fixing the `-0.0` `average_ranks` bug and replacing `alfars_mine::gp::xorshift64` with a local `xorshift64*` inside `quantile` requires explicit parity checks against existing deterministic fixtures and `diag_stats_oracle.py`.

### Verified Baseline (`b530f89`) vs. Target Architectural Metrics (Phase 0A — Implementation Pending)

| Metric | Pre-ADR-016 Baseline (Verified, `b530f89`) | Target State (ADR-016 Stages 1–3 Complete) |
|---|---|---|
| `crates/alfars-diag` Footprint & Layout | `5` `src/` files (`8,331 LOC` = `6,339` prod + `1,992` unit-test) + `1` `tests/` (`527 LOC`) = **`8,858` Rust LOC**; `0` `mod.rs`, `0` `#[path]`, **`2` `pub use *`** (`lib.rs:12–13`); **`src/lib.rs` `3,607`-LOC monolith**; **`~700+` LOC 0-caller dead surface** (`11/14` `DiagEngine` methods incl. `todo!("DEBT-046")`, `7/9` `MeasurementInput` variants, `HypothesisLedger` + `39` DTOs, `4` re-exports, `11` free fns) | Acyclic **8-module core DAG** + **`2` quarantined `legacy/*` submodules** + `tests/public_api_contract.rs` + `tests/multiple_testing_and_tearsheet.rs`; `0` `mod.rs`, `0` `#[path]`, **`0` `pub use *`**; all `~700+` LOC dead surface deleted; **`~2,000` prod LOC** absorbed vertically across `alfars-lab`/`alfars-py`/`alfars-warehouse`/`alfars-mine`/`alfars-executor::legacy` (`0` retained duplicates, `0` zero-caller new `pub` symbols) |
| Internal Module Graph | Monolithic `lib.rs` splitting inherent `impl DiagEngine` with `strat.rs`; upward `super::` back-edges from `factor_evidence.rs` & `strat.rs`; duplicated `average_ranks` (`-0.0` bug), Pearson (`3×`), BH-FDR (`2×`), normal p-values (`2×`), moment loops (`2×`), `79`-LOC `inv_norm_cdf` | **`0` internal cycles**: strict **8-module zero-L1/zero-L2 core DAG** (`error`, `stats` pure leaves; `multiple_testing` → `stats`; `performance` → `{error, stats}`; `tearsheet_metrics` → `stats`; `ic` → `{error, stats, multiple_testing}`; `quantile` → `{error, stats}`; `verify` → `{error, stats}`) + one-way `legacy::{factor_evidence, screen}` → `core` |
| Production & Dev Dependencies | **`14` prod deps** (`alfars-book`, `alfars-contracts`, `alfars-core`, `alfars-data`, `alfars-executor`, `alfars-expr`, `alfars-finmath`, `alfars-risk`, `alfars-strat`, `chrono`, `serde`, `serde_json`, `sha2`, `statrs`) + **`4` dev deps** (`alfars-data[test-support]`, `approx`, `proptest`, `tempfile`) | **`8` prod deps** (`alfars-core`, `alfars-contracts`, `alfars-finmath`, `chrono`, `serde`, `serde_json`, plus `alfars-data` & `alfars-executor` strictly confined to `legacy/`) + **`0` dev deps**; **`0` `alfars-risk`/`alfars-book`/`alfars-strat`/`alfars-expr`**, **`0` `statrs` workspace-wide** (→ L0 `alfars-finmath`), **`0` `sha2`** (→ L0a `Sha256Sink`), **`0` L1/sibling-L2 deps in core** |
| Legacy Quarantine & Domino Impact | Consumes **`8` legacy allowlists** (sole consumer of `alfars_risk::legacy::book_compat`, plus `executor::legacy::{matching, research, serial_matrix}`, `book::legacy::neutral_qp`, `strat::legacy::factor_warehouse`, `expr::legacy::qcut`, `data::legacy::research`) | **Exits `6 of 8` allowlists**; **100% deletes `crates/alfars-risk/src/legacy*`** (`alfars-risk` = **first 100% legacy-free L2 crate**); shrinks `alfars_expr::legacy::qcut` (`3 → 2` crates); core consumes **`0` legacy allowlists**; `legacy::{factor_evidence, screen}` policy-guarded with `0` root re-exports & `legacy_forbid_inherent_impls` on all core types |
| Safety Ratchet, Offline `--lib` CI, Oracle, Python & Docs | `#![forbid(unsafe_code)]`, NOT in `[strict_lint_ratchet]`; **`6` prod `.expect()`**, **`1` prod `todo!()`**, **`17` bare `#[allow]`**, **`2` `pub use *`**; `--lib` fails with **`7` `E0433` errors** (`parquet::`), reads `.data/tick/...`, missing golden JSON, spawns `Rscript` (`50` `--lib` tests excluded from CI); `0` standalone Python fns, `.pyi` `"Q"`/`"W"`, `rf` `Mapping`, validation & `__repr__` bugs; `0` oracle; `0` user guide | `#![forbid(unsafe_code)]` + locked as **`11th / 21` `[strict_lint_ratchet]` crate (7/7 lints — 100% of L0 + L1 + L2!)**; `0` prod `.unwrap()`/`.expect()`/`todo!()`/bare `#[allow]`/`pub use *`; offline `--lib` + `tests/public_api_contract.rs` + `multiple_testing_and_tearsheet.rs` green in CI; 3-place synced **`alfars.evaluate_rank_ic`** & **`alfars.evaluate_multiple_testing`** + all Python/`.pyi` bugs fixed; pure-NumPy **`diag_stats_oracle.py`** (6 families) & `test_diag_core.py` in CI under import blocker; `docs/user-guide/diagnostics-and-tearsheet.md` published |
