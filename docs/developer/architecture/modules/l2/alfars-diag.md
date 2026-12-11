# `alfars-diag` Architecture

> Layer: **L2 Pure-Compute Ex-Post Diagnostics Plane (`alfars-diag`, Depth 4 Read-Only Sink & Final Route B L2 Crate — 7/7 L2 Complete!)** · Governing ADR: [ADR-016](../../../decisions/ADR-016-l2-pure-compute-ex-post-diagnostics-plane-decomposition.md) (**Accepted / Implemented — Stages 1–3 Complete**)
> Scope: **Living implemented architecture & boundaries (Stages 1–3 Complete)** contrasted against the verified pre-ADR-016 baseline (`b530f89`). Behavioral specifications (`docs/developer/specifications/l2/alfars-diag/`) and algorithm design notes (`docs/developer/algorithms/l2/alfars-diag/`) live alongside this architecture document (see [`specifications/README.md`](../../../specifications/README.md) and [`algorithms/README.md`](../../../algorithms/README.md)).

## Purpose & Responsibility Boundaries

- **Owns (Implemented — ADR-016 Stages 1–3 Complete)**:
  - **Pure-compute, read-only, zero-L1, zero-sibling-L2 ex-post statistical inference, performance analytics, tearsheet metrics, IC/HAC evaluation, quantile/decile/MR bootstrap diagnostics, and pure-slice neutrality/benchmark verification** at L2 Depth 4:
    - **Native error taxonomy (`error`)**: Pure leaf `DiagError` with zero internal dependencies.
    - **Core non-parametric & distributional statistics (`stats`)**: Pure leaf unifying `average_ranks` (fixing the `-0.0` tie/ordering bug in baseline `strat.rs`), `pearson_corr`, `rank_ic`, `ols_slope`, `return_moments`, and `linear_quantile_sorted` — consolidating `3` Pearson copies, `2` moment loops, and `~260` prod LOC across `6` cross-workspace files.
    - **Multiple-testing & statistical inference (`multiple_testing`)**: `two_sided_normal_p`, `one_sided_normal_p`, `normal_p_value`, `inv_norm_cdf` (delegating to L0 `alfars_finmath::norm_inv_scalar`, retiring the `79`-LOC duplicate), `bh_fdr_nan_safe`, `by_fdr_nan_safe`, `deflated_sharpe_from_moments`, `deflated_sharpe_ratio`, `probability_of_backtest_overfitting`, and `statistical_power`.
    - **Ex-post backtest performance KPIs & drawdown (`performance`)**: `BacktestSummary`, `summarize_backtest_series`, `compute_drawdown`, `compute_backtest_report`, and `excess_return_metrics` — replacing `~385` prod LOC across `alfars-lab/src/{t2_weights.rs, reports.rs}` and `alfars-executor::legacy::research::compute_report`.
    - **Tearsheet periodic, monthly & rolling analytics (`tearsheet_metrics`)**: `BacktestSeriesInput`, `PeriodicFreq`, `compute_periodic_table`, `compute_monthly_matrix`, `compute_rolling_metrics`, and `compute_pm_tearsheet` (zero `.expect()`).
    - **Information coefficient, Newey-West HAC & rank autocorrelation (`ic`)**: `hac_inference`, `YearlyRankIc`, `RankIcSummary`, `RankAutocorrSummary`, `compute_t_stats`, `summarize_ic_slice`, `summarize_rank_ic_streaming`, and `summarize_rank_autocorr` — replacing `~410` prod LOC in `alfars-lab/src/t2_weights.rs`.
    - **Quantile bucketing, decile geometry, Patton-Timmermann MR stationary bootstrap & active excess (`quantile`)**: `QuantileAssignment`, `QuantileCoverage`, `QuantileMinObsPolicy`, `build_quantile_assignment` (local 11-line FNV-1a/SplitMix64 `tie_break_hash`, zero `alfars-book` dep), `RoleThresholds`, `DecileRole`, `DecileGeometrySummary`, `DecileGeometryBlock`, `LongOnlyExcessSummary`, `MrBootstrapInput`, `compute_mr_stationary_bootstrap` (local 6-line `xorshift64*`, eliminating L2→L3 `alfars_mine::gp::xorshift64` leakage), `compute_decile_geometry`, `classify_decile_role`, `summarize_active_excess`, and `build_long_only_excess` — replacing `~775` prod LOC (`~305` bucket assignment + `~470` decile/MR/role/active excess).
    - **Pure-slice neutrality & strategy benchmark verification (`verify`)**: `OptNeutralityInput` / `verify_opt_neutrality` (zero `alfars-book` dep) and `StratBenchmarkInput` / `StratBenchmarkScore` / `StratBenchmarkComparison` / `compare_strat_benchmarks` (zero `alfars-strat` dep).
- **Clean Quantitative Pipeline Separation**:
  - `alfars-expr` (label-free factors) → `alfars-strat` (supervised alpha models) → `alfars-risk` (ex-ante risk & style models) → `alfars-book` (single-book weight construction) → `alfars-portfolio` (multi-book blending, MTM valuation, deadzone, lot rounding & parent rebalance planning) → `alfars-executor` (execution simulation, settlement & intraday LOB matching) → **`alfars-diag` (read-only ex-post analytics sink: stats, multiple testing, performance KPIs, tearsheet metrics, IC/HAC, quantile/decile/MR bootstrap & pure verification)**.
- **Does NOT own (Explicit Non-Goals & Single-Owner Boundaries)**:
  - **Scalar normal distribution CDF/ICDF (`norm_cdf`, `norm_inv_scalar`)** → owned strictly by L0 `alfars-finmath` (eliminating `statrs` across the entire 21-crate workspace and retiring duplicate `acklam_norm_inv` / `inv_norm_cdf` copies).
  - **SHA-256 canonical hashing** → owned strictly by L0a `alfars-core` (`alfars_core::codec::canonical_json::Sha256Sink`), eliminating direct `sha2`.
  - **Ex-ante factor evaluation, `qcut` AST operators, alpha training, ex-ante risk estimation, weight optimization, rebalance planning, or execution simulation** → owned strictly by upstream L2 crates (`alfars-expr`, `alfars-strat`, `alfars-risk`, `alfars-book`, `alfars-portfolio`, `alfars-executor`); ex-ante computation never depends on ex-post `alfars-diag` (**Invariant I-08**), and `alfars-diag`'s core 8-module DAG carries **zero sibling L2 dependencies**.
  - **Physical Parquet/Arrow market-data I/O or `alfars-persistence`** → owned by L1 (`alfars-data` / `alfars-persistence`); `alfars-diag` has zero direct `alfars-persistence` deps, zero `parquet` deps, zero `std::fs` in core, and confines `alfars-data` strictly to `legacy/*`.
  - **L3 report/SVG/HTML rendering, factor boards, trial-ledger persistence, warehouse lifecycle, or GP/GPU mining** → owned by L3 (`alfars-lab`, `alfars-warehouse`, `alfars-mine`, `alfars-audit`).
  - **Reserved for Future L3 Refactors (Explicitly Deferred)**:
    - Migrating `alfars-lab`, `alfars-mine`, `alfars-py`, and `alfars-warehouse` callers off `alfars_diag::legacy::{factor_evidence, screen}` so `alfars-diag` can ultimately drop its legacy-only `alfars-data` and `alfars-executor` manifest entries;
    - Retiring `alfars_data::legacy::research` and `alfars_executor::legacy::serial_matrix` during L3 `alfars-lab` decomposition.

## Pre-ADR-016 Baseline vs. Implemented Architecture (Stages 1–3 Complete)

> **Status**: `ADR-016` is **Accepted / Implemented (Stages 1–3 Complete — Final Route B L2 Crate; 7/7 L2 Crates Decomposed & Locked)**. The left column records the verified baseline (`crates/alfars-diag` at commit `b530f89`); the right column records the verified final implemented state across Stages 1–3.

| Dimension | Pre-ADR-016 Baseline (Verified, `b530f89`) | Implemented Architecture (ADR-016 Stages 1–3 Complete) |
|---|---|---|
| **Crate Footprint & Layout** | `5` `src/` files / **`8,331` LOC** (`6,339` prod + `1,992` unit-test) + `1` `tests/multiple_testing_and_tearsheet.rs` (`527` LOC) = **`8,858` Rust LOC**; `0` `mod.rs`, `0` `#[path]`, **`2` `pub use *`** (`lib.rs:12–13`); **`src/lib.rs` is a `3,607`-LOC monolith** (`2,442` prod + `1,165` test); **`~700+` LOC 0-caller dead surface** (`11/14` `DiagEngine` methods incl. `todo!("DEBT-046")`, `7/9` `MeasurementInput` variants, `HypothesisLedger` + `39` DTOs, `4` re-exports, `11` free fns). | **`12` `src/` files / `9,220` LOC** (`7,192` prod + `2,028` unit-test) + **`2` `tests/` files / `925` LOC** (`multiple_testing_and_tearsheet.rs` `538`, `public_api_contract.rs` `387`) = **`10,145` Rust LOC**; `0` `mod.rs`, `0` `#[path]`, **`0` `pub use *`**; `src/lib.rs` is `72` LOC; all `~700+` LOC dead surface deleted; **`-1,881` prod LOC** (`-2,106` total; `t2_weights.rs` `-1,690` LOC) deleted across `alfars-lab`/`alfars-mine`/`alfars-py`/`alfars-warehouse` (`Replace-Don't-Append`, `0` zero-caller new `pub` symbols). |
| **Internal Module Graph** | Split inherent `impl DiagEngine` across `lib.rs` & `strat.rs`; upward `super::` back-edges from `factor_evidence.rs` & `strat.rs`; intra-crate duplication (`average_ranks` w/ `-0.0` bug in `strat.rs`, `3` Pearson corrs, `2` BH-FDRs, `2` normal p-values, `2` moment loops, `79`-LOC `inv_norm_cdf`). | **Strict acyclic 8-module zero-L1/zero-L2 core DAG (`0` cycles)**: pure leaves `error` & `stats`; `multiple_testing` → `stats`; `performance` → `{error, stats}`; `tearsheet_metrics` → `stats`; `ic` → `{error, stats, multiple_testing}`; `quantile` → `{error, stats}`; `verify` → `{error, stats}` (`performance ⊥ ic ⊥ quantile`); plus one-way **`legacy::{factor_evidence, screen}`** → `core`. |
| **Cargo Dependency Profile** | **`14` prod deps** (heaviest L2 crate: `alfars-book`, `alfars-contracts`, `alfars-core`, `alfars-data`, `alfars-executor`, `alfars-expr`, `alfars-finmath`, `alfars-risk`, `alfars-strat`, `chrono`, `serde`, `serde_json`, `sha2`, `statrs`) + **`4` dev deps** (`alfars-data[test-support]`, `approx`, `proptest`, `tempfile`, all unused or broken-test-only). | **`8` prod deps** (`alfars-core`, `alfars-contracts`, `alfars-finmath`, `chrono`, `serde`, `serde_json`, plus `alfars-data` & `alfars-executor` strictly confined to `legacy/`) + **`0` dev deps**; dropped `4` sibling L2 crates (`risk`/`book`/`strat`/`expr`), eliminated **`statrs` workspace-wide** (→ L0 `alfars-finmath`), replaced `sha2` (→ L0a `Sha256Sink`), **`0` L1/sibling-L2 deps in core**. |
| **Legacy Quarantine & Domino Impact** | Consumes **`8` `tools/policy.toml` allowlists**: `alfars_risk::legacy::book_compat` (**sole workspace consumer**), `alfars_executor::legacy::{matching, research, serial_matrix}`, `alfars_book::legacy::neutral_qp`, `alfars_strat::legacy::factor_warehouse`, `alfars_expr::legacy::qcut`, `alfars_data::legacy::research`. | **Exited `6 of 8` allowlists**; **100% deleted `crates/alfars-risk/src/legacy*`** (**`alfars-risk` is the workspace's first 100% legacy-free L2 crate!**); shrunk `alfars_expr::legacy::qcut` (`3 → 2` crates); core consumes **`0` legacy allowlists**; `legacy::{factor_evidence, screen}` policy-guarded (`0` root re-exports, `0` core back-edges, **`33`** core nominal types locked in `legacy_forbid_inherent_impls`). |
| **Cross-Workspace Fragmented Code** | **`~2,000` prod LOC** of pure ex-post analytics fragmented across `alfars-lab` (`t2_weights.rs`, `reports.rs`, `pipeline_runner.rs`, `factor_corr.rs`, `trial_ledger.rs`, `declarative_warehouse_diag.rs`, `strat_factor_benchmarks.rs`, `ml_bundle.rs`), `alfars-py` (`lab_backtest.rs`), `alfars-warehouse` (`diag.rs`), `alfars-mine` (`panel.rs`, `gp::xorshift64` leakage), and `alfars-executor::legacy::research`. | Single authoritative L2 Depth-4 owner for all `7` ex-post clusters (`performance`, `quantile`, `ic`, `multiple_testing`, `stats`, plus normal CDF/ICDF converged onto L0 `alfars-finmath`), deleting **`-1,881` upstream prod LOC** in place and severing L2→L3 `xorshift64` leakage. |
| **Safety, Lints & Offline `--lib` CI** | `#![forbid(unsafe_code)]`, NOT in `[strict_lint_ratchet]`; **`6` prod `.expect()`**, **`1` prod `todo!()`**, **`17` bare `#[allow]`**, **`2` `pub use *`**; `--lib` failed to compile with **`7` `E0433` errors** (`parquet::` at `lib.rs:3297–3370`), read `.data/tick/...` & nonexistent `fdr_golden.json`, spawned `Rscript` (`sandwich == 3.1.3`, `lmtest == 0.9.40`) — all **`50`** unit tests omitted from `Makefile`/CI. | `#![forbid(unsafe_code)]` + locked as **`11th / 21` `[strict_lint_ratchet]` crate (7/7 lints — completing 7/7 L2 crates, 100% L0 + 100% L2 + L1 `alfars-persistence`!)**; `0` prod `.unwrap()`/`.expect()`/`todo!()`/bare `#[allow]`/`pub use *`; zero disk/`Rscript` unit tests; **`48` offline Rust tests** (`35` `--lib` + `5` `public_api_contract` + `8` `multiple_testing_and_tearsheet`) wired into `Makefile` & CI. |
| **Python Surface, Oracle & Docs** | `0` standalone diagnostic Python functions; `.pyi` bugs (`BacktestResult.periodic_table` `"Q"` vs. Rust `"W"`, misplaced `FactorTestReport` docstrings), `rf` `Mapping` key-iteration bug, missing validation (`periods_per_year`/`rolling_window`/`pbo`/`DiagConfig.inference_lag`), missing `__repr__` across 11 classes/views, bare `#[allow]` in `reports.rs`/`trial_ledger.rs`; `0` oracle; `0` user guide; stale `overview.md`. | 3-place synced **`alfars.evaluate_rank_ic`** & **`alfars.evaluate_multiple_testing`** + all audited Python/`.pyi`/validation/`__repr__` bugs fixed; offline zero-optional-dep pure-NumPy **`py-alfars/tests/oracles/diag_stats_oracle.py`** (`1,780` LOC, 6 statistical families) + **`test_diag_core.py`** (`481` LOC) + `test_human_oracles.py` suites in CI under `sys.meta_path` import blocker; **`docs/user-guide/diagnostics-and-tearsheet.md`** (`155` LOC) published. |

## Cross-Layer Seam: Pure-Compute Zero-L1/Zero-L2 Core vs. Quarantined Legacy Boundary (`alfars-diag` ↔ L0/L1/L2/L3/L4)

Under ADR-016, `alfars-diag` enforces a sharp seam between its **pure-compute, zero-L1, zero-sibling-L2 core** and its **two policy-quarantined `legacy/*` harnesses**. Core ex-post functions consume strictly borrowed numeric slices, dates, and pure L0 contracts/math primitives — never `alfars-data`, never `alfars-executor`, never `alfars-expr`/`strat`/`risk`/`book`, never `statrs`, and never disk I/O. Only `legacy::{factor_evidence, screen}` touch L1 `alfars-data` and `alfars-executor::legacy::serial_matrix` until L3 workflows retire them:

```text
[L3 Workflows · alfars-lab / warehouse / mine]    [L4 Surfaces · alfars-py / alfars]
  Owns factor_board, SVG/HTML tearsheet.rs,         alfars-py exposes stateless evaluate_rank_ic &
  reports.rs formatting, trial_ledger persistence,  evaluate_multiple_testing + repaired Python views;
  warehouse lifecycle, GP/GPU mining & orchestration. adapts QcutLabelsView<'_> (zero alfars-expr in diag).
            │                                                   │
            │ Core calls: borrowed f64 slices, dates,           │ Legacy calls (policy-allowlisted):
            │ OptNeutralityInput, StratBenchmarkInput,          │ legacy::factor_evidence (lab/mine/py/warehouse)
            │ BacktestSeriesInput, MrBootstrapInput             │ legacy::screen (lab/py)
            ▼                                                   ▼
┌────────────────────────────────────────────────┐  ┌───────────────────────────────────────────────────┐
│ L2 Core · alfars-diag (Zero L1 · Zero Sibling  │  │ alfars-diag::legacy/* (Policy-Quarantined)        │
│ L2 · Zero statrs · #![forbid(unsafe_code)])    │◄─┤  • legacy::factor_evidence (QcutLabelsView<'_>)   │
│ error · stats · multiple_testing · performance │  │  • legacy::screen (CR-068 factor_test / Screen*)  │
│ tearsheet_metrics · ic · quantile · verify     │  │    (Zero alfars-expr · Zero legacy::research)     │
└───────────────┬──────────────┬─────────────────┘  └──────────┬──────────────────────┬─────────────────┘
                │              │                               │                      │
                ▼              ▼                               ▼                      ▼
[L0 alfars-finmath]     [L0a core / L0b contracts]  [L2 alfars-executor::legacy]  [L1 alfars-data]
  norm_cdf                TradingDate · Sha256Sink    serial_matrix only            legacy::research
  norm_inv_scalar         NetPositionView · Fill      (zero matching/research)      read-only views
  (Zero statrs!)          BacktestReport
```

## Implemented Core Topology (Rust 2024 Edition — ADR-016)

```mermaid
flowchart TB
    subgraph CORE["L2 Core · alfars-diag (Acyclic 8-Module Rust 2024 DAG · Zero L1 / Zero Sibling L2 / Zero statrs · #![forbid(unsafe_code)])"]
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

    subgraph LEGACY["alfars-diag::legacy (Policy-Quarantined · Zero Core Back-Edges · Zero Root Re-Exports)"]
        leg_fe["legacy::factor_evidence"]
        leg_sc["legacy::screen"]
    end

    leg_fe --> st
    leg_fe --> ic
    leg_fe --> mt
    leg_sc --> st
    leg_sc --> perf
```

```text
crates/alfars-diag/src/              # Implemented Rust 2024 Layout (12 src/ files · 9,220 LOC · 0 mod.rs · 0 pub use * · 0 #[path])
├── lib.rs                           # `#![forbid(unsafe_code)]`, 7/7 strict lint ratchet (11/21 — 100% L0 + 100% L2 + L1 persistence!), caller-backed core exports, zero legacy root re-exports
├── error.rs                         # [Pure Leaf · 0 internal deps] Native `DiagError`
├── stats.rs                         # [Pure Leaf · 0 internal deps] `average_ranks` (-0.0 normalized), `pearson_corr`, `rank_ic`, `ols_slope`, `return_moments`, `linear_quantile_sorted`
├── multiple_testing.rs              # [→ stats, alfars-finmath] `two_sided_normal_p`, `one_sided_normal_p`, `normal_p_value`, `inv_norm_cdf` (→ `alfars_finmath::norm_inv_scalar`), `bh_fdr_nan_safe`, `by_fdr_nan_safe`, `deflated_sharpe_from_moments`, `deflated_sharpe_ratio`, `probability_of_backtest_overfitting`, `statistical_power`
├── performance.rs                   # [→ {error, stats}] `BacktestSummary`, `summarize_backtest_series`, `compute_drawdown`, `compute_backtest_report`, `excess_return_metrics`
├── tearsheet_metrics.rs             # [→ stats, chrono] `BacktestSeriesInput`, `PeriodicFreq`, `compute_periodic_table`, `compute_monthly_matrix`, `compute_rolling_metrics`, `compute_pm_tearsheet` (zero `.expect()`)
├── ic.rs                            # [→ {error, stats, multiple_testing}] `hac_inference`, `YearlyRankIc`, `RankIcSummary`, `RankAutocorrSummary`, `compute_t_stats`, `summarize_ic_slice`, `summarize_rank_ic_streaming`, `summarize_rank_autocorr`
├── quantile.rs                      # [→ {error, stats}] `QuantileAssignment`, `QuantileCoverage`, `QuantileMinObsPolicy`, `build_quantile_assignment` (local FNV-1a/SplitMix64), `RoleThresholds`, `DecileRole`, `DecileGeometrySummary`, `DecileGeometryBlock`, `LongOnlyExcessSummary`, `MrBootstrapInput`, `compute_mr_stationary_bootstrap` (local `xorshift64*`), `compute_decile_geometry`, `classify_decile_role`, `summarize_active_excess`, `build_long_only_excess`
├── verify.rs                        # [→ {error, stats}] Pure-slice `OptNeutralityInput`/`verify_opt_neutrality` & `StratBenchmarkInput`/`StratBenchmarkScore`/`StratBenchmarkComparison`/`compare_strat_benchmarks`
├── legacy.rs                        # [Quarantine] Policy-guarded sink; zero core back-edges; every core nominal type locked in `legacy_forbid_inherent_impls`
└── legacy/
    ├── factor_evidence.rs           #   Allowlist: lab/mine/py/warehouse; confines `alfars-data` & `alfars-executor::legacy::serial_matrix`; borrowed `QcutLabelsView<'_>` (0 `alfars-expr`); delegates math to core `{stats, ic, multiple_testing}`
    └── screen.rs                    #   Allowlist: lab/py; confines CR-068 `factor_test` & `ScreenSection`/`ScreenFreezeEvent` (0 `alfars_executor::legacy::research`); delegates math to core `{stats, performance}`
crates/alfars-diag/tests/            # Offline external suites wired into Makefile & CI
├── public_api_contract.rs           # New offline external public-API contract suite (Stage 1)
└── multiple_testing_and_tearsheet.rs# Existing integration suite (kept green across Stages 1–3)
```

### Internal Acyclic Dependency Rules

- **Strict Core DAG (`0` cycles)**:
  - `error` and `stats` have **0 internal dependencies** (pure leaves).
  - `multiple_testing` → `stats` (+ L0 `alfars-finmath`).
  - `performance` → `{error, stats}`.
  - `tearsheet_metrics` → `stats` (+ `chrono`).
  - `ic` → `{error, stats, multiple_testing}`.
  - `quantile` → `{error, stats}`.
  - `verify` → `{error, stats}`.
  - **Peer orthogonality**: `error ⊥ stats`; `multiple_testing ⊥ performance ⊥ tearsheet_metrics ⊥ quantile ⊥ verify`; `ic ⊥ {performance, tearsheet_metrics, quantile, verify}`.
- **One-Way Legacy Isolation**:
  - `legacy::factor_evidence` → core `{stats, ic, multiple_testing}` + L0 + L1 `alfars-data` + `alfars-executor::legacy::serial_matrix`.
  - `legacy::screen` → core `{stats, performance}` + L0 + L1 `alfars-data`.
  - No core module may import `crate::legacy::*`, `alfars_data::*`, `alfars_executor::*`, `alfars_expr::*`, `alfars_strat::*`, `alfars_risk::*`, `alfars_book::*`, `statrs::*`, or `std::fs`.
  - `tools/policy.toml [architecture.legacy_forbid_inherent_impls]` mechanically forbids inherent `impl` blocks for every core nominal type inside `crates/alfars-diag/src/legacy/`.

### Core Module Boundaries & Visibility

| Module | Owns (Target — ADR-016) | Strictly Forbidden |
|---|---|---|
| **`error`** | Native `DiagError` taxonomy | Internal back-edges, `alfars-data` / `parquet` / `std::io` error coupling |
| **`stats`** | `average_ranks` (`-0.0` normalized), `pearson_corr`, `rank_ic`, `ols_slope`, `return_moments`, `linear_quantile_sorted` | Duplicate Pearson/rank/moment loops elsewhere, `statrs`, L1/L2 deps |
| **`multiple_testing`** | `two_sided_normal_p`, `one_sided_normal_p`, `normal_p_value`, `inv_norm_cdf` (delegating to L0 `alfars_finmath::norm_inv_scalar`), `bh_fdr_nan_safe`, `by_fdr_nan_safe`, `deflated_sharpe_from_moments`, `deflated_sharpe_ratio`, `probability_of_backtest_overfitting`, `statistical_power` | Hand-rolled `acklam_norm_inv` / `79`-LOC `inv_norm_cdf`, `statrs`, dead `bh_fdr`/`bonferroni`/`two_sample_ks` shells |
| **`performance`** | `BacktestSummary`, `summarize_backtest_series`, `compute_drawdown`, `compute_backtest_report`, `excess_return_metrics` | Execution simulation loops (`alfars-executor`), L3 `reports.rs` table formatting, L1 I/O |
| **`tearsheet_metrics`** | `BacktestSeriesInput`, `PeriodicFreq`, `compute_periodic_table`, `compute_monthly_matrix`, `compute_rolling_metrics`, `compute_pm_tearsheet` | Prod `.expect()`, SVG/HTML rendering (`alfars-lab/src/tearsheet.rs`), `"Q"` stub mismatches |
| **`ic`** | `hac_inference`, `YearlyRankIc`, `RankIcSummary`, `RankAutocorrSummary`, `compute_t_stats`, `summarize_ic_slice`, `summarize_rank_ic_streaming`, `summarize_rank_autocorr` | External `Rscript` subprocess checks, `alfars-data` / `serial_matrix` coupling |
| **`quantile`** | `QuantileAssignment`, `QuantileCoverage`, `QuantileMinObsPolicy`, `build_quantile_assignment` (local FNV-1a/SplitMix64 `tie_break_hash`), `RoleThresholds`, `DecileRole`, `DecileGeometrySummary`, `DecileGeometryBlock`, `LongOnlyExcessSummary`, `MrBootstrapInput`, `compute_mr_stationary_bootstrap` (local `xorshift64*`), `compute_decile_geometry`, `classify_decile_role`, `summarize_active_excess`, `build_long_only_excess` | `alfars-book` deps, `alfars-expr::legacy::qcut` deps, L2→L3 `alfars_mine::gp::xorshift64` leakage, `t2_weights` execution loops |
| **`verify`** | Pure-slice `OptNeutralityInput` / `verify_opt_neutrality`, `StratBenchmarkInput` / `StratBenchmarkScore` / `StratBenchmarkComparison` / `compare_strat_benchmarks` | `alfars-book` / `alfars-strat` / `alfars-risk` legacy DTO coupling, `DiagEngine` god-struct |

## 6-of-8 Legacy Domino Exit, Historic `alfars-risk::legacy` 100% Retirement & Quarantine Roadmap

### Disposition of All 8 Consumed Legacy Allowlists (`tools/policy.toml [architecture.legacy_quarantine]`)

| # | Baseline Consumed Allowlist (`b530f89`) | Baseline Role in `alfars-diag` | ADR-016 Action (Stage 1) | Workspace Domino Outcome |
|---|---|---|---|---|
| **1** | `alfars_risk::legacy::book_compat` | Dead `MeasurementInput::Risk(RiskAssessment)` (**0 callers anywhere**, sole workspace consumer!) | **Delete `MeasurementInput::Risk` + delete `crates/alfars-risk/src/legacy*` (`37` LOC) + retire allowlist** | **`alfars-risk` becomes the workspace's FIRST 100% legacy-free L2 crate!** (`1 → 0` crates) |
| **2** | `alfars_executor::legacy::matching` | Dead `MeasurementInput` variants | **Exited** (delete dead variants) | Shrunk (`3 → 2` crates: `alfars-lab`, `alfars-py`) |
| **3** | `alfars_book::legacy::neutral_qp` | `verify_opt_neutrality` wrapper | **Exited** (pure-slice `verify::OptNeutralityInput`, drop `alfars-book`) | Shrunk (`4 → 3` crates: `alfars`, `alfars-lab`, `alfars-py`) |
| **4** | `alfars_strat::legacy::factor_warehouse` | `strat.rs` benchmark comparison | **Exited** (pure-slice `verify::StratBenchmarkInput`, drop `alfars-strat`) | Shrunk (`4 → 3` crates: `alfars`, `alfars-lab`, `alfars-py`) |
| **5** | `alfars_expr::legacy::qcut` | `factor_evidence.rs` quantile labels | **Exited** (borrowed `QcutLabelsView<'_>`, drop `alfars-expr`) | Shrunk (`3 → 2` crates: `alfars-lab`, `alfars-py`) |
| **6** | `alfars_executor::legacy::research` | CR-068 screen & `compute_report` glue | **Exited** (`legacy::screen` owns CR-068 DTOs; `performance` owns KPIs) | Shrunk (`2 → 1` crate: `alfars-lab`) |
| **7** | `alfars_data::legacy::research` | `factor_evidence.rs` & CR-068 screen panel views | **Confined strictly to `legacy::{factor_evidence, screen}`** (`0` in core) | Cleanly quarantined until L3 `alfars-lab` refactor |
| **8** | `alfars_executor::legacy::serial_matrix` | `factor_evidence.rs` date-serial factor matrix | **Confined strictly to `legacy::factor_evidence`** (`0` in core) | Cleanly quarantined until L3 factor screening refactor |

### Workspace-Wide `statrs` Elimination (2 Production Lines → L0 `alfars-finmath`)

| Workspace Location (`b530f89`) | Baseline Usage | ADR-016 Action (Stage 1) |
|---|---|---|
| `crates/alfars-diag/src/factor_evidence.rs:1236` | `Normal::new(0.0, 1.0).expect(...).cdf(...)` | Replace with L0 `alfars_finmath::norm_cdf` (also eliminates `1` prod `.expect()`) |
| `crates/alfars-warehouse/src/diag.rs:7129` | `Normal::new(0.0, 1.0)...inverse_cdf(...)` | Replace with L0 `alfars_finmath::norm_inv_scalar` |
| `crates/alfars-lab/Cargo.toml:44` | Completely unused `statrs` dependency | Delete from `Cargo.toml` |
| Root `Cargo.toml` + `crates/alfars-{diag, warehouse}/Cargo.toml` | Workspace `statrs = "0.17"` declaration | Delete completely (**`0` `statrs` crates across the entire 21-crate workspace**) |

### Policy-Quarantined `alfars-diag::legacy/*` Boundary (`tools/policy.toml [architecture.legacy_quarantine]`)

| Legacy Submodule | Quarantined Responsibility | Allowlist & Policy Rules | Exit Direction |
|---|---|---|---|
| `alfars_diag::legacy::factor_evidence` | Date-serial factor-evidence evaluation harnessing `alfars-data` views & `alfars-executor::legacy::serial_matrix`, using borrowed `QcutLabelsView<'_>` (zero `alfars-expr`) | `allowlist = ["alfars-lab", "alfars-mine", "alfars-py", "alfars-warehouse"]`; zero root re-exports; zero `core → legacy`; `legacy_forbid_inherent_impls` on all core types; delegates all math to core `{stats, ic, multiple_testing}` | Retire when L3 `alfars-lab`/`warehouse`/`mine` callers move to core slice APIs |
| `alfars_diag::legacy::screen` | CR-068 `factor_test` and `ScreenSection` / `ScreenFreezeEvent` harness (zero `alfars_executor::legacy::research`) | `allowlist = ["alfars-lab", "alfars-py"]`; zero root re-exports; zero `core → legacy`; `legacy_forbid_inherent_impls` on all core types; delegates all math to core `{stats, performance}` | Retire when L3 factor screening migrates off CR-068 legacy screens |

## Cross-Workspace Ex-Post Absorption (`~2,000` Prod LOC, Replace-Don't-Append)

Seven fragmented pure ex-post analytics clusters (**`~2,000` prod LOC**) are absorbed vertically in Stage 2 (plus L0 `alfars-finmath` convergence for `acklam_norm_inv` and `statrs` normal CDF/ICDF), deleting every original duplicate in place:

| # | Absorbed Capability | Replaced Locations Across Workspace | Target Owner |
|---|---|---|---|
| **1** | **Backtest KPI summarizers & drawdown** (`~385` prod LOC) | `alfars-lab/src/t2_weights.rs` (`3` copy-pasted KPI loops), `alfars-lab/src/reports.rs::compute_drawdown`, `alfars-executor::legacy::research::compute_report` | `alfars-diag::performance` |
| **2** | **Quantile bucket assignment** (`~305` prod LOC, reserved in ADR-013) | `alfars-lab/src/t2_weights.rs` & quantile bucket helpers | `alfars-diag::quantile` (local 11-line FNV-1a/SplitMix64 `tie_break_hash`, zero `alfars-book` dep) |
| **3** | **Decile geometry, Patton-Timmermann MR stationary bootstrap, role classification & active excess** (`~470` prod LOC) | `alfars-lab/src/t2_weights.rs` (severs L2→L3 `alfars_mine::gp::xorshift64` leakage) | `alfars-diag::quantile` (local 6-line `xorshift64*`, zero `alfars-mine` dep) |
| **4** | **Streaming Rank IC, multi-horizon HAC t-stat & rank autocorrelation** (`~410` prod LOC) | `alfars-lab/src/t2_weights.rs` | `alfars-diag::ic` |
| **5** | **Multiple-testing consolidation** (`~175` prod LOC across `4` files: `4` duplicate BH/BY-FDRs, directional `normal_p_value`, `2` duplicate DSRs, `statistical_power`) | `alfars-lab`, `alfars-warehouse`, and duplicate internal copies in `alfars-diag` | `alfars-diag::multiple_testing` |
| **6** | **Return moments & distribution/correlation helpers** (`~260` prod LOC across `6` files) | `pipeline_runner.rs`, `alfars-py/src/lab_backtest.rs`, `factor_corr.rs`, `trial_ledger.rs`, `declarative_warehouse_diag.rs`, `strat_factor_benchmarks.rs`, `alfars-mine/src/panel.rs` | `alfars-diag::stats` |
| **7** | **Duplicate `acklam_norm_inv` & normal CDF/ICDF** (`~120` prod LOC + `2` `statrs` sites) | `alfars-lab/src/ml_bundle.rs`, `alfars-diag/src/multiple_testing.rs` (`79` LOC), `alfars-diag/src/factor_evidence.rs:1236`, `alfars-warehouse/src/diag.rs:7129` | L0 `alfars-finmath::{norm_cdf, norm_inv_scalar}` (`multiple_testing::inv_norm_cdf` delegates) |

### Explicitly Reserved vs. Rejected Scope

| Disposition | Items | Owning Crate / Follow-Up |
|---|---|---|
| **Reserved in L3 / L4 (Orchestration, Persistence & Presentation)** | `alfars-lab/src/factor_board.rs`; SVG/HTML `tearsheet.rs`; `reports.rs` table formatting; `trial_ledger.rs` persistence; `declarative_warehouse.rs` lifecycle; `local_mine_named_economics.rs`; `research_opt::build_opt_summary`; `factor_corr` orchestration | L3 `alfars-lab` & `alfars-warehouse` |
| **Explicitly Rejected (Wrong Layer / Domain)** | `alfars-mine` GPU similarity & GP search; `t2_weights` execution simulation loops; `ml_bundle::transform_cs_slice` ex-ante transforms; `alfars-warehouse` governance state machines | L3 `alfars-mine`, L2 `alfars-executor` (ADR-015), L2 `alfars-expr`/`alfars-strat`, L3 `alfars-warehouse` |

## Dependency Isolation, Disposition & Safety/Oracle/Python Lockdown (Implemented)

### Dependency Profile (Pre-ADR-016 Baseline vs. Implemented ADR-016)

| Dependency Group | Pre-ADR-016 Baseline (`b530f89`) | Implemented State (ADR-016 Stages 1–3 Complete) |
|---|---|---|
| **Dropped Sibling L2 Crates** | `alfars-risk`, `alfars-book`, `alfars-strat`, `alfars-expr` (`4` sibling L2 crates pulling `clarabel`/`amd`/`nalgebra`/`lightgbm3-sys`) | **All `4` removed** (`0` sibling L2 deps in core; `alfars-executor` strictly `legacy::factor_evidence` only) |
| **Eliminated Third-Party / Redundant Prod Deps** | `statrs = "0.17"` (`1` normal CDF line in `alfars-diag`, `1` normal ICDF line in `alfars-warehouse`, unused in `alfars-lab`), `sha2` | **Both removed** (`statrs` eliminated **workspace-wide** → L0 `alfars-finmath`; `sha2` → L0a `Sha256Sink`) |
| **Eliminated Dev Dependencies** | `alfars-data[test-support]`, `approx`, `proptest`, `tempfile` (`4` dev deps — unused or broken-test-only) | **All `4` removed (`0` dev dependencies)** |
| **L1 & Legacy Containment** | `alfars-data` and `alfars-executor` imported across root `lib.rs` & core modules | **Strictly confined to `legacy/*` only (`0` L1 deps, `0` sibling L2 deps, `0` `std::fs` in core 8-module DAG)** |
| **Final Dependency Count** | `14` prod / `4` dev deps (heaviest L2 crate) | **`8` prod deps** (`alfars-core`, `alfars-contracts`, `alfars-finmath`, `chrono`, `serde`, `serde_json`, plus legacy-only `alfars-data` & `alfars-executor`) / **`0` dev deps** |

### Module & Item Disposition Summary

| Category | Baseline Modules / Items (`b530f89`) | Target Action (ADR-016) |
|---|---|---|
| **Direct Delete (`~700+` LOC, `0` External Prod Callers)** | `11/14` `DiagEngine` methods (incl. `todo!("DEBT-046")` `portfolio_cmp`), `7/9` `MeasurementInput` variants (incl. `MeasurementInput::Risk`), `HypothesisLedger`, `39` dead DTOs, `4` dead root contract re-exports, `11` dead free fns (`bh_fdr`, `bonferroni`, `two_sample_ks`, etc.), broken `parquet`/`.data/tick`/`fdr_golden.json`/`Rscript` unit tests; plus **`crates/alfars-risk/src/legacy*`** (`37` LOC) | Delete directly in Stage 1 |
| **Quarantine (`legacy/*`)** | `factor_evidence.rs` (`QcutLabelsView<'_>`, zero `alfars-expr`) & CR-068 `screen` (`factor_test`, `ScreenSection`, `ScreenFreezeEvent`, zero `alfars_executor::legacy::research`) | Policy-guarded `alfars_diag::legacy::{factor_evidence, screen}` (`0` root re-exports, `0` core back-edges, `0` `mod.rs`, `0` `pub use *`, `legacy_forbid_inherent_impls` on all core types) |
| **Core 8-Module DAG + 7 Absorptions** | `error`, `stats`, `multiple_testing`, `performance`, `tearsheet_metrics`, `ic`, `quantile`, `verify` (absorbing `~2,000` prod LOC across `7` ex-post clusters) | Strictly acyclic zero-L1/zero-L2 Rust 2024 core DAG; `#![forbid(unsafe_code)]`; **11th** 7/7 `[strict_lint_ratchet]` crate (**100% L0 + L1 + L2 locked**) |

### Safety Ratchet, Offline CI, Independent Oracle, Python Surface & User Guide Lockdown (Implemented)

1. **`#![forbid(unsafe_code)]` & 11th 7/7 `[strict_lint_ratchet]` crate (100% of L0 + 100% of L2 + L1 `alfars-persistence` locked!)**: Retain `#![forbid(unsafe_code)]`; eliminate all `6` prod `.expect()`, `1` prod `todo!()`, `17` bare `#[allow(...)]`, and `2` `pub use *` globs; lock `crates/alfars-diag/src/lib.rs` into `tools/policy.toml [strict_lint_ratchet]` (**7/7 lints**, **`11/21`** locked workspace crates — completing **7/7 L2 crates**).
2. **Revived offline `--lib` & external contract suite in CI**: Fix all `7` `--lib` `E0433` compiler errors (`parquet::` at `lib.rs:3297–3370`), remove the private-disk `.data/tick/...`, missing `fdr_golden.json`, and external `Rscript` tests, add `crates/alfars-diag/tests/public_api_contract.rs`, and wire `--lib`, `--test public_api_contract`, and `--test multiple_testing_and_tearsheet` into `Makefile` & `.github/workflows/ci.yml`.
3. **Independent pure-NumPy/stdlib reference oracle (`diag_stats_oracle.py`)**: Deliver offline `py-alfars/tests/oracles/diag_stats_oracle.py` (pure NumPy + Python stdlib only, zero `scipy`/`statsmodels`/`pandas`/`alfars` runtime imports, verified under the `sys.meta_path` import blocker in CI) cross-checking **6 statistical families**: ranks/Pearson/Rank IC, Newey-West HAC & multi-horizon t-stats, BH/BY-FDR + DSR + PBO + power, return moments/drawdown/KPIs/tearsheet metrics, quantile bucketing/decile geometry/MR stationary bootstrap, and neutrality/benchmark verification.
4. **3-place synchronized Python diagnostics surface & bug fixes**: Sync `crates/alfars-py/src/lib.rs`, `py-alfars/alfars/__init__.py`, and `py-alfars/alfars/__init__.pyi` to expose **`alfars.evaluate_rank_ic`** and **`alfars.evaluate_multiple_testing`**, fix `BacktestResult.periodic_table` `.pyi` (`"Q"` → `"W"`), the `rf` `Mapping` key-iteration bug, validation on `periods_per_year`/`rolling_window`/`pbo`/`DiagConfig.inference_lag`, misplaced `FactorTestReport` `.pyi` docstrings, `__repr__` across `DiagConfig`/`FactorTestReport`/`StratBenchmarkComparison`/`QuantileReport`/`QuantileReportCollection`/`BacktestComparison`/views, and bare `#[allow]` in `reports.rs`/`trial_ledger.rs`, and wire offline `py-alfars/tests/test_diag_core.py` into CI.
5. **Dedicated user guide & 100% L2 documentation closeout**: Publish `docs/user-guide/diagnostics-and-tearsheet.md` and update all living architecture docs (`overview.md`, `modules/l2/README.md`, `modules/l2/alfars-diag.md`, `modules/l2/alfars-risk.md`, `verification-and-oracles.md`, `engineering-workflow.md`) for 100% L2 Route B completion.

## Completed Staged Implementation (Stages 1–3 Complete)

Full rationale and verified exit gates live in [ADR-016](../../../decisions/ADR-016-l2-pure-compute-ex-post-diagnostics-plane-decomposition.md#staged-vertical-implementation-stages-13--complete):

1. **Stage 1 (Complete)**: Deleted `~700+` LOC dead code + **100% deleted `crates/alfars-risk/src/legacy*`**; exited `6/8` legacy allowlists; dropped `alfars-risk`/`alfars-book`/`alfars-strat`/`alfars-expr`/workspace-wide `statrs`/`sha2`/`4` dev deps → **`8 prod / 0 dev` deps**; broke monolith into Stage-1 core (`error`, `stats`, `multiple_testing`, `tearsheet_metrics`, `verify`, `performance`, `ic`) + quarantined `legacy::{factor_evidence, screen}`; zeroed all safety/lint debt; fixed `--lib` compilation & disk/`Rscript` tests; locked **11th** 7/7 `[strict_lint_ratchet]` crate (**100% L0 + 100% L2 + L1 `alfars-persistence`**); wired `--lib` + `tests/public_api_contract.rs` into CI.
2. **Stage 2 (Complete)**: Vertically absorbed all `7` ex-post analytics clusters (`performance`, new `quantile.rs`, `ic`, `multiple_testing` BY/DSR/power, `stats` `pearson_corr_opt`/moments/quantiles, plus L0 `alfars-finmath` convergence for `ml_bundle::acklam_norm_inv` — **`-1,881` upstream prod LOC deleted**, `Replace-Don't-Append`) and locked all **`33`** core nominal types into `legacy_forbid_inherent_impls`.
3. **Stage 3 (Closeout — Complete)**: Exposed 3-place synced `alfars.evaluate_rank_ic` & `alfars.evaluate_multiple_testing`, repaired all audited Python diagnostic classes & `.pyi` bugs (incl. `periodic_table` `"W"`, `rf` `Mapping` date-alignment, validation, `__repr__` across all 11 classes/views, reasoned `#[allow]`), delivered offline pure-NumPy `diag_stats_oracle.py` (`1,780` LOC, 6 families) & `test_diag_core.py` (`481` LOC) wired into CI under the `sys.meta_path` optional-dep blocker, authored `docs/user-guide/diagnostics-and-tearsheet.md`, and closed out all living docs for **100% L2 Route B completion (`7/7` L2 crates)**.

## Architectural Invariants

- **Strict Acyclic 8-Module Zero-L1/Zero-L2 Core DAG & Rust 2024 Layout**: `error` & `stats` pure leaves; `multiple_testing` → `stats` (+ `alfars-finmath`); `{performance, quantile, verify}` → `{error, stats}`; `tearsheet_metrics` → `stats` (+ `chrono`); `ic` → `{error, stats, multiple_testing}`; zero `core → legacy/` back-edges; zero `alfars-data`, `alfars-executor`, sibling L2 crates, `statrs`, or `std::fs` in core; `0` `mod.rs`, `0` `pub use *`, `0` `#[path]`.
- **6-of-8 Legacy Domino Exit, 100% `alfars-risk::legacy` Retirement & Zero Workspace `statrs`**: `crates/alfars-risk/src/legacy*` and `"alfars_risk::legacy::book_compat"` deleted completely; `alfars-risk`, `alfars-book`, `alfars-strat`, `alfars-expr`, `sha2`, and all `4` dev deps dropped (`8 prod / 0 dev` deps); `statrs` eliminated across all 21 workspace crates in favor of L0 `alfars-finmath`.
- **One-Way Policy-Guarded `legacy/*` Quarantine**: `legacy::factor_evidence` (`QcutLabelsView<'_>`, zero `alfars-expr`) and `legacy::screen` (zero `alfars_executor::legacy::research`) guarded by `tools/policy.toml [architecture.legacy_quarantine]` and `legacy_forbid_inherent_impls` with zero crate-root re-exports.
- **Single Authoritative Owner of Ex-Post Diagnostics (Replace-Don't-Append)**: Sole owner of backtest KPIs/drawdown, tearsheet metrics, Rank IC/HAC/autocorrelation, BH/BY-FDR/DSR/PBO/power, quantile bucketing/decile geometry/MR stationary bootstrap, and pure neutrality/benchmark verification — zero duplicates in `alfars-lab`/`alfars-py`/`alfars-warehouse`/`alfars-mine`/`alfars-executor::legacy`, zero L2→L3 `xorshift64` leakage, and zero L3 rendering/persistence or ex-ante/mining logic in `alfars-diag`.
- **Panic-Safe `#![forbid(unsafe_code)]`, 11th 7/7 Strict Lint Ratchet, Offline CI, Pure-NumPy Oracle & User Guide**: Locked as **11th / 21** `[strict_lint_ratchet]` crate (**100% of L0 + 100% of L2 + L1 `alfars-persistence`**), zero prod `.unwrap()`/`.expect()`/`todo!()`/bare `#[allow]`/`pub use *`, zero disk/`Rscript` unit tests, offline `--lib` & `public_api_contract.rs` CI coverage, synchronized 3-place Python surface, pure-NumPy `diag_stats_oracle.py`, and `docs/user-guide/diagnostics-and-tearsheet.md`.
