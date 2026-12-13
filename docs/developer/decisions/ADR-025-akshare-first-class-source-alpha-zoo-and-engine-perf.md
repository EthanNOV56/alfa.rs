# ADR-025: First-Class Pure-Rust AkShare Source, Open-Source Alpha Zoo (450 Factors) & Wave 6A/6B Engine Performance

Status: Accepted / Implemented (D1–D3 Complete — live 300-stock CSI 300 E2E verified with `audit_truncation(..., tol=0.0)` `max_abs_diff = 0.0`, full `431/431` live & `450/450` synthetic zero-`alfars` oracle parity with `0` mask mismatches, and Wave 6A/6B Rust engine speedups `3.7x–89x` across expression evaluation, synthesis, covariance, Clarabel QP, and Hive writes; builds on [ADR-008](ADR-008-l1-data-plane-decomposition.md) and [ADR-024](ADR-024-workspace-zero-legacy-data-strict-lint-and-granularity.md))

## Problem

After [ADR-024](ADR-024-workspace-zero-legacy-data-strict-lint-and-granularity.md) finalized a 100% legacy-free, 100% strict-lint-ratcheted 21-crate workspace, three practical gaps remained for open-source quantitative research and realistic large-universe workloads:

1. **Zero-Token Public Market Data Onboarding**: Existing native lake ingestion targeted authenticated Tushare Pro lakes (`fetch-tushare`), while public AkShare examples wrote ad-hoc single Parquet files without a first-class L1 `SourceKind`, shared `FetchLock` Hive storage, or backward-adjusted (`hfq`) daily-bar parity across `DataSpec` and `from_config`.
2. **Canonical Open-Source Factor Benchmarks & Real-Data PIT Hardening**: `alfars-expr` lacked first-class canonical catalogs for standard open-source benchmarks (Microsoft Qlib Alpha158, WorldQuant Alpha101, Guotai Junan Alpha191) and exponential-decay moving averages (`ts_decay_exp` for Alpha191 `WMA`), as well as an independent zero-`alfars` reference oracle covering all 450 formulas on live suspended/IPO-containing A-share data. Testing all 431 live factors on the full 300-stock CSI 300 (`2023-01-03..2026-12-11`, containing 3 mid-period IPOs `001280.SZ`, `001391.SZ`, `600930.SH`) also exposed a subtle pre-IPO PIT leak in `alpha062` (`signal_max_abs_diff = 0.00303` under `audit_truncation(..., tol=0.0)`) and a related pre-IPO/suspension contamination path in `alpha092`.
3. **Empirically Measured Large-Universe Engine Bottlenecks**: Stage-by-stage profiling of the full 450-factor Alpha Zoo pipeline at `500 × 500`, `500 × 1,000`, and `500 × 2,000` (plus rolling Clarabel QP at `N = 50..500` and 955-partition Hive writes) exposed six concentrated hotspots:
   - `ts_corr(..., w=2)` (`alpha191_113` `750 ms`, `alpha045` `727 ms`) hitting 100% BigInt exact fallback (`|r| == 1.0`).
   - `sma` / `ema` unconditionally invoking dynamic-limb `exact_sma_step` BigInt on 100% of cells (`20.2%` of total 450-factor compute; 12 of the Top-25 slowest factors).
   - Independent per-factor DAG evaluation recomputing identical subtrees across 450 expressions (`ts_mean(volume, 20)` ~60×, `returns(close)` ~50×, `ts_delay(close, 1)` ~100×) with nested Rayon contention (`3.36x–4.33x` scaling on 16 cores).
   - Single-threaded `Option<f64>` + `MissingReason` blend synthesis in `alfars-strat` running **`4.2x–5.3x` slower than NumPy `nanmean`** (`1,103 ms` vs `262 ms` at `500 × 500, K=420`).
   - Single-threaded scalar Ledoit-Wolf/EWMA covariance (`59–99 ms` at `N=500`) + redundant $O(N^3)$ PSD projection + dense $N \times N$ Clarabel QP (`12.27 s` for 50 rebalances at `N=500`).
   - Serial per-partition `fsync` in `fetch-akshare` (`115 s` to write 955 daily partitions on NVMe ext4).

## Decision

Deliver three cohesive, independently oracle-verified capabilities while preserving all 21-crate architectural boundaries, `6/6` policy checks, `#![forbid(unsafe_code)]`, and zero-lookahead PIT invariants:

### D1. First-Class Pure-Rust AkShare Source (L1 `alfars-data`, L4 `alfars-cli`, Thin `alfars.akshare`)

- **Two-Plane Split Preserved**:
  - **L1 Read Side (`crates/alfars-data/src/storage/sources/akshare.rs`)**: Added `SourceKind::AkShare` (`kind = "akshare"`) supporting `stock | etf | index | calendar` tables over daily Hive Parquet partitions (`trade_date=YYYYMMDD/data.parquet`), reusing `storage::sources::tushare`'s shared non-blocking `FetchLock`, `O_NOFOLLOW` `fs_read`, and Hive pruning with zero new crate dependencies.
  - **L4 Write Side (`crates/alfars-cli/src/ingest/akshare/` + `bin/fetch_akshare.rs`)**: Added pure-Rust `fetch-akshare` CLI (6th CLI binary, `#![forbid(unsafe_code)]`, `24` total forbid roots in `tools/policy.toml`) fetching raw + backward-adjusted (`hfq`) daily bars into `.data/akshare` with `--preset small|etf`, `--symbols`, `--symbols-file`, `--write-config`, and exclusive `_fetch.lock` + `pending_run` swap fencing.
  - **Thin Python Helper (`py-alfars/alfars/akshare.py`)**: Thin `AkShareLake` facade returning declarative `al.DataSpec` (including optional `benchmark_index` via `DateAsofJoin`) verified bit-for-bit (`max_diff = 0.0`) against `AlfarsLab.from_config(...)` for both `adjusted=False` and `adjusted=True`.

### D2. Pure-Rust Alpha158 / Alpha101 / Alpha191 Catalogs (450 Factors), `ts_decay_exp`, Zero-`alfars` Oracle & Pre-IPO `lt3` PIT Fix

- **Canonical Rust & Python Catalogs**: Added `crates/alfars-expr/src/catalog/{alpha158, alpha101, alpha191}.rs` (`158` Qlib Alpha158 + `101` WorldQuant Alpha101 [`82` PV + `19` industry/cap] + `191` Guotai Junan Alpha191 [`186` PV + `5` benchmark] = **`450` factors**), mirrored string-for-string in `py-alfars/alfars/alpha_zoo.py` and gated by AST/string-sync CI tests in `py-alfars/tests/test_alpha_zoo_parity.py`.
- **`ts_decay_exp(x, w, decay[, min_samples])` & Univariate `min_samples`**: Added causal exponential-decay rolling average (`decay^k` weights for Alpha191 `WMA`) and univariate `min_samples` support for `ts_rsquare` / `ts_resi`.
- **Independent Zero-`alfars` Parity Oracle**: Added `py-alfars/tests/oracles/alpha_zoo_oracle.py` (AST-verified zero `alfars` imports, exact `math.fsum` / 120-digit `Decimal` rolling moments, independent Clarabel QP + T+1 NAV oracle), verified to **`0` NaN-mask mismatches and `0` value failures** on both live `.data/akshare` (`431/431` factors) and synthetic (`450/450` factors).
- **Real-Data Pre-IPO PIT Fix (`alpha062` & `alpha092`)**:
  - Live 300-stock CSI 300 `audit_truncation(..., tol=0.0)` caught `alpha062` leaking future IPO cardinality (`signal_max_abs_diff = 0.00303`) because 2-valued `<` maps pre-IPO `NaN`s to finite `0.0` right before outer `cs_rank_pct(...)`, inflating the cross-sectional denominator for already-listed stocks. Similarly, `alpha092` used 2-valued `<` inside `ts_decay_linear(..., 14)`, turning pre-IPO/suspended `NaN` bars into `0.0`.
  - Replaced both inner 2-valued comparisons with 3-valued **`lt3(...)`** (emitting `NaN` whenever either operand is non-finite) across `crates/alfars-expr/src/catalog/alpha101.rs`, `py-alfars/alfars/alpha_zoo.py`, and `alpha_zoo_oracle.py` (`lt3`/`le3`/`gt3`/`ge3`/`eq3`/`ne3`), plus an offline mid-period synthetic IPO regression test certifying `audit_truncation(..., tol=0.0)` `max_abs_diff == 0.0` across all 450 factors.

### D3. Measured Wave 6A & Wave 6B Rust Engine Optimizations (Exact-Semantics-Preserving)

- **Wave 6A — Expression Kernels, Cross-Factor CSE DAG & Parallel Synthesis (`alfars-expr`, `alfars-strat`, `alfars-lab`, `alfars-py`)**:
  1. **Certified 106-bit DD & Dekker Kernels**: Added $O(1)$ exact `c_u == 2` branch & on-demand DD re-anchoring in `ts_corr`, zero-alloc Dekker `two_prod`/`two_sqr` (eliminating software `libm::fma`), zero-sum `nz_count` fast path in `ts_sum`/`ts_decay_linear`, row-major certified DD `panel_ts_sma` (`sma`/`ema`/`ts_ema_var`), row-parallel certified DD `panel_cs_zscore`, row-major $O(1)$-sliding 1-regressor `ts_regresi`/`ts_regbeta`, $O(1)$-sliding `ts_cond_*`, and column-blocked `ts_rank`/`ts_product`.
  2. **Cross-Factor Structural CSE DAG (`crates/alfars-expr/src/eval/batch_cse.rs`)**: Compiles a batch of expressions into a single deduplicated multi-root DAG sharing identical subtrees across all 450 factors, with single `entry_hygiene`, zero-copy `ScalarArg::Const`/`Borrowed`, and nested-Rayon suppression inside `ResearchPool`.
  3. **Parallel Contiguous Blend Synthesis (`crates/alfars-strat/src/synthesis.rs`)**: Replaced single-threaded `Option<f64>` + repeated `MissingReason` scans with Rayon date-parallel unit-stride contiguous `f64` blending, reused rank scratch, zero-copy `Arc<FactorValueRecord>` handoff in `alfars-py`, and $O(K)$ `HashSet` deduplication in `alfars-lab`.
- **Wave 6B — Blocked/SPD Covariance, Exact Low-Rank Clarabel QP & Parallel Hive Writer (`alfars-risk`, `alfars-book`, `alfars-lab`, `alfars-cli`)**:
  1. **Blocked/SPD & Low-Rank Covariance (`alfars-risk`)**: Added complete-case 4-row-blocked Rayon SYRK for `ledoit_wolf_pairwise_psd`, `ewma_covariance_pairwise_psd`, and `sample_covariance_complete_case`; $O(T^2 N)$ trace-identity shrinkage & `LowRankCovariance` factorization $\Sigma = \operatorname{diag}(d) + B^\top B$; analytic SPD bypass for `project_psd_in_place` + $O(T^3)$ thin-SVD PSD projection & $O(N^3/6)$ Cholesky PSD verification in `spectral.rs`.
  2. **Exact Low-Rank Clarabel QP (`alfars-book` + `alfars-lab`)**: Added `ResearchQpCovariance::LowRank` introducing auxiliary variable $y = B w \in \mathbb{R}^K$ ($K \le T \ll N$) so Clarabel's quadratic cost $P$ stays strictly diagonal and QDLDL KKT factorization drops from $O(N^3)$ to $O(N K^2)$ across `LongOnly`, `MarketNeutral`, `Signed`, and `active_risk` (verified $\max |w_{\text{lowrank}} - w_{\text{dense}}| \le 10^{-7}$), plus sorted-column `build_csc` and Rayon parallelization across independent (`turnover_l1 == 0`) rebalance dates in `alfars-lab`.
  3. **Parallel `fetch-akshare` Hive Writer (`alfars-cli`)**: Replaced serial per-day `fsync` with an 8-worker bounded Rayon parallel partition encoder (`O_EXCL` + `temp_file.sync_all()` + atomic rename) and a single coalesced parent table-directory `fsync` under exclusive `_fetch.lock` + `pending_run`.

## Alternatives Rejected

- **Keeping 2-valued `<` in `alpha062` / `alpha092` and masking only at final factor output**: Masks pre-IPO columns only *after* inner `cs_rank_pct` / `ts_decay_linear` has already polluted surviving stocks' ranks and post-IPO decay windows; fails live 300-stock CSI 300 `audit_truncation(..., tol=0.0)`.
- **Replacing exact/DD numerical fallbacks with fast naive `f64` arithmetic**: Violates bit-exact tick-equality semantics (e.g., `alpha045` / `alpha191_113` on real ICBC `601398.SH` flat-close ties where naive `f64` summation produces 117 spurious `-1.0` correlations). Keeping certified 106-bit DD with automatic exact fallback delivers `10x–54x` kernel speedups with `0` mask mismatches against 120-digit `Decimal`/`fsum` oracles.
- **Dense approximate or heuristic covariance truncation for Clarabel QP**: Would alter optimal portfolio weights. Introducing auxiliary $y = B w$ solves the **mathematically identical** convex QP with diagonal $P$ (`max |w_lowrank - w_dense| <= 1e-7`) while dropping $N=500$ 50-rebalance latency by `11.5x` (`112x` when parallelized).
- **Skipping `fsync` entirely in `fetch-akshare`**: Breaks crash durability on power loss. Per-file `temp_file.sync_all()` in parallel workers + atomic rename + single coalesced table-directory `fsync` under `_fetch.lock` preserves crash atomicity while achieving `59.6x` speedup (`115.0 s -> 1.93 s`).

## Consequences

### Verified Wave 6A & Wave 6B Benchmarks (BEFORE vs. AFTER, 16-Core Linux Release Wheel)

#### 1. Full 450-Factor Alpha Zoo Evaluation (`eval_many_raw`) & Composite Synthesis (`lab.strat.preview`)

| Config (`T × N`, `K`) | Stage | BEFORE | AFTER (Wave 6A) | Speedup | Notes |
|---|---|---:|---:|---:|---|
| **`500 × 500` (`K=450`)** | `eval_many_raw` (16c) | `5,981.9 ms` | **`1,609.0 ms`** | **`3.72x`** | `69.9 Mcells/s` (`Alpha158` `6.62x` vs Pandas) |
| **`500 × 1,000` (`K=450`)** | `eval_many_raw` (16c) | `12,590.9 ms` | **`3,145.1 ms`** | **`4.00x`** | `71.5 Mcells/s` (`eval_many` `4.99x` clean-mem) |
| **`500 × 2,000` (`K=450`)** | `eval_many_raw` (16c) | `25,349.0 ms` | **`5,623.8 ms`** | **`4.51x`** | `80.0 Mcells/s` (`Alpha158` `151.3 Mcells/s`) |
| **`500 × 500` (`K=420`)** | Equal-Weight Synthesis | `1,102.9 ms` | **`61.1–99.8 ms`** | **`11.1x–18.1x`** | `2.60x` faster than NumPy (was `0.24x`) |
| **`500 × 1,000` (`K=420`)** | Equal-Weight Synthesis | `2,215.1 ms` | **`171.8 ms`** | **`12.9x`** | `4.45x` faster than NumPy (was `0.74x`) |
| **`500 × 1,000` (`K=420`)** | Rank-Average Synthesis | `5,355.8 ms` | **`437.1 ms`** | **`12.3x`** | **`24.26x`** faster than SciPy `rankdata` |
| **Isolated Kernels (`500 × 500`)** | `ts_regresi` / `cs_zscore` / `sma` | `380 / 146 / 70 ms` | **`31 / 12 / 7.6 ms`** | **`12.1x / 12.4x / 9.2x`** | Net compute `14x / 20–54x / 23x`; `alpha191_122` `40.5x` |

#### 2. Covariance Estimation (`alfars-risk`), Low-Rank Clarabel QP (`alfars-book`, 50 Rebs, `T_cov=60`) & Hive Writer (`alfars-cli`)

| Universe (`N`) | BEFORE `cov_lw` (1d) | AFTER `cov_lw` (1d) | Speedup | BEFORE `cov_ewma` (1d) | AFTER `cov_ewma` (1d) | Speedup | BEFORE `QP_LW` (50 reb) | AFTER `QP_LW` (`to=0.002`) | Speedup | AFTER `QP_LW` (`to=0.0` par) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`50`** | `0.38 ms` | **`0.018 ms`** | **`21.1x`** | `0.21 ms` | **`0.022 ms`** | **`9.5x`** | `56.1 ms` | **`38.1 ms`** | **`1.47x`** | — |
| **`100`** | `1.40 ms` | **`0.060 ms`** | **`23.3x`** | `1.01 ms` | **`0.248 ms`** | **`4.07x`** | `225.4 ms` | **`155.2 ms`** | **`1.45x`** | — |
| **`300`** | `16.97 ms` | **`0.395 ms`** | **`43.0x`** | `19.80 ms` | **`0.598 ms`** | **`33.1x`** | `3,282.4 ms` | **`584.7 ms`** | **`5.61x`** | **`56.2 ms`** (`58.4x`) |
| **`500`** | `59.35 ms` | **`1.179 ms`** | **`50.3x`** | `99.23 ms` | **`1.119 ms`** | **`88.7x`** | `12,274.4 ms` | **`1,066.1 ms`** | **`11.51x`** | **`109.5 ms`** (`112.1x`) |
| **`1,000`** | — | **`2.92 ms`** | — | — | **`3.08 ms`** | — | — | **`2,615.7 ms`** (`52.3 ms/reb`) | — | **`266.5 ms`** (`5.3 ms/reb`) |

- **Pure-Rust `fetch-akshare` Hive Writer (`955` daily partitions × `30` symbols on NVMe ext4)**: `115.0 s` → **`1.931 s`** (**`59.6x`** speedup).

#### 3. Live 300-Stock CSI 300 End-to-End Verification (`[LIVE PUBLIC AKSHARE DATA]`, `.data/akshare_csi300`)

Measured on real CSI 300 daily bars (`T = 955` trading days × `N = 300` constituents = `286,500` cells, `2023-01-03 .. 2026-12-11`, `2,333` suspended/pre-IPO stock-days including `3` mid-period IPOs `001280.SZ`, `001391.SZ`, `600930.SH` + `000300.SH` benchmark):

- **Panel Load & Config Parity**: `306.5 ms`; `from_data_spec` vs `from_config` `max_diff = 0.0e+00` (`adjusted=False` & `True`).
- **All `431/431` Live Factors (`eval_many_raw`)**: **`1,531.8 ms`** (`1.53 s`, `80.6 Mcells/s`, `failed = 0`).
- **End-to-End `401`-Unique-Factor Pipelines + `audit_truncation(dates=['2024-04-29', '2025-08-19'], tol=0.0)`**:
  - `equal_weight` + Clarabel QP (`reg_l2=0.05`) + T+2 NAV: **`4,283.9 ms`** (`Sharpe=-0.109`, `CAGR=-7.69%`, `MaxDD=-47.79%`, `Turnover=0.2913`, `FinalNAV=738,506.67`) — **`audit_truncation`: PASS (`max_abs_diff = 0.0`)**.
  - `rank_average` + Clarabel QP (`reg_l2=0.05`) + T+2 NAV: **`6,752.9 ms`** (`Sharpe=+1.046`, `CAGR=+34.94%`, `MaxDD=-46.91%`, `Turnover=0.3207`, `FinalNAV=3,109,255.48`) — **`audit_truncation`: PASS (`max_abs_diff = 0.0`)**.
  - `rank_average` + Rolling Ledoit-Wolf QP (`cov_lookback=60`, `reb=5`, `turnover_l1=0.002`) + T+2 NAV: **`14,253.5 ms`** (`10,484.2 ms` isolated QP across ~191 rebalances [`54.89 ms/reb`]; `9,274.3 ms` at `turnover_l1=0.0`; note `170/179` live 60-day windows contain ≥1 suspended/newly-listed constituent, cleanly invoking exact pairwise-missing Ledoit-Wolf fallback while `9/179` complete windows take the low-rank fast path; `Sharpe=+1.005`, `CAGR=+33.27%`, `MaxDD=-46.82%`, `Turnover=0.3215`, `FinalNAV=2,899,212.78`) — **`audit_truncation`: PASS (`max_abs_diff = 0.0`)**.
- **Oracle Parity & Policy Gates**: Full `--verify-oracle` passes with **`0` mask mismatches and `0` value failures** on both live `.data/akshare` (`431/431` in `180.9 ms`) and synthetic (`450/450` in `53.5 ms`); `examples/03_akshare_alpha_zoo_e2e.py --synthetic` wired into `make demo`; `tools/check_policy.py` **`PASS (6/6)`**, `24` forbid roots, `34` offline CI Python suites.

### Future Extensions (Not Implemented)

- **Low-Rank Covariance Under Sparse Missingness**: Extending `LowRankCovariance` beyond complete-case windows (e.g., via complete-subset low-rank + sparse pairwise correction) would bring the `5.6x–11.5x` low-rank QP speedup to live universes with isolated intra-window suspensions (`170/179` CSI 300 dates above).
