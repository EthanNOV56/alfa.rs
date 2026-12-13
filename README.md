<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-horizontal-dark.svg"/>
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-horizontal-light.svg"/>
    <img src="assets/logo-horizontal-light.svg" alt="alfa.rs" width="380"/>
  </picture>
  <h3>From Epsilon to Alpha</h3>
  <p>
    <em><strong>I</strong>nformed by data · <strong>E</strong>videnced by research · <strong>E</strong>ngineered with AI · <strong>E</strong>xecuted in Rust.</em>
  </p>
</div>

<div align="center">
  <a href="https://github.com/EthanNOV56/alfa.rs/actions/workflows/ci.yml">
    <img src="https://github.com/EthanNOV56/alfa.rs/actions/workflows/ci.yml/badge.svg" alt="CI"/>
  </a>
  <a href="https://pypi.org/project/alfars/">
    <img src="https://img.shields.io/pypi/v/alfars.svg?include_prereleases" alt="PyPI Latest Release"/>
  </a>
  <a href="https://pypi.org/project/alfars/">
    <img src="https://img.shields.io/pypi/pyversions/alfars.svg" alt="Python versions"/>
  </a>
  <a href="https://github.com/EthanNOV56/alfa.rs/releases">
    <img src="https://img.shields.io/github/v/release/EthanNOV56/alfa.rs?include_prereleases&amp;label=release" alt="GitHub Release"/>
  </a>
  <a href="https://www.rust-lang.org/">
    <img src="https://img.shields.io/badge/rust-edition%202024-orange.svg" alt="Rust Edition 2024"/>
  </a>
  <a href="#license">
    <img src="https://img.shields.io/badge/License-AGPL%20v3-blue.svg" alt="License: AGPL-3.0-only"/>
  </a>
</div>

<p align="center">
  <b>Packages</b>:
  <a href="https://pypi.org/project/alfars/">PyPI</a> ·
  <a href="https://github.com/EthanNOV56/alfa.rs/releases">Releases</a>
  |
  <b>Docs</b>:
  <a href="docs/developer/architecture/overview.md">Architecture</a> ·
  <a href="docs/user-guide/pit-and-causality.md">PIT &amp; Causality</a> ·
  <a href="docs/user-guide/expression-engine.md">Expressions</a> ·
  <a href="docs/user-guide/alpha-modeling.md">Alpha Modeling</a> ·
  <a href="docs/user-guide/optimization-and-risk.md">Optimization</a> ·
  <a href="docs/user-guide/execution-and-backtest.md">Execution</a> ·
  <a href="docs/user-guide/diagnostics-and-tearsheet.md">Diagnostics</a>
  |
  <b>Verification</b>:
  <a href="py-alfars/tests/oracles/README.md">Oracles</a> ·
  <a href="py-alfars/benches/README.md">Benchmarks</a>
  |
  <b>Workflow</b>:
  <a href="AGENTS.md">AGENTS.md</a> ·
  <a href="docs/developer/architecture/engineering-workflow.md">Roadmap</a>
</p>

## alfa.rs: Point-in-Time Quantitative Engine in Rust

`alfa.rs` is a quantitative research, portfolio optimization, and backtesting engine written in Rust with thin `PyO3` Python bindings. Write declarative factor expressions, optimization specs, and execution rules once in Python — they compile and execute through the same Rust core, eliminating backtest-to-research drift. Key features are:

- **PIT-by-construction**: backward `AsofJoin`, disclosure-date `FundamentalAsofJoin`, typed `MissingReason` masks, durable session `cutoff`, and mechanical `audit_truncation(..., tol=0.0)`
- **Expression compiler & Alpha Zoo**: checked AST → DAG parser with cross-factor structural CSE (`batch_cse`), warmup inference, 106-bit DD / 35-limb exact IEEE-754 summation, O(1)-amortized rolling & cross-sectional kernels, plus built-in pure-Rust **Alpha158 / Alpha101 / Alpha191** catalogs (**450 factors**, `alfars.alpha_zoo`)
- **Convex optimization & book construction**: blocked/SPD & low-rank Ledoit-Wolf and EWMA covariance, dynamic-$K$ WLS style neutralization, lightweight Top-$K$/rank heuristics, exact dual-bisection KKT solver (`alfars.solve_kkt`), Spinu Newton / CCD ERC risk budgeting, and native Clarabel linearly constrained convex QP (`ZeroConeT` + `NonnegativeConeT` only, incl. exact low-rank $O(NK^2)$ factorization) with L1 turnover epigraph and hysteresis
- **Multi-book portfolio planning & realistic execution**: market-agnostic multi-sleeve blending (`alfars.blend_sleeves`), stateless MTM / deadzone / lot-rounding rebalance planning (`alfars.plan_portfolio_rebalance`), stateless T+1 matrix NAV (`alfars.evaluate_t1_nav`) and compounding NAV backtesting (`alfars.simulate_nav_backtest`: board lots, `greedy_topup`, `sqrt_impact`, brokerage-only `min_commission`, price-limit lockup, suspension freeze, sided fees), pure intraday snapshot & FIFO MBO LOB replay, plus optional CUDA matrix screening (`--features gpu` in `alfars-executor`)
- **Ex-post diagnostics & multiple-testing governance**: stateless cross-sectional Spearman Rank IC & Newey-West/Bartlett HAC (`alfars.evaluate_rank_ic`), NaN-safe BH/BY step-up FDR, Deflated Sharpe Ratio (DSR), and CSCV Probability of Backtest Overfitting (`alfars.evaluate_multiple_testing`), quantile bucketing & Patton-Timmermann MR stationary bootstrap, and institutional PM tearsheets with strictly causal expanding-quantile volatility regimes (`BacktestResult.tearsheet()`)
- **Oracle-verified**: cross-checked against independent pure-Python mathematical reference oracles (`py-alfars/tests/oracles/`, incl. 450-factor exact `Decimal`/`fsum` parity) and automated workspace policy guards (`tools/check_policy.py`)
- **Zero-token market data & Arrow/NumPy interop**: first-class pure-Rust AkShare Hive lake (`fetch-akshare` CLI & `alfars.akshare`), plus zero-friction ingestion from Parquet, Pandas, Polars, and PyArrow

## alfa.rs in action

### Factor research

Declare a Point-in-Time data source (generate the offline synthetic fixture first with `uv run --project py-alfars --no-sync python examples/fetch_public_etfs.py --synthetic`), enforce a research epoch `cutoff`, evaluate classic factor expressions in Rust, and run cross-sectional quantile diagnostics:

```python
import alfars as al

lab = al.AlfarsLab.from_data_spec(
    al.DataSpec(primary=al.TableSource("examples/.sample_data/synthetic_daily.parquet")),
    cutoff="2024-05-20",
    data_range=("2023-01-03", "2024-05-20"),
)

run = lab.run_pipeline(
    al.Pipeline(
        factors={
            "mom_20d": "cs_zscore(ts_delta(close, 20) / ts_delay(close, 20))",
            "low_vol_20d": "cs_zscore(-ts_std(ts_delta(close, 1) / ts_delay(close, 1), 20))",
            "pv_corr_10d": "cs_zscore(-ts_corr(close, volume, 10))",
        }
    )
)

print(lab.backtest_quantiles_many(run.factors, groups=5).summary_table())
```

### Linearly constrained convex QP optimization & T+1 backtest

Compose expressions, signal blending, Clarabel QP optimization, T+1 account execution, and a mechanical zero-lookahead proof in a single declarative `Pipeline`:

```python
pipe = al.Pipeline(
    name="mom_lowvol_rotation",
    factors={
        "mom_20d": "cs_zscore(ts_delta(close, 20) / ts_delay(close, 20))",
        "low_vol_20d": "cs_zscore(-ts_std(ts_delta(close, 1) / ts_delay(close, 1), 20))",
    },
    blend=al.BlendSpec(method="rank_average", weights={"mom_20d": 0.6, "low_vol_20d": 0.4}),
    optimizer=al.BookSpec(
        solver="qp",
        mode="long_only",
        max_weight=0.35,
        rebalance_every=5,
        turnover_l1=0.002,
        regularization_l2=0.05,
    ),
    execution=al.ExecutionSpec(
        tier="t2",
        sizing="nav",
        execution="open",
        fee=0.0005,
        slippage=0.0002,
        booksize=1_000_000.0,
        tradable=True,
    ),
)

run = lab.run_pipeline(pipe)
audit = lab.audit_truncation(pipe, trunc_dates=["2023-09-12"], tol=0.0)
assert audit.passed and audit.max_abs_diff == 0.0
```

### Independent math oracle gates

Core expressions and financial algorithms are gated against independent pure-Python reference implementations (`py-alfars/tests/oracles/`, zero `alfars` imports) enforcing exact finite/NaN mask parity, `lag_sessions == 1` causality shift, and tight IEEE-754 tolerances (`abs_tol = 1e-13` for classic factors):

```sh
uv run --project py-alfars --no-sync pytest py-alfars/tests/test_human_oracles.py -q
```

## Performance

Measured locally on **Intel Core Ultra 9 285H** (16 CPUs, Linux x86_64, Python 3.14, `--release`) against `pandas 3.0`, pure `numpy 2.5`, `polars 1.43` (native Rust `LazyFrame`, zero Python UDFs), `scipy 1.17`, `scikit-learn 1.9` (pinned to 1 BLAS/OpenMP thread via `threadpoolctl` to avoid small-`T` OpenBLAS oversubscription), and `clarabel 0.11` using deterministic synthetic panels (`py-alfars/benches/bench_alpha_zoo_pipeline.py`, `py-alfars/benches/bench_python_vs_rust.py`, and `cargo bench -p alfars --bench executor_matrix_screen`):

### Expression Engine: 4-Way Comparison (Pandas · Pure NumPy · Polars · `alfa.rs`)

| Workload (Synthetic Panels, In-Memory) | Scale | Pandas | Pure NumPy | Polars (Rust) | `alfa.rs` | Speedup (`vs Pandas / NumPy / Polars`) |
|---|---|---:|---:|---:|---:|---|
| **Alpha158** (158 pure time-series factors) | 500 × 500 (250k cells) | 2,104.7 ms | 1,657.7 ms | 290.3 ms | **350.6 ms** | **6.00x** / **4.73x** / 0.83x *(E2E w/ Parquet: 501 ms vs Pandas 2,457 ms = 4.90x)* |
| **Alpha158** (158 pure time-series factors) | 500 × 1,000 (500k cells) | 4,065.3 ms | 3,108.4 ms | 588.1 ms | **782.2 ms** | **5.20x** / **3.97x** / 0.75x *(E2E w/ Parquet: 1,073 ms vs Pandas 4,727 ms = 4.40x)* |
| **10 Nested TS+CS Factors** (Alpha101-style) | 500 × 500 (250k cells) | 396.8 ms | 241.2 ms | 124.6 ms | **92.5 ms** | **4.29x** / **2.61x** / **1.35x** |
| **10 Nested TS+CS Factors** (Alpha101-style) | 500 × 1,000 (500k cells) | 861.2 ms | 521.0 ms | 281.2 ms | **147.3 ms** | **5.85x** / **3.54x** / **1.91x** |
| **Full 450-Factor Alpha Zoo** (158+101+191) | 500 × 500 / 500 × 1,000 | — | — | — | **1.65 s** / **3.53 s** | `68.1` / `63.8 Mcells/s` *(Live 300-stock CSI 300, 955 × 300, 431f: **1.53 s**, `80.6 Mcells/s`)* |

> **Why Polars leads on pure time-series Alpha158 while `alfa.rs` leads on nested TS+CS factors**: Polars runs single-axis per-instrument rolling windows natively in Rust using standard IEEE `f64` without cross-sectional alignment or 106-bit DD/exact tie handling. Once expressions interleave time-series and cross-sectional ranks/z-scores (`Alpha101`-style), `alfa.rs`'s dense `(T, N)` panel layout eliminates repeated `over("trade_date") ↔ over("ts_code")` hash-shuffling (**1.35x–1.91x** faster than staged Polars) while maintaining `0` NaN-mask mismatches against 120-digit `Decimal` oracles.

### Synthesis, Covariance, Convex QP, Execution & Causality Audit

| Stage | Scale | Python Baseline | `alfa.rs` | Speedup | Notes |
|---|---|---:|---:|---:|---|
| **Equal-Weight Synthesis** (`K=420`) | 500 × 1,000 | 692.3 ms (`np.nanmean`) | **150.5 ms** | **4.60x** | `500 × 500`: `192.0 ms → 82.2 ms` (`2.34x`) |
| **Rank-Average Synthesis** (`K=420`) | 500 × 1,000 | 10,653.5 ms (`scipy.stats.rankdata`) | **604.1 ms** | **17.64x** | `500 × 500`: `4,918.0 ms → 302.5 ms` (`16.26x`) |
| **Ledoit-Wolf Covariance** (`T=60`, 1 day) | `N=500` / `N=1,000` | 31.1 ms / 246.2 ms (`sklearn`, 1 thr) | **0.95 ms** / **3.44 ms** | **32.8x** / **71.6x** | `N=300`: `7.89 ms → 0.42 ms` (`18.7x`); `N=100`: `13.7x` |
| **Rolling LW + Clarabel QP** (`T_cov=60`, 50 rebs, `to=0.002`) | `N=300` / `N=500` | ~3,506 ms / ~13,764 ms (`sklearn` + dense `clarabel`) | **573.7 ms** / **1,053.6 ms** | **6.1x** / **13.1x** | Exact low-rank $O(NK^2)$ ($\max\|w_{\text{lr}} - w_{\text{dense}}\| \le 10^{-7}$); `to=0` parallel: **63.6 ms** (`55.1x`) / **114.6 ms** (`120.1x`); `N=1,000`: **2.61 s** |
| **T+1 / T+2 Backtest & Matrix Screen** | 500 × 1,000 / 10M cells | 89.8–175.5 ms (NumPy 10M screen) | **5.2 ms** (`t1`) · **12.6 ms** (`t2`) · **51.2 ms** (10M) | **1.8x–3.4x** | 10M-cell Criterion kernel w/ 1% suspension freeze (`121.5–170.6 ms` for rejected SIMD rewrite) |
| **End-to-End Allocation + `audit_truncation`** | 50 × 250 (2f → QP → T+1) | — | **30.3 ms** / **27.7 ms** | — | `max_abs_diff = 0.0e+00`; 4-factor cold E2E (`500 × 500`): **108.4 ms** vs Pandas `118.8 ms` (`1.10x`) |

See [`py-alfars/benches/README.md`](py-alfars/benches/README.md) and [ADR-025](docs/developer/decisions/ADR-025-akshare-first-class-source-alpha-zoo-and-engine-perf.md) to reproduce all benchmarks locally.

## Architecture

`alfa.rs` is structured as a pure virtual **21-crate Cargo workspace** (`crates/*`, `L0` → `L4`) paired with a dedicated `py-alfars/` Python subproject (completed end-to-end across [ADR-005](docs/developer/decisions/ADR-005-virtual-workspace-and-py-alfars-layout.md) through [ADR-025](docs/developer/decisions/ADR-025-akshare-first-class-source-alpha-zoo-and-engine-perf.md)): **21/21 crates 100% permanently legacy-free**, **21/21 crates locked under `[strict_lint_ratchet]`**, **6/6 automated policy gates** (`tools/check_policy.py`), and heavy dependencies (`lightgbm3`, `clarabel`, `amd`, `pyo3`, `axum`, `cudarc`) isolated to their single owning crate.

<details>
<summary><b>Workspace DAG &amp; repository layout</b></summary>

```mermaid
flowchart TB
    L4["L4 Surfaces<br/>alfars · alfars-py (PyO3 0.30 / abi3) · alfars-server (Axum) · alfars-cli (fetch-tushare / fetch-akshare)"]
    L3["L3 Vertical Workflows & Governance<br/>alfars-lab (AlfarsLab · Epoch Guard · PipelineRunner) · alfars-warehouse (Passive Registry) · alfars-distributed · alfars-audit · alfars-mine (GP & LLM)"]
    L2A["L2 Compute & Analytics (Zero Audit Deps)<br/>alfars-expr (CSE DAG · Exact Kernels · 450-Factor Alpha Zoo) · alfars-strat (Zero-L1 Linear WF · Online Experts · Synthesis · LightGBM) · alfars-diag (Pure L0 Sink: Rank IC/HAC · FDR/DSR/PBO · Tearsheet)"]
    L2B["L2 Allocation & Execution (Zero L1 & Zero Audit Deps)<br/>alfars-risk (Blocked/SPD & Low-Rank LW/EWMA · Spectral · Styles) → alfars-book (KKT · Exact Low-Rank Clarabel QP · ERC) → alfars-portfolio (Blend · MTM · Deadzone · Rounding) → alfars-executor (T1 · NAV · Intraday LOB · Optional GPU)"]
    L1["L1 Physical IO & Data (2 Independent Siblings)<br/>alfars-data (Native Arrow/Parquet 60.2 · AkShare/Tushare/ClickHouse · PIT) · alfars-persistence (OS Atomic FS · Exclusive LZ4 · CAS Sweep · WAL)"]
    L0["L0 Foundation (3 Strict Crates · Zero Heavy Deps)<br/>alfars-core (Calendars · Codec · IDs · Provenance) · alfars-contracts (Domain DTOs & Views) · alfars-finmath (Scalar Pricing · Exclusive libm)"]

    L4 --> L3
    L3 --> L2A
    L3 --> L2B
    L2A --> L1
    L2B --> L1
    L1 --> L0
```

| Path | Responsibility |
|---|---|
| `crates/` | Pure virtual 21-crate Rust workspace (`L0`–`L4`), including `crates/alfars` facade & 6 Criterion benches |
| `py-alfars/` | Python package (`alfars/`, `.pyi` stubs, `alpha_zoo`, `akshare`), 34 offline pytest suites, independent math oracles (`tests/oracles/`), 4-way Python benchmarks |
| `examples/` | End-to-end public demos (live AkShare ETFs / 431-factor CSI 300 Alpha Zoo or `--synthetic` offline fixtures) & example TOML configs |
| `assets/` | Curated public benchmark catalog (`factor_library/daily-v1.json`) & exchange rules |
| `docs/` | Audience-split documentation (`user-guide/` and `developer/{architecture, specifications, algorithms, decisions, reference}/`) |
| `tools/` | Automated workspace policy guard (`check_policy.py`, `policy.toml`: DAG, zero-legacy, unsafe audit, diff guard, structural hygiene) |

Read [`docs/developer/architecture/overview.md`](docs/developer/architecture/overview.md) for the complete crate table and design trade-offs.

</details>

## Installation & Quickstart

### Python (Pre-built Wheels on PyPI)

Pre-release alpha wheels are available on [PyPI](https://pypi.org/project/alfars/) for **Python 3.11–3.14** on **Linux (`x86_64` `manylinux_2_28`)** and **macOS (`arm64`)**:

```sh
pip install --pre alfars
# or with uv
uv add --prerelease=allow alfars
```

### Build from Source

Requires **Rust** (stable, Edition 2024), `cmake`/`clang` (for LightGBM C-API), **Python 3.11+**, and [`uv`](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/EthanNOV56/alfa.rs.git
cd alfa.rs

cd py-alfars
uv sync --extra dev --extra interop --extra demo
uv run maturin develop --release
cd ..
```

Run the self-contained public examples (omit `--synthetic` to fetch live public A-share ETF bars via AkShare with no API token):

```sh
uv run --project py-alfars --no-sync python examples/fetch_public_etfs.py --synthetic
uv run --project py-alfars --no-sync python examples/01_public_factor_research.py --synthetic
uv run --project py-alfars --no-sync python examples/02_simple_etf_rotation_strategy.py --synthetic
uv run --project py-alfars --no-sync python examples/03_akshare_alpha_zoo_e2e.py --synthetic
```

<details>
<summary><b>Verification &amp; Makefile targets</b></summary>

```sh
make check   # rustfmt, clippy, ruff, cargo-deny, tools/check_policy.py, cargo check
make test    # Rust unit/integration suites + Python oracle/policy/contract tests
make demo    # Offline synthetic public examples
make bench   # Reproducible Python-vs-Rust benchmark
```

</details>

## Engineering Discipline & Roadmap

`alfa.rs` is built under a transparent **human-in-the-loop (carbon-silicon)** workflow codified in [`AGENTS.md`](AGENTS.md) and [`docs/developer/architecture/engineering-workflow.md`](docs/developer/architecture/engineering-workflow.md): humans define financial invariants, crate boundaries, and independent mathematical oracles; standard toolchains (`rustfmt`, `clippy`, `cargo-deny`, `ruff`, `pytest`) handle formatting, linting, and advisories, while a minimal [`tools/check_policy.py`](tools/check_policy.py) guards crate layering, `unsafe` allowlists, diff regressions, and OSS hygiene.

Completed milestones & active priorities:
- **Full 21-Crate Zero-Legacy Architecture & Hardening (`ADR-006`–`ADR-024`)**: **21/21 crates** 100% permanently legacy-free, **21/21 crates** locked under the 7/7 `[strict_lint_ratchet]`, **6/6 policy gates** passing (`0` `mod.rs`, `0` single-file dirs, global `max_prod_loc <= 1,550`, `24` `#![forbid(unsafe_code)]` roots, `3` audited `unsafe` files), **`0` security/unsound RUSTSEC CVEs** in `deny.toml`, and `cp311-abi3` universal Python wheels.
- **Independent Mathematical Oracles & Live CSI 300 Verification (`ADR-025`)**: All L2/L3/L4 surfaces gated by zero-`alfars` pure-Python/NumPy reference oracles (`tests/oracles/`, `34` offline CI Python suites), including `450/450` synthetic and `431/431` live 300-stock CSI 300 Alpha Zoo parity (`0` NaN-mask mismatches) with `audit_truncation(..., tol=0.0)` `max_abs_diff = 0.0`.
- **Next engineering priorities**: Extending low-rank covariance factorization (`LowRankCovariance`) to sparse intra-window missingness/suspensions (bringing the `6x–13x` low-rank QP speedup to live universes with isolated stock suspensions), expanding PIT join oracles, and further reducing cold `DataSpec` panel-assembly overhead.

> **Disclaimer**: Provided strictly for quantitative infrastructure engineering, academic research, and educational purposes. Nothing in this repository constitutes investment advice or trading recommendations.

## License

Licensed under the **GNU Affero General Public License v3.0 (`AGPL-3.0-only`)** — see [LICENSE](LICENSE) for the full text, and [NOTICE](NOTICE) for third-party permissive dependency attributions and public benchmark factor citations.

- **Built for technology democratization**: `alfa.rs` is free and open-source for individual quants, researchers, students, and internal teams to run local or private research, backtesting, and trading — **using `alfa.rs` privately does not require you to open-source your own factors, strategies, or datasets**.
- **Anti-black-box SaaS copyleft**: If you modify or integrate `alfa.rs` to provide a hosted platform, SaaS, or network service to external users, `AGPL-3.0-only` (including Section 13) requires you to make the complete Corresponding Source of that service available under the same license.
- **Note on prior snapshots**: Historical releases published prior to this license change (`v0.5.0` and earlier) remain subject to the license under which they were originally distributed; all subsequent commits and releases are licensed exclusively under `AGPL-3.0-only`.
