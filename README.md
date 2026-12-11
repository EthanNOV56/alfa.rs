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
- **Expression compiler**: checked AST → DAG parser with canonical CSE, warmup inference, 35-limb exact IEEE-754 summation, and O(1)-amortized rolling & cross-sectional kernels
- **Convex optimization & book construction**: Ledoit-Wolf & EWMA covariance, dynamic-$K$ WLS style neutralization, lightweight Top-$K$/rank heuristics, exact dual-bisection KKT solver (`alfars.solve_kkt`), Spinu Newton / CCD ERC risk budgeting, and native Clarabel linearly constrained convex QP (`ZeroConeT` + `NonnegativeConeT` only) with L1 turnover epigraph and hysteresis
- **Multi-book portfolio planning & realistic execution**: market-agnostic multi-sleeve blending (`alfars.blend_sleeves`), stateless MTM / deadzone / lot-rounding rebalance planning (`alfars.plan_portfolio_rebalance`), stateless T+1 matrix NAV (`alfars.evaluate_t1_nav`) and compounding NAV backtesting (`alfars.simulate_nav_backtest`: board lots, `greedy_topup`, `sqrt_impact`, brokerage-only `min_commission`, price-limit lockup, suspension freeze, sided fees), pure intraday snapshot & FIFO MBO LOB replay, plus optional CUDA matrix screening (`--features gpu` in `alfars-executor`)
- **Ex-post diagnostics & multiple-testing governance**: stateless cross-sectional Spearman Rank IC & Newey-West/Bartlett HAC (`alfars.evaluate_rank_ic`), NaN-safe BH/BY step-up FDR, Deflated Sharpe Ratio (DSR), and CSCV Probability of Backtest Overfitting (`alfars.evaluate_multiple_testing`), quantile bucketing & Patton-Timmermann MR stationary bootstrap, and institutional PM tearsheets with strictly causal expanding-quantile volatility regimes (`BacktestResult.tearsheet()`)
- **Oracle-verified**: cross-checked against independent pure-Python mathematical reference oracles (`py-alfars/tests/oracles/`) and minimal workspace policy guards (`tools/check_policy.py`)
- **Arrow & NumPy interop**: zero-friction ingestion from Parquet, Pandas, Polars, and PyArrow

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

Measured locally on **Intel Core Ultra 9 285H** (16 CPUs, Linux x86_64, Python 3.14, `--release`) using deterministic synthetic panels (`uv run --project py-alfars --no-sync python py-alfars/benches/bench_python_vs_rust.py` and `cargo bench -p alfars --bench executor_matrix_screen`):

| Workload | Scale | Latency | Notes |
|---|---|---:|---|
| **End-to-End Allocation Pipeline** (2 factors → rank blend → Clarabel QP → T+1 backtest) | 50 assets × 250 days | **32.9 ms** | Median of 3 runs via PyO3 |
| **Truncation Causality Audit** (`tol=0.0`) | 50 assets × 250 days | **43.9 ms** | `max_abs_diff = 0.0e+00` |
| **T1 Matrix Screen Kernel** (serial w/ 1% suspension freeze, Criterion Rust) | 4,000 × 250 × 10 bins (10M cells) | **51.2 ms** | Rejected SIMD rewrite measured 121.5–170.6 ms |
| **4-Factor Pipeline** (`Parquet → PIT panel → 4 factors`) | 500 × 500 (250k cells) | **192.1 ms** | Bare Pandas = 93.8 ms (without PIT masks / `MissingReason` / SHA-256 provenance); panel-build overhead is a Phase 2 profiling target |

See [`py-alfars/benches/README.md`](py-alfars/benches/README.md) to reproduce all benchmarks locally.

## Architecture

`alfa.rs` is structured as a pure virtual **21-crate Cargo workspace** (`crates/*`, `L0` → `L4`) paired with a dedicated `py-alfars/` Python subproject (see [ADR-005](docs/developer/decisions/ADR-005-virtual-workspace-and-py-alfars-layout.md) through [ADR-016](docs/developer/decisions/ADR-016-l2-pure-compute-ex-post-diagnostics-plane-decomposition.md)), isolating heavy dependencies (`lightgbm3`, `clarabel`, `amd`, `pyo3`, `axum`, `cudarc`) to their owning crates and enforcing layer boundaries mechanically via [`tools/check_policy.py`](tools/check_policy.py).

<details>
<summary><b>Workspace DAG &amp; repository layout</b></summary>

```mermaid
flowchart TB
    L4["L4 Surfaces<br/>alfars · alfars-py (PyO3/NumPy) · alfars-server (Axum) · alfars-cli"]
    L3["L3 Vertical Workflows & Governance<br/>alfars-lab (AlfarsLab · Epoch Guard · Pure-Rust PipelineRunner · Scheduler) · alfars-warehouse (Passive Registry) · alfars-distributed · alfars-audit · alfars-mine (GPU sim)"]
    L2A["L2 Compute & Models (Zero Audit Deps)<br/>alfars-expr (AST/DAG · Exact Kernels) · alfars-strat (Zero-L1 Linear WF · Online Experts · Isolated LightGBM) · alfars-diag (Zero-L1/Zero-L2 Core · Zero statrs: Rank IC/HAC · FDR/DSR/PBO · Quantile/MR · PM Tearsheet)"]
    L2B["L2 Allocation & Execution (Zero Audit Deps)<br/>alfars-risk (100% Legacy-Free · Zero-L1 O(TN) LW · Spectral · Attribution · Styles) → alfars-book (Zero-L1 Heuristic · Prep · KKT · Convex QP · ERC) → alfars-portfolio (Zero-L1 · Zero-Solver · 3 Deps: Blend · MTM · Deadzone · Rounding · Planning) → alfars-executor (Zero-L1 Core: T1 · PIT Cost · Tradability · NAV · Intraday LOB · GPU)"]
    L1["L1 Physical IO & Data (2 Independent Siblings)<br/>alfars-data (Native Arrow/Parquet/PIT · Zero DataFusion) · alfars-persistence (OS Atomic FS · Exclusive LZ4 · CAS Sweep · WAL)"]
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
| `crates/` | Pure virtual 21-crate Rust workspace (`L0`–`L4`), including `crates/alfars` facade & Criterion benches |
| `py-alfars/` | Python package (`alfars/`, `.pyi` stubs), pytest suites, independent math oracles (`tests/oracles/`), Python benchmarks |
| `examples/` | End-to-end public demos (live AkShare ETFs or `--synthetic` offline fixtures) & example TOML configs |
| `assets/` | Curated public benchmark catalog (`factor_library/daily-v1.json`: 41 Alpha101/158/191 formulas) & exchange rules |
| `docs/` | Audience-split documentation (`user-guide/` and `developer/{architecture, specifications, algorithms, decisions, reference}/`) |
| `tools/` | Minimal workspace policy guard (`check_policy.py`, `policy.toml`: DAG, unsafe audit, diff guard, hygiene) |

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

Active Phase 2 priorities:
- Expanding human-authored pure-Python reference oracles (`tests/oracles/`) across PIT joins (building on active `classic_factors_oracle.py`, `finmath_oracle.py`, `walk_forward_oracle.py`, pure-NumPy `cov_and_neutralize_oracle.py`, pure-NumPy `qp_optimizer_oracle.py`, pure-NumPy `portfolio_rebalance_oracle.py`, pure-NumPy `t1_backtest_oracle.py`, and pure-NumPy `diag_stats_oracle.py` — **all 7/7 L2 crates now oracle-gated**).
- Architectural decomposition across **21 crates** (`ADR-006`–`ADR-016`) has completed **100% of L0** (`alfars-core`, `alfars-contracts`, `alfars-finmath`), **100% of L1** (`alfars-data ⊥ alfars-persistence`), and **100% of L2 Route B (`7/7` L2 crates)**: `alfars-expr`, zero-L1 `alfars-strat`, **100% legacy-free** `alfars-risk`, zero-L1 `alfars-book`, zero-L1 / zero-solver `alfars-portfolio` (`3 prod / 0 dev` deps), zero-L1-core `alfars-executor`, and zero-L1/zero-L2-core `alfars-diag` (`8 prod / 0 dev` deps, zero `statrs` workspace-wide, `alfars.evaluate_rank_ic`, `alfars.evaluate_multiple_testing`, pure-NumPy `diag_stats_oracle.py`, and `docs/user-guide/diagnostics-and-tearsheet.md`); **`11/21`** crates locked in `[strict_lint_ratchet]` (**100% L0 + 100% L2 + L1 `alfars-persistence`**), `0` `DEBT` `unsafe`; ongoing work advances to L3 decomposition (`alfars-lab` / `warehouse` / `mine`), legacy drainage, and profiling `DataSpec` panel-build latency.

> **Disclaimer**: Provided strictly for quantitative infrastructure engineering, academic research, and educational purposes. Nothing in this repository constitutes investment advice or trading recommendations.

## License

Licensed under the **GNU Affero General Public License v3.0 (`AGPL-3.0-only`)** — see [LICENSE](LICENSE) for the full text, and [NOTICE](NOTICE) for third-party permissive dependency attributions and public benchmark factor citations.

- **Built for technology democratization**: `alfa.rs` is free and open-source for individual quants, researchers, students, and internal teams to run local or private research, backtesting, and trading — **using `alfa.rs` privately does not require you to open-source your own factors, strategies, or datasets**.
- **Anti-black-box SaaS copyleft**: If you modify or integrate `alfa.rs` to provide a hosted platform, SaaS, or network service to external users, `AGPL-3.0-only` (including Section 13) requires you to make the complete Corresponding Source of that service available under the same license.
- **Note on prior snapshots**: Historical releases published prior to this license change (`v0.5.0` and earlier) remain subject to the license under which they were originally distributed; all subsequent commits and releases are licensed exclusively under `AGPL-3.0-only`.
