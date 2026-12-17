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
    <img src="https://img.shields.io/pypi/v/alfars.svg" alt="PyPI Latest Release"/>
  </a>
  <a href="https://pypi.org/project/alfars/">
    <img src="https://img.shields.io/pypi/pyversions/alfars.svg" alt="Python versions"/>
  </a>
  <a href="https://github.com/EthanNOV56/alfa.rs/releases">
    <img src="https://img.shields.io/github/v/release/EthanNOV56/alfa.rs?label=release" alt="GitHub Release"/>
  </a>
  <a href="https://www.rust-lang.org/">
    <img src="https://img.shields.io/badge/rust-edition%202024-orange.svg" alt="Rust Edition 2024"/>
  </a>
  <a href="#license">
    <img src="https://img.shields.io/badge/License-AGPL%20v3-blue.svg" alt="License: AGPL-3.0-only"/>
  </a>
</div>

<p align="center">
  <a href="docs/README.md"><b>Docs</b></a> ·
  <a href="docs/user-guide/pit-and-causality.md">PIT &amp; Causality</a> ·
  <a href="docs/user-guide/expression-engine.md">Expressions</a> ·
  <a href="docs/user-guide/alpha-modeling.md">Alpha Modeling</a> ·
  <a href="docs/user-guide/optimization-and-risk.md">Optimization</a> ·
  <a href="docs/user-guide/execution-and-backtest.md">Execution</a> ·
  <a href="docs/user-guide/diagnostics-and-tearsheet.md">Diagnostics</a>
  <br/>
  <a href="examples/README.md"><b>Examples</b></a> ·
  <a href="py-alfars/tests/oracles/README.md"><b>Oracles</b></a> ·
  <a href="py-alfars/benches/README.md"><b>Benchmarks</b></a> ·
  <a href="docs/developer/architecture/overview.md"><b>Architecture</b></a>
</p>

## Why `alfa.rs`?

Quantitative workflows routinely break down at the handoff between research notebooks and backtests: silent look-ahead leaks slip into feature joins, notebook code drifts from portfolio and execution rules, and pure-Python loops stall as universes grow. `alfa.rs` eliminates that split by unifying point-in-time data assembly, factor expressions, convex portfolio optimization, realistic market execution, and statistical diagnostics inside a single Rust core with ergonomic Python bindings.

- **Point-in-Time & Zero Look-Ahead by Construction** — Enforce strict backward and disclosure-date joins, typed missingness masks, a durable session `cutoff`, and a one-line `audit_truncation(..., tol=0.0)` gate that proves future bars cannot alter historical signals or weights.
- **One Declarative Pipeline, Research to Backtest** — Combine custom factor expressions or 450 built-in Alpha158 / Alpha101 / Alpha191 signals, linear/online/LightGBM modeling, Ledoit-Wolf / Clarabel QP / ERC optimization, realistic T+1/NAV or intraday limit-order-book execution, and institutional PM tearsheets with FDR / DSR / PBO multiple-testing controls.
- **Rust Speed, Python Ergonomics** — Interoperate cleanly over Arrow and NumPy with Pandas, Polars, Parquet, and zero-token AkShare market data while running **5x–70x faster** than standard Python quant stacks.
- **Independently Verified, Not Self-Tested** — Every core formula, risk estimator, optimizer, and execution rule is cross-checked against independent pure-Python reference oracles ([`py-alfars/tests/oracles/`](py-alfars/tests/oracles/README.md), zero `alfars` imports) with explicit tolerances and exact `NaN`-mask parity.

## Who Is `alfa.rs` For?

| Role | What you can do | Start here |
|---|---|---|
| **Quant Researcher** | Screen custom expressions or 450 Alpha Zoo factors on Pandas, Polars, Parquet, or AkShare; inspect quantile spreads, Rank IC / HAC, FDR / DSR / PBO, and the local Factor Board UI | [Factor Screening](#quant-researcher-factor-screening-and-alpha-zoo) · [Expressions](docs/user-guide/expression-engine.md) · [Diagnostics](docs/user-guide/diagnostics-and-tearsheet.md) |
| **Portfolio Manager & Strategist** | Compose declarative multi-factor or ML pipelines → convex risk/turnover-controlled portfolios → realistic T+1/NAV or intraday LOB backtests, PM tearsheets, and zero-lookahead proofs | [Declarative Pipeline](#portfolio-manager-and-strategist-declarative-pipeline-and-causality-proof) · [Optimization & Risk](docs/user-guide/optimization-and-risk.md) · [Execution](docs/user-guide/execution-and-backtest.md) |
| **Quant & Platform Engineer** | Build zero-token AkShare or Tushare Pro Hive Parquet lakes with Rust CLIs, embed the pure-Rust `crates/alfars` facade, or run distributed research workers and the Axum HTTP governance server | [CLIs, Rust & Services](#quant-and-platform-engineer-market-data-clis-rust-and-services) · [Examples](examples/README.md) · [Architecture](docs/developer/architecture/overview.md) |
| **Verifier & Contributor** | Audit independent pure-Python math oracles, reproduce 4-way Python-vs-Rust benchmarks, and explore the 21-crate workspace architecture and living ADRs | [Oracles & Local Checks](#verifier-and-contributor-independent-oracles-and-local-checks) · [Oracles](py-alfars/tests/oracles/README.md) · [Benchmarks](py-alfars/benches/README.md) · [Contributing](CONTRIBUTING.md) |

## Installation

Install pre-built `cp311-abi3` universal wheels from [PyPI](https://pypi.org/project/alfars/) for **Python 3.11–3.14** on **Linux `x86_64` (`manylinux_2_28`)** and **macOS `arm64`** (Windows pre-built wheels are on the roadmap), or add the pure-Rust workspace facade from [crates.io](https://crates.io/crates/alfars):

```sh
# Python (PyPI — v0.6.0)
pip install alfars
# optional: Pandas, Polars, and PyArrow DataFrame interop
pip install "alfars[interop]"
# or with uv
uv add alfars

# Rust (crates.io — v0.6.0 pure-Rust L0-L3 facade, zero Python dependency)
cargo add alfars
```

> **`v0.6.0` highlights:** Ships `cp311-abi3` universal Python wheels on PyPI and pure-Rust crates on crates.io — including `alfars.alpha_zoo` (450 built-in factors), first-class `alfars.akshare` / `fetch-akshare`, exact low-rank Clarabel QP, and stateless compute APIs.

<details>
<summary><b>Build from source (for latest <code>master</code> features &amp; Rust CLIs)</b></summary>

Requires **Rust** (stable, Edition 2024), **Python 3.11+**, and [`uv`](https://docs.astral.sh/uv/) (zero C++/CMake toolchain needed — tree boosting runs in pure-Rust ArborSum).

```sh
git clone https://github.com/EthanNOV56/alfa.rs.git
cd alfa.rs

cd py-alfars
uv sync --extra dev --extra interop --extra demo
uv run maturin develop --release
cd ..
```

Run the self-contained public examples offline using explicitly labeled synthetic fixtures (omit `--synthetic` to fetch live public A-share ETF bars via AkShare with no API token):

```sh
uv run --project py-alfars --no-sync python examples/fetch_public_etfs.py --synthetic
uv run --project py-alfars --no-sync python examples/01_public_factor_research.py --synthetic
uv run --project py-alfars --no-sync python examples/02_simple_etf_rotation_strategy.py --synthetic
uv run --project py-alfars --no-sync python examples/03_akshare_alpha_zoo_e2e.py --synthetic
```

</details>

## Walkthroughs by Audience

### Quant Researcher: Factor Screening and Alpha Zoo

Generate the offline synthetic fixture (`uv run --project py-alfars --no-sync python examples/fetch_public_etfs.py --synthetic`), load it under a point-in-time `cutoff`, evaluate classic factor expressions in Rust, and inspect cross-sectional quantile diagnostics:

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

Swap in built-in open-source catalogs (`"alpha158"`, `"alpha101_pv"`, `"alpha191_pv"`, or `"all"` for all 450 factors) in three lines, or browse stored warehouse results locally with `python -m alfars board`:

```python
from alfars.alpha_zoo import get_catalog

zoo_run = lab.run_pipeline(al.Pipeline(factors=get_catalog("alpha158")))
print(lab.backtest_quantiles_many(zoo_run.factors, groups=5).summary_table().head())
```

See [examples/01_public_factor_research.py](examples/01_public_factor_research.py) and [examples/03_akshare_alpha_zoo_e2e.py](examples/03_akshare_alpha_zoo_e2e.py) for complete scripts.

### Portfolio Manager and Strategist: Declarative Pipeline and Causality Proof

Compose factors, signal blending, Clarabel convex QP optimization, realistic Tier-2 (`tier="t2"`) compounding NAV execution, PM tearsheet metrics, and a mechanical zero-lookahead proof in one declarative `Pipeline` (continuing from `lab` above):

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
print(run.backtest.summary_dict())
tearsheet = run.backtest.tearsheet()

audit = lab.audit_truncation(pipe, trunc_dates=["2023-09-12"], tol=0.0)
assert audit.passed and audit.max_abs_diff == 0.0
```

See [examples/02_simple_etf_rotation_strategy.py](examples/02_simple_etf_rotation_strategy.py) and the [PIT & Causality](docs/user-guide/pit-and-causality.md) / [Optimization & Risk](docs/user-guide/optimization-and-risk.md) user guides.

### Quant and Platform Engineer: Market Data CLIs, Rust, and Services

- **Zero-token CN market data (`fetch-akshare`)** — Ingest live public equities, ETFs, and indices into a local Hive Parquet lake directly from Rust, then query it from Python without extra glue:
  ```sh
  cargo run --release -p alfars-cli --bin fetch-akshare -- --preset etf --start 20240101
  ```
  ```python
  from alfars.akshare import AkShareLake

  spec = AkShareLake(".data/akshare").data_spec("etf")
  ```
- **Data & config CLIs** — Use `fetch-tushare` for Tushare Pro multi-asset lakes, `migrate_lake` for verified Hive Parquet migrations, and `alfars init` to bootstrap a config template (see [examples/configs/config.example.toml](examples/configs/config.example.toml)).
- **Pure-Rust embedding** — Run `cargo add alfars` (or depend on the [`crates/alfars`](crates/alfars/Cargo.toml) workspace facade) to embed data loading, expression evaluation, risk, optimization, execution, and diagnostics directly in Rust services with zero Python dependencies.
- **Distributed research & HTTP control plane** — Scale factor mining across workers with `alfars-coordinator` and `alfars-worker`, or serve governance, read-only warehouse, and audit-WAL verification endpoints via `alfars-server` (Axum HTTP).

See [examples/README.md](examples/README.md) and [docs/developer/architecture/overview.md](docs/developer/architecture/overview.md) for deployment and configuration details.

### Verifier and Contributor: Independent Oracles and Local Checks

Run the independent pure-Python mathematical oracle gate (zero `alfars` imports in the reference oracles) and the offline synthetic end-to-end demos:

```sh
uv run --project py-alfars --no-sync pytest py-alfars/tests/test_human_oracles.py -q
just demo
```

<details>
<summary><b>justfile verification recipes</b></summary>

```sh
just check   # rustfmt, clippy, ruff, cargo-deny, tools/check_policy.py, cargo check
just test    # Rust unit/integration suites + Python oracle/policy/contract tests
just demo    # Offline synthetic public examples
just bench   # Reproducible Python-vs-Rust benchmark
```

</details>

See [CONTRIBUTING.md](CONTRIBUTING.md), [AGENTS.md](AGENTS.md), and [py-alfars/tests/oracles/README.md](py-alfars/tests/oracles/README.md).

## Performance Highlights

Measured locally on **Intel Core Ultra 9 285H** (16 CPUs, Linux `x86_64`, Python 3.14, `--release`) using **deterministic synthetic panels** (with live 300-stock CSI 300 results explicitly labeled live) against `pandas 3.0`, pure `numpy 2.5`, `polars 1.43` (native Rust `LazyFrame`, zero Python UDFs), `scipy 1.17`, `scikit-learn 1.9` (pinned to 1 BLAS/OpenMP thread), and `clarabel 0.11`:

| Workload (Synthetic Panels Unless Noted) | Scale | Python Baseline | `alfa.rs` | Speedup |
|---|---|---:|---:|---|
| **Alpha158** (158 pure time-series factors) | 500 × 1,000 | 4,065.3 ms (Pandas) · 3,108.4 ms (NumPy) · 588.1 ms (Polars) | **782.2 ms** | **5.20x** vs Pandas · **3.97x** vs NumPy · 0.75x vs Polars |
| **10 Nested TS+CS Factors** (Alpha101-style) | 500 × 1,000 | 861.2 ms (Pandas) · 521.0 ms (NumPy) · 281.2 ms (Polars) | **147.3 ms** | **5.85x** vs Pandas · **3.54x** vs NumPy · **1.91x** vs Polars |
| **Full 450-Factor Alpha Zoo** (158+101+191) | 500 × 1,000 / Live CSI 300 (955 × 300, 431f) | — | **3.53 s** / **1.53 s** (live) | `63.8` / `80.6 Mcells/s` (live) |
| **Rank-Average Synthesis** (`K=420`) | 500 × 1,000 | 10,653.5 ms (`scipy.stats.rankdata`) | **604.1 ms** | **17.64x** |
| **Ledoit-Wolf Covariance** (`T=60`, 1 day) | `N=1,000` | 246.2 ms (`sklearn`, 1 thr) | **3.44 ms** | **71.6x** |
| **Rolling LW + Clarabel QP** (`T_cov=60`, 50 rebs, `to=0.002`) | `N=500` | ~13,764 ms (`sklearn` + dense `clarabel`) | **1,053.6 ms** | **13.1x** *(parallel `to=0`: **114.6 ms**, **120.1x**)* |
| **Tier-1 / Tier-2 NAV Backtest** *(+ 10M matrix screen)* | 500 × 1,000 / 10M cells | 89.8–175.5 ms (NumPy 10M screen) | **5.2 ms** (`t1`) · **12.6 ms** (`t2`) · **51.2 ms** (10M) | **1.8x–3.4x** (10M screen) |

> **Polars vs. `alfa.rs`**: Native Rust Polars leads on single-axis pure time-series rolling windows (`Alpha158`) where cross-sectional alignment is not required. Once expressions interleave time-series and cross-sectional ranks or z-scores (`Alpha101`-style), `alfa.rs`'s dense `(T, N)` panel layout eliminates repeated cross-axis hash-shuffling — running **1.35x–1.91x faster than Polars** while guaranteeing exact `NaN`-mask parity against 120-digit `Decimal` reference oracles.

<details>
<summary><b>Full 4-way benchmark breakdown &amp; reproduction</b></summary>

#### Expression Engine: 4-Way Comparison (Pandas · Pure NumPy · Polars · `alfa.rs`)

| Workload (Synthetic Panels, In-Memory) | Scale | Pandas | Pure NumPy | Polars (Rust) | `alfa.rs` | Speedup (`vs Pandas / NumPy / Polars`) |
|---|---|---:|---:|---:|---:|---|
| **Alpha158** (158 pure time-series factors) | 500 × 500 (250k cells) | 2,104.7 ms | 1,657.7 ms | 290.3 ms | **350.6 ms** | **6.00x** / **4.73x** / 0.83x *(E2E w/ Parquet: 501 ms vs Pandas 2,457 ms = 4.90x)* |
| **Alpha158** (158 pure time-series factors) | 500 × 1,000 (500k cells) | 4,065.3 ms | 3,108.4 ms | 588.1 ms | **782.2 ms** | **5.20x** / **3.97x** / 0.75x *(E2E w/ Parquet: 1,073 ms vs Pandas 4,727 ms = 4.40x)* |
| **10 Nested TS+CS Factors** (Alpha101-style) | 500 × 500 (250k cells) | 396.8 ms | 241.2 ms | 124.6 ms | **92.5 ms** | **4.29x** / **2.61x** / **1.35x** |
| **10 Nested TS+CS Factors** (Alpha101-style) | 500 × 1,000 (500k cells) | 861.2 ms | 521.0 ms | 281.2 ms | **147.3 ms** | **5.85x** / **3.54x** / **1.91x** |
| **Full 450-Factor Alpha Zoo** (158+101+191) | 500 × 500 / 500 × 1,000 | — | — | — | **1.65 s** / **3.53 s** | `68.1` / `63.8 Mcells/s` *(Live 300-stock CSI 300, 955 × 300, 431f: **1.53 s**, `80.6 Mcells/s`)* |

#### Synthesis, Covariance, Convex QP, Execution & Causality Audit

| Stage (Synthetic Panels) | Scale | Python Baseline | `alfa.rs` | Speedup | Notes |
|---|---|---:|---:|---:|---|
| **Equal-Weight Synthesis** (`K=420`) | 500 × 1,000 | 692.3 ms (`np.nanmean`) | **150.5 ms** | **4.60x** | `500 × 500`: `192.0 ms → 82.2 ms` (`2.34x`) |
| **Rank-Average Synthesis** (`K=420`) | 500 × 1,000 | 10,653.5 ms (`scipy.stats.rankdata`) | **604.1 ms** | **17.64x** | `500 × 500`: `4,918.0 ms → 302.5 ms` (`16.26x`) |
| **Ledoit-Wolf Covariance** (`T=60`, 1 day) | `N=500` / `N=1,000` | 31.1 ms / 246.2 ms (`sklearn`, 1 thr) | **0.95 ms** / **3.44 ms** | **32.8x** / **71.6x** | `N=300`: `7.89 ms → 0.42 ms` (`18.7x`); `N=100`: `13.7x` |
| **Rolling LW + Clarabel QP** (`T_cov=60`, 50 rebs, `to=0.002`) | `N=300` / `N=500` | ~3,506 ms / ~13,764 ms (`sklearn` + dense `clarabel`) | **573.7 ms** / **1,053.6 ms** | **6.1x** / **13.1x** | Exact low-rank $O(NK^2)$ ($\max\|w_{\text{lr}} - w_{\text{dense}}\| \le 10^{-7}$); `to=0` parallel: **63.6 ms** (`55.1x`) / **114.6 ms** (`120.1x`); `N=1,000`: **2.61 s** |
| **Tier-1 / Tier-2 NAV Backtest & Matrix Screen** | 500 × 1,000 / 10M cells | 89.8–175.5 ms (NumPy 10M screen) | **5.2 ms** (`t1`) · **12.6 ms** (`t2`) · **51.2 ms** (10M) | **1.8x–3.4x** | 10M-cell Criterion kernel with 1% suspension freeze |
| **End-to-End Allocation + `audit_truncation`** | 50 × 250 (2f → QP → Tier-2 NAV) | — | **30.3 ms** / **27.7 ms** | — | `max_abs_diff = 0.0e+00`; 4-factor cold E2E (`500 × 500`): **108.4 ms** vs Pandas `118.8 ms` (`1.10x`) |

See [`py-alfars/benches/README.md`](py-alfars/benches/README.md) and [ADR-025](docs/developer/decisions/ADR-025-akshare-first-class-source-alpha-zoo-and-engine-perf.md) to reproduce all benchmarks locally.

</details>

## Architecture & Engineering Governance

`alfa.rs` is organized as a modular 5-layer Cargo workspace (`L0` Foundation → `L1` Data & Persistence → `L2` Compute & Allocation → `L3` Workflows & Governance → `L4` Python, CLI, and HTTP Surfaces) paired with the `py-alfars/` Python package. Dependencies flow strictly downward and heavy compute/runtime backends (`arborsum-core`/`arborsum-gbdt`, `clarabel`, `pyo3`, `axum`, `cudarc`) remain isolated to single owning crates, keeping core primitives lightweight, pure-Rust, and auditable.

<details>
<summary><b>Workspace architecture diagram &amp; repository map</b></summary>

```mermaid
flowchart TB
    L4["L4 Surfaces<br/>alfars (Rust Facade) · alfars-py (Python) · alfars-cli (Data & Cluster CLIs) · alfars-server (HTTP Control Plane)"]
    L3["L3 Workflows & Governance<br/>alfars-lab (Session & Pipelines) · alfars-warehouse (Registry) · alfars-distributed · alfars-mine · alfars-audit"]
    L2A["L2 Research & Diagnostics<br/>alfars-expr (Expression Engine & Alpha Zoo) · alfars-strat (ML & Signal Blending) · alfars-diag (IC, FDR/DSR/PBO & Tearsheets)"]
    L2B["L2 Risk, Optimization & Execution<br/>alfars-risk (Covariance & Styles) → alfars-book (KKT, Clarabel QP & ERC) → alfars-portfolio (Rebalancing) → alfars-executor (T+1/NAV, LOB & GPU)"]
    L1["L1 Data & Persistence<br/>alfars-data (Arrow/Parquet, AkShare, Tushare, ClickHouse, PIT) · alfars-persistence (Atomic Storage, Checkpoints & WAL)"]
    L0["L0 Foundation<br/>alfars-core (Calendars, Time & IDs) · alfars-contracts (Domain Types) · alfars-finmath (Pricing & Solvers)"]

    L4 --> L3
    L3 --> L2A
    L3 --> L2B
    L3 --> L1
    L2A --> L1
    L2A --> L0
    L2B --> L0
    L1 --> L0
```

| Path | Responsibility |
|---|---|
| `crates/` | Pure virtual 21-crate Rust workspace (`L0`–`L4`), including the `crates/alfars` facade and Criterion benchmarks |
| `py-alfars/` | Python package (`alfars/`, `.pyi` stubs, `alpha_zoo`, `akshare`), pytest suites, independent math oracles (`tests/oracles/`), and 4-way benchmarks |
| `examples/` | Self-contained public demos (live AkShare ETFs / CSI 300 Alpha Zoo or `--synthetic` offline fixtures) and example TOML configs |
| `assets/` | Project logos and exchange rules (benchmark factor library lives in `crates/alfars-lab/assets/factor_library/daily-v1.json`) |
| `docs/` | Audience-split documentation ([`user-guide/`](docs/README.md) for researchers/users and [`developer/`](docs/developer/README.md) for contributors) |
| `tools/` | Automated workspace policy checks ([`check_policy.py`](tools/check_policy.py): crate layering, unsafe-code boundaries, structural hygiene, and OSS checks) |

Read [`docs/developer/architecture/overview.md`](docs/developer/architecture/overview.md) for the complete crate table and design trade-offs.

</details>

<details>
<summary><b>Engineering discipline &amp; roadmap</b></summary>

`alfa.rs` follows a transparent **human-in-the-loop (carbon-silicon)** discipline documented in [`AGENTS.md`](AGENTS.md) and [`docs/developer/architecture/engineering-workflow.md`](docs/developer/architecture/engineering-workflow.md): humans own financial invariants, crate boundaries, and independent mathematical oracles, while standard toolchains (`rustfmt`, `clippy`, `cargo-deny`, `ruff`, `pytest`) and [`tools/check_policy.py`](tools/check_policy.py) guard code quality, dependencies, and repository hygiene.

- **Verified foundation**: Legacy-free 21-crate layered architecture, independent zero-`alfars` mathematical oracles across core compute and workflow surfaces (including 450/450 synthetic and 431/431 live CSI 300 Alpha Zoo parity with zero `audit_truncation` drift), and `v0.6.0` releases shipping Python 3.11–3.14 `cp311-abi3` universal wheels on PyPI alongside the pure-Rust `alfars` crate on crates.io. See [`docs/developer/decisions/README.md`](docs/developer/decisions/README.md) for living architecture decision records.
- **Next priorities**:
  - Extend low-rank covariance factorization to handle sparse intra-window missingness and stock suspensions in live universes
  - Expand independent point-in-time join oracles
  - Reduce cold `DataSpec` panel-assembly overhead
  - Publish pre-built Windows wheels on PyPI

</details>

> **Disclaimer**: Provided strictly for quantitative infrastructure engineering, academic research, and educational purposes. Nothing in this repository constitutes investment advice or trading recommendations.

## License

Licensed under the **GNU Affero General Public License v3.0 (`AGPL-3.0-only`)** — see [LICENSE](LICENSE) for the full text, and [NOTICE](NOTICE) for third-party permissive dependency attributions and public benchmark factor citations.

- **Built for technology democratization**: `alfa.rs` is free and open-source for individual quants, researchers, students, and internal teams to run local or private research, backtesting, and trading — **using `alfa.rs` privately does not require you to open-source your own factors, strategies, or datasets**.
- **Anti-black-box SaaS copyleft**: If you modify or integrate `alfa.rs` to provide a hosted platform, SaaS, or network service to external users, `AGPL-3.0-only` (including Section 13) requires you to make the complete Corresponding Source of that service available under the same license.
- **Note on prior snapshots**: Historical releases published prior to this license change (`v0.5.0` and earlier) remain subject to the license under which they were originally distributed; all subsequent commits and releases are licensed exclusively under `AGPL-3.0-only`.
