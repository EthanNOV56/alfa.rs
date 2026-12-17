<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/EthanNOV56/alfa.rs/master/assets/logo-horizontal-dark.svg"/>
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/EthanNOV56/alfa.rs/master/assets/logo-horizontal-light.svg"/>
    <img src="https://raw.githubusercontent.com/EthanNOV56/alfa.rs/master/assets/logo-horizontal-light.svg" alt="alfa.rs" width="380"/>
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
  <a href="https://github.com/EthanNOV56/alfa.rs/blob/master/LICENSE">
    <img src="https://img.shields.io/badge/License-AGPL%20v3-blue.svg" alt="License: AGPL-3.0-only"/>
  </a>
</div>

<p align="center">
  <b>User Guide</b>:
  <a href="https://github.com/EthanNOV56/alfa.rs/blob/master/docs/user-guide/pit-and-causality.md">PIT &amp; Causality</a> ·
  <a href="https://github.com/EthanNOV56/alfa.rs/blob/master/docs/user-guide/expression-engine.md">Expressions</a> ·
  <a href="https://github.com/EthanNOV56/alfa.rs/blob/master/docs/user-guide/alpha-modeling.md">Alpha Modeling</a> ·
  <a href="https://github.com/EthanNOV56/alfa.rs/blob/master/docs/user-guide/optimization-and-risk.md">Optimization</a> ·
  <a href="https://github.com/EthanNOV56/alfa.rs/blob/master/docs/user-guide/execution-and-backtest.md">Execution</a> ·
  <a href="https://github.com/EthanNOV56/alfa.rs/blob/master/docs/user-guide/diagnostics-and-tearsheet.md">Diagnostics</a>
  |
  <b>Verification</b>:
  <a href="https://github.com/EthanNOV56/alfa.rs/blob/master/py-alfars/tests/oracles/README.md">Oracles</a> ·
  <a href="https://github.com/EthanNOV56/alfa.rs/blob/master/py-alfars/benches/README.md">Benchmarks</a>
  |
  <b>Source</b>:
  <a href="https://github.com/EthanNOV56/alfa.rs">GitHub</a>
</p>

## Point-in-Time Quantitative Engine in Rust

`alfars` (`alfa.rs`) is a point-in-time quantitative research, portfolio optimization, and backtesting engine written in Rust with ergonomic Python bindings. Declare your factor expressions, signal models, portfolio constraints, and execution rules once in Python — they compile and run through a single Rust core so research notebooks and backtests never drift apart.

- **Zero Look-Ahead Point-in-Time Assembly** — Enforce strict backward and disclosure-date joins, typed missingness masks, a durable session `cutoff`, and mechanical `audit_truncation(..., tol=0.0)` verification proving future bars cannot alter historical signals or weights.
- **Declarative Expression DSL & 450 Built-In Factors** — Evaluate rolling time-series and cross-sectional formulas with common-subexpression elimination, or load 450 built-in Alpha158 / Alpha101 / Alpha191 factors directly via `alfars.alpha_zoo`.
- **Risk Modeling, Convex Optimization & Realistic Execution** — Combine `BlendSpec` / ML signal models, Ledoit-Wolf / EWMA shrinkage and style neutralization, exact KKT / low-rank Clarabel convex QP / ERC `BookSpec` solvers, realistic `ExecutionSpec` Tier-2 (`tier="t2"`) compounding NAV and intraday LOB simulation, plus PM tearsheets and BH/BY-FDR, DSR, and CSCV-PBO multiple-testing controls.
- **Zero-Friction Python Interop & Oracle Verification** — Ingest Pandas, Polars, PyArrow, Parquet, and zero-token AkShare market data cleanly, with every core formula and optimizer cross-checked against independent pure-Python mathematical oracles.

## Installation

Pre-built `cp311-abi3` universal wheels (`v0.6.0`) are published for **Python 3.11–3.14** on **Linux (`x86_64`, `manylinux_2_28`)** and **Apple Silicon macOS (`arm64`)**:

```sh
pip install alfars
# optional: Pandas, Polars, and PyArrow DataFrame interop
pip install "alfars[interop]"
# or with uv
uv add alfars
```

> **Platform note**: With the migration from C++ `lightgbm3` to pure-Rust `arborsum-core` / `arborsum-gbdt`, GBDT training and inference no longer require C++/CMake toolchains; pre-built Windows wheels can now be added cleanly in a follow-up release workflow update.

Optional extras:

| Extra | Packages Included | Purpose |
|---|---|---|
| `interop` | `polars`, `pandas`, `pyarrow` | DataFrame / Arrow / Parquet ingestion & export |
| `demo` | `akshare`, `pandas`, `pyarrow` | Live public A-share ETF / equity examples via AkShare |
| `notebook` | `jupyter`, `tqdm` | Interactive research notebooks & progress bars |
| `clickhouse` | `clickhouse-connect` | ClickHouse remote market-data source support |

## Quickstart

This self-contained example builds an explicitly **synthetic** daily OHLCV panel in memory (12 synthetic assets × 160 business days; requires `pip install "alfars[interop]"` for Pandas DataFrame ingestion), runs a declarative two-factor rotation pipeline through Clarabel QP optimization and Tier-2 (`t2`) compounding NAV execution, and verifies strict zero-lookahead causality:

```python
import numpy as np
import pandas as pd
import alfars as al

# [SYNTHETIC] Daily OHLCV panel (12 assets x 160 business days)
rng = np.random.default_rng(42)
dates = pd.bdate_range("2024-01-02", periods=160).strftime("%Y-%m-%d").tolist()
codes = [f"SYN{i:03d}" for i in range(12)]

rets = rng.normal(0.0004, 0.015, size=(len(dates), len(codes)))
close = 10.0 * np.exp(np.cumsum(rets, axis=0))
open_ = np.vstack([close[:1], close[:-1] * (1.0 + 0.25 * (close[1:] / close[:-1] - 1.0))])
high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.004, size=close.shape)))
low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.004, size=close.shape)))
volume = 500_000.0 * (1.0 + np.abs(rets) * 40.0)

df = pd.DataFrame(
    {
        "trade_date": np.repeat(dates, len(codes)),
        "ts_code": np.tile(codes, len(dates)),
        "open": open_.ravel(),
        "high": high.ravel(),
        "low": low.ravel(),
        "close": close.ravel(),
        "volume": volume.ravel(),
    }
)

with al.AlfarsLab.from_dataframe(
    df,
    cutoff=dates[-1],
    data_range=(dates[0], dates[-1]),
) as lab:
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
    bt = run.backtest
    print(f"Sharpe: {bt.sharpe:.2f} | CAGR: {bt.cagr:.2%} | MaxDD: {bt.max_drawdown:.2%}")

    audit = lab.audit_truncation(pipe, trunc_dates=[dates[len(dates) // 2]], tol=0.0)
    assert audit.passed and audit.max_abs_diff == 0.0
```

You can also evaluate any of the 450 built-in open-source factors (`"alpha158"`, `"alpha101_pv"`, `"alpha191_pv"`, or `"all"`) via `alfars.alpha_zoo.get_catalog(...)`, or browse persisted factor warehouse reports offline with `python -m alfars board --store-dir <dir>`.

## Explore by Goal

| Goal | What You Will Learn | Resources |
|---|---|---|
| **PIT Data & Factor Research** | Disclosure-date causality, custom expression DSL, 450 built-in Alpha Zoo signals, and walk-forward / online / LightGBM modeling | [PIT & Causality](https://github.com/EthanNOV56/alfa.rs/blob/master/docs/user-guide/pit-and-causality.md) · [Expression Engine](https://github.com/EthanNOV56/alfa.rs/blob/master/docs/user-guide/expression-engine.md) · [Alpha Modeling](https://github.com/EthanNOV56/alfa.rs/blob/master/docs/user-guide/alpha-modeling.md) |
| **Risk, Optimization & Execution** | Ledoit-Wolf / EWMA covariance, style neutralization, KKT / Clarabel QP / ERC books, and realistic Tier-1/Tier-2 compounding NAV or intraday LOB simulation | [Optimization & Risk](https://github.com/EthanNOV56/alfa.rs/blob/master/docs/user-guide/optimization-and-risk.md) · [Execution & Backtest](https://github.com/EthanNOV56/alfa.rs/blob/master/docs/user-guide/execution-and-backtest.md) |
| **Statistical Diagnostics & Tearsheets** | Rank IC & Newey-West HAC, BH/BY-FDR, DSR & CSCV-PBO multiple-testing governance, quantile spreads, and institutional PM tearsheets | [Diagnostics & Tearsheet](https://github.com/EthanNOV56/alfa.rs/blob/master/docs/user-guide/diagnostics-and-tearsheet.md) |
| **Examples, Oracles & Benchmarks** | Self-contained ETF & Alpha Zoo scripts, independent pure-Python mathematical reference oracles, and 4-way Python-vs-Rust benchmarks | [Examples](https://github.com/EthanNOV56/alfa.rs/blob/master/examples/README.md) · [Oracles](https://github.com/EthanNOV56/alfa.rs/blob/master/py-alfars/tests/oracles/README.md) · [Benchmarks](https://github.com/EthanNOV56/alfa.rs/blob/master/py-alfars/benches/README.md) |

> **Disclaimer**: Provided strictly for quantitative infrastructure engineering, academic research, and educational purposes. Nothing in this package constitutes investment advice or trading recommendations.

## License

Licensed under the **GNU Affero General Public License v3.0 (`AGPL-3.0-only`)** — see [LICENSE](https://github.com/EthanNOV56/alfa.rs/blob/master/LICENSE) and [NOTICE](https://github.com/EthanNOV56/alfa.rs/blob/master/NOTICE) on GitHub.

Personal, academic, and internal private research/trading use does **not** require disclosing your private factors, strategies, or datasets; if you wrap or integrate `alfa.rs` into a hosted platform, SaaS, or network service for external users, `AGPL-3.0-only` requires providing the complete Corresponding Source under the same license.

Historical releases published prior to this license change (`v0.5.0` and earlier) remain subject to the license under which they were originally distributed; all subsequent commits and releases are licensed exclusively under `AGPL-3.0-only`.
