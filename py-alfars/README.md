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
    <img src="https://img.shields.io/pypi/v/alfars.svg?include_prereleases" alt="PyPI Latest Release"/>
  </a>
  <a href="https://pypi.org/project/alfars/">
    <img src="https://img.shields.io/pypi/pyversions/alfars.svg" alt="Python versions"/>
  </a>
  <a href="https://github.com/EthanNOV56/alfa.rs/blob/master/LICENSE">
    <img src="https://img.shields.io/badge/License-AGPL%20v3-blue.svg" alt="License: AGPL-3.0-only"/>
  </a>
</div>

<p align="center">
  <b>Docs</b>:
  <a href="https://github.com/EthanNOV56/alfa.rs/blob/master/docs/developer/architecture/overview.md">Architecture</a> ·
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

`alfars` (`alfa.rs`) is a quantitative research, portfolio optimization, and backtesting engine written in Rust with thin `PyO3` Python bindings. Write declarative factor expressions, optimization specs, and execution rules once in Python — they compile and execute through the same Rust core, eliminating backtest-to-research drift.

- **PIT-by-construction**: backward `AsofJoin`, disclosure-date `FundamentalAsofJoin`, typed `MissingReason` masks, durable session `cutoff`, and mechanical `audit_truncation(..., tol=0.0)`
- **Expression compiler**: checked AST → DAG parser with canonical CSE, warmup inference, and O(1)-amortized rolling & cross-sectional kernels
- **Convex optimization & book construction**: Ledoit-Wolf & EWMA covariance, dynamic-$K$ WLS style neutralization, lightweight Top-$K$/rank heuristics, exact KKT (`alfars.solve_kkt`), ERC risk budgeting, and native Clarabel linearly constrained convex QP (`ZeroConeT` + `NonnegativeConeT` only) with L1 turnover epigraph and hysteresis
- **Multi-book portfolio planning & realistic execution**: market-agnostic multi-sleeve blending (`alfars.blend_sleeves`), stateless MTM / deadzone / lot-rounding rebalance planning (`alfars.plan_portfolio_rebalance`), stateless T+1 matrix NAV (`alfars.evaluate_t1_nav`) and compounding NAV backtesting (`alfars.simulate_nav_backtest`: board lots, `greedy_topup`, `sqrt_impact`, brokerage-only `min_commission`, price-limit lockup, suspension freeze, sided fees), plus L1/L2 snapshot & FIFO MBO LOB replay
- **Ex-post diagnostics & multiple-testing governance**: stateless Rank IC & Newey-West/Bartlett HAC (`alfars.evaluate_rank_ic`), NaN-safe BH/BY FDR, Deflated Sharpe Ratio (DSR), and CSCV-PBO (`alfars.evaluate_multiple_testing`), quantile decile geometry & Patton-Timmermann MR stationary bootstrap, and PM tearsheets with strictly causal volatility regimes
- **Oracle-verified**: cross-checked against independent pure-Python mathematical reference oracles (`tests/oracles/`)
- **Arrow & NumPy interop**: zero-friction ingestion from Parquet, Pandas, Polars, and PyArrow

## Installation

Pre-release alpha wheels (Python 3.11–3.14, Linux `x86_64` `manylinux_2_28` & macOS `arm64`):

```sh
pip install --pre alfars
# or with uv
uv add --prerelease=allow alfars
```

> **Platform note**: `0.5.0` targets pre-built wheels for Linux (`x86_64`) and Apple Silicon macOS (`arm64`). Windows wheel support is planned once upstream `lightgbm3-sys` Windows `build.rs` compatibility is resolved.

Optional extras:

```sh
pip install --pre "alfars[interop]"  # polars, pandas, pyarrow
```

## Quickstart

```python
import alfars as al

lab = al.AlfarsLab.from_data_spec(
    al.DataSpec(primary=al.TableSource("etf_daily.parquet")),
    cutoff="2025-12-31",
    data_range=("2023-01-03", "2025-12-31"),
)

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
audit = lab.audit_truncation(pipe, trunc_dates=["2024-06-28"], tol=0.0)
assert audit.passed and audit.max_abs_diff == 0.0
```

> **Status (`0.5.0`)**: Active development of the 21-crate Rust workspace architecture (`ADR-006`–`ADR-016` — **100% L0 + L1 + 7/7 L2 Route B complete**, including 100% legacy-free `alfars-risk`, zero `statrs` workspace-wide, stateless `alfars.estimate_covariance`, `alfars.solve_kkt`, `alfars.blend_sleeves`, `alfars.plan_portfolio_rebalance`, `alfars.evaluate_t1_nav`, `alfars.simulate_nav_backtest`, `alfars.evaluate_rank_ic`, `alfars.evaluate_multiple_testing`, and independent pure-NumPy math oracles across all 7 L2 crates). See the [Engineering Workflow & Phase 2 Roadmap](https://github.com/EthanNOV56/alfa.rs/blob/master/docs/developer/architecture/engineering-workflow.md) on GitHub.
>
> **Disclaimer**: Provided strictly for quantitative infrastructure engineering, academic research, and educational purposes. Nothing in this package constitutes investment advice or trading recommendations.

## License

Licensed under the **GNU Affero General Public License v3.0 (`AGPL-3.0-only`)**. See [GitHub](https://github.com/EthanNOV56/alfa.rs) for `LICENSE` and `NOTICE`.

Personal, academic, and internal private research/trading use does **not** require disclosing your private factors or strategies; if you wrap or integrate `alfa.rs` into a hosted/network service for external users, AGPL-3.0 requires providing the Corresponding Source under the same license.
