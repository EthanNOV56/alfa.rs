"""Example 02: End-to-End Simple ETF Rotation Strategy with `alfa.rs`.

Demonstrates the complete Rust-backed allocation pipeline:
  Public Factors (`alfars-expr`)
    -> Rank-Average Signal Blend (`BlendSpec`)
    -> Clarabel QP Portfolio Optimization (`BookSpec`: long-only, weight caps, L1 turnover penalty)
    -> Realistic Account Backtest (`ExecutionSpec`: fees, slippage, periodic rebalancing)
    -> Causality Audit (`lab.audit_truncation(..., tol=0.0)`)

Usage:
    python examples/02_simple_etf_rotation_strategy.py --synthetic
    python examples/02_simple_etf_rotation_strategy.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import alfars as al

SAMPLE_DIR = Path(__file__).resolve().parent / ".sample_data"


def resolve_sample_path(synthetic: bool) -> Path:
    path = SAMPLE_DIR / ("synthetic_daily.parquet" if synthetic else "etf_daily.parquet")
    if not path.exists():
        hint = " --synthetic" if synthetic else ""
        raise SystemExit(
            f"Sample dataset not found at {path}.\n"
            f"Generate/fetch it first with:\n  python examples/fetch_public_etfs.py{hint}"
        )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Simple public ETF rotation strategy demo.")
    parser.add_argument("--synthetic", action="store_true", help="Use offline synthetic fixture.")
    args = parser.parse_args()

    parquet_path = resolve_sample_path(args.synthetic)
    df = pd.read_parquet(parquet_path, columns=["trade_date"])
    dates = sorted(df["trade_date"].astype(str).unique())
    start_date, end_date = dates[0], dates[-1]

    mode_label = "SYNTHETIC FIXTURE" if args.synthetic else "PUBLIC AKSHARE ETFs"
    print(f"=== alfa.rs Simple Rotation Strategy ({mode_label}) ===")
    print(f"Range: {start_date} .. {end_date} ({len(dates)} trading days)")

    spec = al.DataSpec(primary=al.TableSource(parquet_path))
    lab = al.AlfarsLab.from_data_spec(
        spec,
        cutoff=end_date,
        data_range=(start_date, end_date),
    )

    # Simple, transparent 2-factor rotation: 60% 20d Momentum + 40% 20d Low-Volatility
    pipe = al.Pipeline(
        name="public_mom_lowvol_rotation",
        factors={
            "mom_20d": "cs_zscore(ts_delta(close, 20) / ts_delay(close, 20))",
            "low_vol_20d": "cs_zscore(-ts_std(ts_delta(close, 1) / ts_delay(close, 1), 20))",
        },
        blend=al.BlendSpec(
            method="rank_average",
            weights={"mom_20d": 0.60, "low_vol_20d": 0.40},
        ),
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
    assert bt is not None, "Expected BacktestResult from Pipeline run"

    print("\n--- Strategy Performance Summary ---")
    print(f"  CAGR         : {bt.cagr:.2%}" if bt.cagr is not None else "  CAGR         : n/a")
    print(f"  Sharpe       : {bt.sharpe:.2f}" if bt.sharpe is not None else "  Sharpe       : n/a")
    print(
        f"  Max Drawdown : {bt.max_drawdown:.2%}"
        if bt.max_drawdown is not None
        else "  Max Drawdown : n/a"
    )
    summary = bt.summary_dict()
    for key in ("ann_vol", "calmar", "avg_daily_turnover", "total_return"):
        if key in summary and summary[key] is not None:
            val = summary[key]
            print(f"  {key:<13s}: {val:.4f}" if isinstance(val, float) else f"  {key:<13s}: {val}")

    # Verify strict causality: truncating future bars cannot alter historical weights/signals
    mid_date = dates[len(dates) // 2]
    audit = lab.audit_truncation(pipe, trunc_dates=[mid_date], tol=0.0)
    print(f"\n--- Causality Audit (trunc_date={mid_date}, tol=0.0) ---")
    print(f"  Passed: {audit.passed} (max_diff={audit.max_abs_diff:.3e})")


if __name__ == "__main__":
    main()
