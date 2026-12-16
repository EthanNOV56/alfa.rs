"""Example 02: End-to-End Simple ETF Rotation Strategy with `alfa.rs`.

Demonstrates the complete Rust-backed allocation pipeline:
  Public Factors (`alfars-expr`)
    -> Rank-Average Signal Blend (`BlendSpec`)
    -> Clarabel QP Portfolio Optimization (`BookSpec`: long-only, weight caps, L1 turnover penalty)
    -> Realistic Tier-2 (`tier="t2"`, compounding NAV) Account Backtest & PM Tearsheet (`ExecutionSpec`)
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

    mode_label = "[SYNTHETIC] FIXTURE" if args.synthetic else "PUBLIC AKSHARE ETFs"
    print(f"=== alfa.rs Simple Rotation Strategy ({mode_label}) ===")
    print(f"Range: {start_date} .. {end_date} ({len(dates)} trading days)")

    spec = al.DataSpec(primary=al.TableSource(parquet_path))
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

    with al.AlfarsLab.from_data_spec(
        spec,
        cutoff=end_date,
        data_range=(start_date, end_date),
    ) as lab:
        run = lab.run_pipeline(pipe)
        bt = run.backtest
        assert bt is not None, "Expected BacktestResult from Pipeline run"

        summary = bt.summary_dict()
        ts = bt.tearsheet()

        print("\n--- Strategy Performance Summary (Tier-2 Compounding NAV) ---")
        print(f"  {'CAGR':<24s}: {bt.cagr:.2%}" if bt.cagr is not None else f"  {'CAGR':<24s}: n/a")
        print(
            f"  {'Sharpe':<24s}: {bt.sharpe:.2f}"
            if bt.sharpe is not None
            else f"  {'Sharpe':<24s}: n/a"
        )
        print(
            f"  {'Max Drawdown':<24s}: {bt.max_drawdown:.2%}"
            if bt.max_drawdown is not None
            else f"  {'Max Drawdown':<24s}: n/a"
        )
        summary_rows = [
            ("Annualized Vol", "ann_vol", ".2%"),
            ("Calmar", "calmar", ".2f"),
            ("Total Return", "total_return", ".2%"),
            ("Avg Daily Turnover (1w)", "avg_daily_turnover_1way", ".4f"),
            ("Avg Daily Turnover (2w)", "avg_daily_turnover_2way", ".4f"),
        ]
        for label, key, fmt in summary_rows:
            val = summary.get(key)
            if isinstance(val, (int, float)):
                print(f"  {label:<24s}: {val:{fmt}}")

        print("\n--- PM Tearsheet Highlights (`bt.tearsheet()`) ---")
        tearsheet_rows = [
            ("Sortino", "sortino", ".2f"),
            ("Ulcer Index", "ulcer_index", ".4f"),
            ("CVaR 95% (1d)", "cvar_95", ".2%"),
            ("Worst Month", "worst_month", ".2%"),
            ("Monthly Win Rate", "monthly_win_rate", ".1%"),
            ("Max Underwater Days", "max_underwater_days", "d"),
            ("Mean Active Holdings", "holdings_mean", ".2f"),
            ("Ret / Turnover (bps)", "ret_per_turnover_bps", ".2f"),
        ]
        for label, key, fmt in tearsheet_rows:
            val = ts.get(key)
            if isinstance(val, (int, float)):
                print(f"  {label:<24s}: {val:{fmt}}")

        # Verify strict causality: truncating future bars cannot alter historical weights/signals
        mid_date = dates[len(dates) // 2]
        audit = lab.audit_truncation(pipe, trunc_dates=[mid_date], tol=0.0)
        print(f"\n--- Causality Audit (trunc_date={mid_date}, tol=0.0) ---")
        print(f"  Passed: {audit.passed} (max_diff={audit.max_abs_diff:.3e})")


if __name__ == "__main__":
    main()
