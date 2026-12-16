"""Example 01: Public Factor Research & Cross-Sectional Diagnostics with `alfa.rs`.

Demonstrates:
  1. Loading a Parquet daily panel via declarative `DataSpec` + `AlfarsLab.from_data_spec`.
  2. Enforcing a mechanical research epoch cutoff (`cutoff=...`).
  3. Evaluating classic public benchmark factors in the Rust expression engine (`alfars-expr`).
  4. Running cross-sectional IC / Rank-IC / quantile spread diagnostics (`lab.backtest_quantiles_many`).

Usage:
    python examples/01_public_factor_research.py --synthetic
    python examples/01_public_factor_research.py   # uses examples/.sample_data/etf_daily.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import alfars as al

SAMPLE_DIR = Path(__file__).resolve().parent / ".sample_data"

PUBLIC_FACTORS: dict[str, str] = {
    # Classic 20-day price momentum
    "mom_20d": "cs_zscore(ts_delta(close, 20) / ts_delay(close, 20))",
    # Short-term 5-day mean reversion
    "rev_5d": "cs_zscore(-(ts_delta(close, 5) / ts_delay(close, 5)))",
    # 20-day low realized volatility anomaly
    "low_vol_20d": "cs_zscore(-ts_std(ts_delta(close, 1) / ts_delay(close, 1), 20))",
    # Volume-price correlation (WorldQuant Alpha101-style liquidity signal)
    "pv_corr_10d": "cs_zscore(-ts_corr(close, volume, 10))",
}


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
    parser = argparse.ArgumentParser(description="Public factor evaluation demo with alfa.rs.")
    parser.add_argument("--synthetic", action="store_true", help="Use offline synthetic fixture.")
    args = parser.parse_args()

    parquet_path = resolve_sample_path(args.synthetic)
    df = pd.read_parquet(parquet_path, columns=["trade_date"])
    dates = sorted(df["trade_date"].astype(str).unique())
    start_date, end_date = dates[0], dates[-1]

    mode_label = "[SYNTHETIC] FIXTURE" if args.synthetic else "PUBLIC AKSHARE ETFs"
    print(f"=== alfa.rs Public Factor Research ({mode_label}) ===")
    print(f"Dataset : {parquet_path.name} ({start_date} .. {end_date}, {len(dates)} trading days)")

    spec = al.DataSpec(primary=al.TableSource(parquet_path))
    with al.AlfarsLab.from_data_spec(
        spec,
        cutoff=end_date,
        data_range=(start_date, end_date),
    ) as lab:
        pipe = al.Pipeline(factors=PUBLIC_FACTORS)
        run = lab.run_pipeline(pipe)
        factors = run.factors
        print(f"Evaluated {len(factors)} public factors in Rust (`alfars-expr`).")

        q_reports = lab.backtest_quantiles_many(
            factors,
            groups=5,
            tradable=False,
            mr_bootstrap_reps=200,
            mr_seed=42,
        )
        summary = q_reports.summary_table()

    display_cols = [
        col
        for col in (
            "factor",
            "mean_ic",
            "ann_icir",
            "hac_t",
            "bh_q",
            "ls_ann_ret",
            "ls_sharpe",
            "top_sharpe",
            "mono",
            "mr_pvalue",
            "rank_autocorr",
        )
        if col in summary.columns
    ]
    print("\n--- Cross-Sectional Factor Diagnostics (5 Quantiles, MR Bootstrap = 200) ---")
    print(
        summary[display_cols].to_string(
            index=False,
            float_format=lambda v: f"{v:.4f}",
        )
    )


if __name__ == "__main__":
    main()
