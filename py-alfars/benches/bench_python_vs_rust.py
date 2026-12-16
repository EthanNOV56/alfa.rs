"""Reproducible end-to-end benchmark: `alfa.rs` (Rust/PyO3) vs. Pandas / NumPy / Polars.

Builds an identical deterministic synthetic panel (default: 500 instruments x 500 trading days)
and measures:
  1. Multi-factor expression evaluation (4 classic TS+CS factors: momentum, reversal, volatility,
     volume-price correlation + cross-sectional z-score) — `alfa.rs` Rust DAG engine vs.
     `pandas`, pure `numpy`, and optional `polars` (both E2E from Parquet and warm in-memory).
  2. End-to-end research pipeline (2 factors -> rank blend -> Clarabel QP optimization
     with L1 turnover penalty -> Tier-2 (`tier="t2"`, compounding NAV) account backtest).
  3. Truncation-invariance causality audit (`audit_truncation(..., tol=0.0)`).

Usage (from repository root):
    cd py-alfars && uv run maturin develop --release && cd ..
    uv run --project py-alfars --no-sync python py-alfars/benches/bench_python_vs_rust.py
"""

from __future__ import annotations

import argparse
import platform
import statistics
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import polars as pl
except ImportError:  # pragma: no cover - optional interop baseline
    pl = None

import alfars as al

FACTORS: dict[str, str] = {
    "mom_20d": "cs_zscore(ts_delta(close, 20) / ts_delay(close, 20))",
    "rev_5d": "cs_zscore(-(ts_delta(close, 5) / ts_delay(close, 5)))",
    "low_vol_20d": "cs_zscore(-ts_std(ts_delta(close, 1) / ts_delay(close, 1), 20))",
    "pv_corr_10d": "cs_zscore(-ts_corr(close, volume, 10))",
}


def make_panel(tmp_dir: Path, n_days: int, n_assets: int):
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2023-01-03", periods=n_days)
    symbols = [f"{600000 + i:06d}.SH" for i in range(n_assets)]

    log_rets = rng.normal(0.0002, 0.018, size=(n_days, n_assets))
    close = 10.0 * np.exp(np.cumsum(log_rets, axis=0))
    volume = rng.lognormal(mean=12.0, sigma=0.5, size=(n_days, n_assets))

    # Wide DataFrames for Pandas baseline
    close_df = pd.DataFrame(close, index=dates, columns=symbols)
    vol_df = pd.DataFrame(volume, index=dates, columns=symbols)

    # Long Parquet panel for alfa.rs DataSpec
    date_strs = np.repeat([d.strftime("%Y-%m-%d") for d in dates], n_assets)
    sym_col = np.tile(symbols, n_days)
    c_flat = close.ravel()
    v_flat = volume.ravel()
    long_df = pd.DataFrame(
        {
            "trade_date": date_strs,
            "ts_code": sym_col,
            "open": c_flat * 0.998,
            "high": c_flat * 1.012,
            "low": c_flat * 0.988,
            "close": c_flat,
            "volume": v_flat,
            "amount": c_flat * v_flat,
        }
    )
    parquet_path = tmp_dir / "bench_panel.parquet"
    long_df.to_parquet(parquet_path, index=False)
    return (
        parquet_path,
        dates[0].strftime("%Y-%m-%d"),
        dates[-1].strftime("%Y-%m-%d"),
        close_df,
        vol_df,
        close,
        volume,
    )


def pandas_eval_from_parquet(parquet_path: Path) -> dict[str, pd.DataFrame]:
    df = pd.read_parquet(parquet_path, columns=["trade_date", "ts_code", "close", "volume"])
    close_df = df.pivot(index="trade_date", columns="ts_code", values="close")
    vol_df = df.pivot(index="trade_date", columns="ts_code", values="volume")
    return pandas_eval_factors(close_df, vol_df)


def pandas_eval_factors(close_df: pd.DataFrame, vol_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    def cs_zscore(df: pd.DataFrame) -> pd.DataFrame:
        return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1, ddof=1), axis=0)

    ret1 = close_df.pct_change(1)
    mom20 = cs_zscore(close_df.pct_change(20))
    rev5 = cs_zscore(-close_df.pct_change(5))
    low_vol20 = cs_zscore(-ret1.rolling(20, min_periods=2).std(ddof=1))
    pv_corr10 = cs_zscore(-close_df.rolling(10, min_periods=2).corr(vol_df))
    return {
        "mom_20d": mom20,
        "rev_5d": rev5,
        "low_vol_20d": low_vol20,
        "pv_corr_10d": pv_corr10,
    }


def numpy_eval_factors(close: np.ndarray, volume: np.ndarray) -> dict[str, np.ndarray]:
    """Pure vectorized NumPy baseline over contiguous (T, N) float64 arrays."""
    t_len, n_cols = close.shape

    def cs_zscore(mat: np.ndarray) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            mean = np.nanmean(mat, axis=1, keepdims=True)
            std = np.nanstd(mat, axis=1, ddof=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(std > 0.0, (mat - mean) / std, np.nan)

    ret1 = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    ret1[1:] = close[1:] / close[:-1] - 1.0

    mom20 = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    if t_len > 20:
        mom20[20:] = close[20:] / close[:-20] - 1.0

    rev5 = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    if t_len > 5:
        rev5[5:] = -(close[5:] / close[:-5] - 1.0)

    low_vol20 = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    if t_len > 20:
        r1_win = np.lib.stride_tricks.sliding_window_view(ret1[1:], 20, axis=0)
        low_vol20[20:] = -r1_win.std(axis=2, ddof=1)

    pv_corr10 = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    if t_len >= 10:
        c_win = np.lib.stride_tricks.sliding_window_view(close, 10, axis=0)
        v_win = np.lib.stride_tricks.sliding_window_view(volume, 10, axis=0)
        cd = c_win - c_win.mean(axis=2, keepdims=True)
        vd = v_win - v_win.mean(axis=2, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            pv_corr10[9:] = -(
                np.sum(cd * vd, axis=2)
                / np.sqrt(np.sum(cd * cd, axis=2) * np.sum(vd * vd, axis=2))
            )

    return {
        "mom_20d": cs_zscore(mom20),
        "rev_5d": cs_zscore(rev5),
        "low_vol_20d": cs_zscore(low_vol20),
        "pv_corr_10d": cs_zscore(pv_corr10),
    }


def polars_eval_factors(df_sorted) -> object:
    """Cleanly staged Polars LazyFrame baseline (separate TS/CS stages, zero nested .over())."""
    assert pl is not None

    def cs_z(col: str):
        e = pl.col(col)
        return (e - e.mean().over("trade_date")) / e.std(ddof=1).over("trade_date")

    lf = (
        df_sorted.lazy()
        .with_columns(
            [
                pl.col("close").pct_change(1).over("ts_code").alias("_ret1"),
                pl.col("close").pct_change(20).over("ts_code").alias("_mom20"),
                (-pl.col("close").pct_change(5).over("ts_code")).alias("_rev5"),
                (
                    -pl.rolling_corr(
                        pl.col("close"), pl.col("volume"), window_size=10, min_samples=2
                    ).over("ts_code")
                ).alias("_pv10"),
            ]
        )
        .with_columns(
            [
                (-pl.col("_ret1").rolling_std(20, min_samples=2, ddof=1).over("ts_code")).alias(
                    "_lv20"
                ),
            ]
        )
        .select(
            [
                pl.col("trade_date"),
                pl.col("ts_code"),
                cs_z("_mom20").alias("mom_20d"),
                cs_z("_rev5").alias("rev_5d"),
                cs_z("_lv20").alias("low_vol_20d"),
                cs_z("_pv10").alias("pv_corr_10d"),
            ]
        )
    )
    return lf.collect()


def polars_eval_from_parquet(parquet_path: Path) -> object:
    assert pl is not None
    df_sorted = (
        pl.scan_parquet(parquet_path)
        .select(["trade_date", "ts_code", "close", "volume"])
        .sort(["ts_code", "trade_date"])
        .collect()
    )
    return polars_eval_factors(df_sorted)


def time_ms(fn, *, repeats: int) -> float:
    fn()  # warmup
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible alfa.rs vs Pandas/NumPy benchmark.")
    parser.add_argument("--days", type=int, default=500, help="Trading days (default: 500)")
    parser.add_argument("--assets", type=int, default=500, help="Instruments (default: 500)")
    parser.add_argument("--repeats", type=int, default=5, help="Timed repeats (default: 5)")
    args = parser.parse_args()

    cells = args.days * args.assets
    print(
        f"=== alfa.rs Benchmark [SYNTHETIC] ({args.assets} assets x {args.days} days = {cells:,} cells) ==="
    )
    print(f"Platform: {platform.system()} {platform.machine()} | Python {platform.python_version()}")

    with tempfile.TemporaryDirectory() as td:
        parquet_path, start_date, end_date, close_df, vol_df, close_np, vol_np = make_panel(
            Path(td), args.days, args.assets
        )
        lab = al.AlfarsLab.from_data_spec(
            al.DataSpec(primary=al.TableSource(parquet_path)),
            cutoff=end_date,
            data_range=(start_date, end_date),
        )

        # 1. Multi-factor expression evaluation (Cold E2E from Parquet & Warm in-memory)
        factor_pipe = al.Pipeline(factors=FACTORS)
        pd_e2e_ms = time_ms(lambda: pandas_eval_from_parquet(parquet_path), repeats=args.repeats)
        pd_mem_ms = time_ms(lambda: pandas_eval_factors(close_df, vol_df), repeats=args.repeats)
        np_mem_ms = time_ms(lambda: numpy_eval_factors(close_np, vol_np), repeats=args.repeats)
        rs_e2e_ms = time_ms(lambda: lab.run_pipeline(factor_pipe), repeats=args.repeats)
        rs_warm_ms = time_ms(lambda: lab.factor.eval_many_raw(FACTORS), repeats=args.repeats)

        pl_e2e_str = ""
        pl_mem_str = ""
        if pl is not None:
            pl_sorted = (
                pl.scan_parquet(parquet_path)
                .select(["trade_date", "ts_code", "close", "volume"])
                .sort(["ts_code", "trade_date"])
                .collect()
            )
            pl_e2e_ms = time_ms(lambda: polars_eval_from_parquet(parquet_path), repeats=args.repeats)
            pl_mem_ms = time_ms(lambda: polars_eval_factors(pl_sorted), repeats=args.repeats)
            pl_e2e_str = f" | Polars={pl_e2e_ms:6.1f} ms"
            pl_mem_str = f" | Polars={pl_mem_ms:6.1f} ms ({pl_mem_ms / rs_warm_ms:.2f}x)"

        e2e_speedup = pd_e2e_ms / rs_e2e_ms if rs_e2e_ms > 0 else float("inf")
        print(
            f"1a. 4-Factor Cold E2E (Parquet -> Panel -> 4 Factors): "
            f"Pandas={pd_e2e_ms:6.1f} ms{pl_e2e_str} | "
            f"alfa.rs={rs_e2e_ms:6.1f} ms (vs Pandas: {e2e_speedup:.2f}x)"
        )
        print(
            f"1b. 4-Factor Warm In-Memory Compute: "
            f"Pandas={pd_mem_ms:6.1f} ms ({pd_mem_ms / rs_warm_ms:.2f}x) | "
            f"NumPy={np_mem_ms:5.1f} ms ({np_mem_ms / rs_warm_ms:.2f}x){pl_mem_str} | "
            f"alfa.rs={rs_warm_ms:5.1f} ms"
        )

        # 2. Full allocation pipeline on a 50-asset rebalanceable subset (Clarabel QP + Tier-2 NAV)
        sub_days, sub_assets = 250, 50
        sub_dir = Path(td) / "sub"
        sub_dir.mkdir()
        sub_path, sub_s, sub_e, _, _, _, _ = make_panel(sub_dir, sub_days, sub_assets)
        with al.AlfarsLab.from_data_spec(
            al.DataSpec(primary=al.TableSource(sub_path)),
            cutoff=sub_e,
            data_range=(sub_s, sub_e),
        ) as sub_lab:
            full_pipe = al.Pipeline(
                name="bench_qp_t2",
                factors={"mom_20d": FACTORS["mom_20d"], "low_vol_20d": FACTORS["low_vol_20d"]},
                blend=al.BlendSpec(
                    method="rank_average", weights={"mom_20d": 0.6, "low_vol_20d": 0.4}
                ),
                optimizer=al.BookSpec(
                    solver="qp",
                    mode="long_only",
                    max_weight=0.10,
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
            qp_t2_ms = time_ms(lambda: sub_lab.run_pipeline(full_pipe), repeats=3)
            print(
                "2. End-to-End Pipeline "
                "(50 assets x 250 days, 2 factors -> Clarabel QP -> Tier-2 [t2] NAV): "
                f"{qp_t2_ms:6.1f} ms"
            )

            # 3. Mechanical causality audit (truncation invariance tol=0.0)
            mid_date = pd.bdate_range("2023-01-03", periods=sub_days)[sub_days // 2].strftime(
                "%Y-%m-%d"
            )
            audit_ms = time_ms(
                lambda: sub_lab.audit_truncation(full_pipe, trunc_dates=[mid_date], tol=0.0),
                repeats=3,
            )
            audit = sub_lab.audit_truncation(full_pipe, trunc_dates=[mid_date], tol=0.0)
            print(
                f"3. Truncation Causality Audit (tol=0.0): {audit_ms:6.1f} ms "
                f"(passed={audit.passed}, max_abs_diff={audit.max_abs_diff:.1e})"
            )


if __name__ == "__main__":
    main()
