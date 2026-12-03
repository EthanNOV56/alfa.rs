"""Fetch public A-share ETF daily bars via AkShare or generate an offline synthetic fixture.

Usage:
    # Live public ETF fetch via optional `akshare` (no API token required):
    python examples/fetch_public_etfs.py

    # Offline deterministic synthetic fixture (explicitly labeled synthetic, used in CI):
    python examples/fetch_public_etfs.py --synthetic
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

SAMPLE_DIR = Path(__file__).resolve().parent / ".sample_data"

# Liquid public A-share broad index / multi-asset ETF basket
PUBLIC_ETF_BASKET: dict[str, tuple[str, str]] = {
    "510300": ("510300.SH", "CSI 300 ETF"),
    "510500": ("510500.SH", "CSI 500 ETF"),
    "159915": ("159915.SZ", "ChiNext ETF"),
    "510050": ("510050.SH", "SSE 50 ETF"),
    "518880": ("518880.SH", "Gold ETF"),
    "511010": ("511010.SH", "Treasury Bond ETF"),
    "513100": ("513100.SH", "Nasdaq 100 ETF"),
    "513050": ("513050.SH", "China Internet ETF"),
    "512100": ("512100.SH", "CSI 1000 ETF"),
    "512880": ("512880.SH", "Securities ETF"),
    "512010": ("512010.SH", "Healthcare ETF"),
    "512690": ("512690.SH", "Consumer Staples ETF"),
}


def generate_synthetic_panel(
    out_path: Path,
    *,
    n_days: int = 360,
    n_assets: int = 24,
    start_date: str = "2023-01-03",
    seed: int = 42,
) -> Path:
    """Generate an explicitly synthetic deterministic multi-asset daily OHLCV Parquet panel."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range(start_date, periods=n_days)
    rng = np.random.default_rng(seed)

    # Multi-regime factor-driven synthetic price process (pure mathematical fixture)
    mkt_ret = rng.normal(0.0003, 0.010, size=n_days)
    betas = np.linspace(0.6, 1.4, n_assets)
    drifts = np.linspace(-0.0002, 0.0006, n_assets)
    vols = np.linspace(0.008, 0.022, n_assets)

    prices = np.zeros((n_days, n_assets), dtype=np.float64)
    prices[0] = np.linspace(1.5, 5.0, n_assets)
    for t in range(1, n_days):
        idio = rng.normal(drifts, vols)
        step = np.clip(betas * mkt_ret[t] + idio, -0.09, 0.09)
        prices[t] = prices[t - 1] * np.exp(step)

    rows: list[dict[str, object]] = []
    for t, day in enumerate(dates):
        d_str = day.strftime("%Y-%m-%d")
        for j in range(n_assets):
            code = f"51{j:04d}.SH"
            close_px = float(round(prices[t, j], 4))
            prev_close = float(round(prices[t - 1, j], 4)) if t > 0 else close_px
            open_px = float(round(prev_close * (1.0 + 0.25 * (close_px / prev_close - 1.0)), 4))
            high_px = float(round(max(open_px, close_px) * (1.0 + abs(rng.normal(0.0, 0.004))), 4))
            low_px = float(round(min(open_px, close_px) * (1.0 - abs(rng.normal(0.0, 0.004))), 4))
            vwap_px = float(round(0.25 * (open_px + high_px + low_px + close_px), 4))
            vol = float(round(500_000.0 * (1.0 + 0.5 * abs(close_px / prev_close - 1.0) * 100.0), 1))
            rows.append(
                {
                    "trade_date": d_str,
                    "ts_code": code,
                    "open": open_px,
                    "high": high_px,
                    "low": low_px,
                    "close": close_px,
                    "prev_close": prev_close,
                    "vwap": vwap_px,
                    "volume": vol,
                    "amount": float(round(vol * vwap_px, 2)),
                    "adj_factor": 1.0,
                }
            )

    df = pd.DataFrame(rows)
    df.to_parquet(out_path, index=False)
    print(
        f"[synthetic fixture] Wrote {len(df):,} rows ({n_assets} synthetic assets x {n_days} days) -> {out_path}"
    )
    return out_path


def fetch_akshare_etfs(
    out_path: Path,
    *,
    start_date: str = "20220101",
    end_date: str | None = None,
) -> Path:
    """Fetch public A-share ETF daily bars via AkShare (optional `demo` extra)."""
    try:
        import akshare as ak  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit(
            "Optional dependency `akshare` is not installed. Install with:\n"
            "  uv sync --extra interop --extra demo\n"
            "Or run offline with `--synthetic`."
        ) from exc

    end_ymd = end_date or dt.datetime.now(tz=dt.UTC).date().strftime("%Y%m%d")
    frames: list[pd.DataFrame] = []

    for raw_code, (ts_code, label) in PUBLIC_ETF_BASKET.items():
        print(f"Fetching {ts_code} ({label}) [{start_date}..{end_ymd}] via akshare...")
        raw = ak.fund_etf_hist_em(
            symbol=raw_code,
            period="daily",
            start_date=start_date,
            end_date=end_ymd,
            adjust="hfq",
        )
        if raw is None or raw.empty:
            print(f"  [warn] no rows returned for {ts_code}, skipping")
            continue

        frame = pd.DataFrame(
            {
                "trade_date": pd.to_datetime(raw["日期"]).dt.strftime("%Y-%m-%d"),
                "ts_code": ts_code,
                "open": pd.to_numeric(raw["开盘"], errors="coerce").astype("float64"),
                "high": pd.to_numeric(raw["最高"], errors="coerce").astype("float64"),
                "low": pd.to_numeric(raw["最低"], errors="coerce").astype("float64"),
                "close": pd.to_numeric(raw["收盘"], errors="coerce").astype("float64"),
                "volume": pd.to_numeric(raw["成交量"], errors="coerce").astype("float64"),
                "amount": pd.to_numeric(raw["成交额"], errors="coerce").astype("float64"),
            }
        ).sort_values("trade_date")
        frame["prev_close"] = frame["close"].shift(1).fillna(frame["open"])
        frame["vwap"] = np.where(
            frame["volume"] > 0.0,
            frame["amount"] / np.maximum(frame["volume"] * 100.0, 1.0),
            frame["close"],
        )
        # Keep VWAP bounded inside [low, high] in case of unit conventions
        frame["vwap"] = np.clip(frame["vwap"], frame["low"], frame["high"])
        frame["adj_factor"] = 1.0
        frames.append(frame)

    if not frames:
        raise SystemExit("No ETF data fetched from akshare; check network or run with --synthetic.")

    panel = pd.concat(frames, ignore_index=True).sort_values(["trade_date", "ts_code"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out_path, index=False)
    print(
        f"[akshare public ETFs] Wrote {len(panel):,} rows ({panel['ts_code'].nunique()} ETFs) -> {out_path}"
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare public ETF or synthetic sample Parquet for alfa.rs examples.")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate a deterministic synthetic multi-asset panel offline (no network required).",
    )
    parser.add_argument("--start", default="20220101", help="Start date YYYYMMDD for akshare mode.")
    parser.add_argument("--end", default=None, help="End date YYYYMMDD for akshare mode (default: today).")
    args = parser.parse_args()

    if args.synthetic:
        generate_synthetic_panel(SAMPLE_DIR / "synthetic_daily.parquet")
    else:
        fetch_akshare_etfs(SAMPLE_DIR / "etf_daily.parquet", start_date=args.start, end_date=args.end)


if __name__ == "__main__":
    main()
