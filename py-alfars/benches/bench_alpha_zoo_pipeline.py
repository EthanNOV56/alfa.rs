"""Comprehensive stage-by-stage benchmark & profiler for the `alfa.rs` Alpha Zoo pipeline.

Measures stage-by-stage `alfa.rs` performance and apples-to-apples Python ecosystem baselines
(`pandas`, `numpy`, `scipy`, and optional `scikit-learn` + `clarabel`) across panel scales:
  - Config A: Real public AkShare lake `.data/akshare` (955 x 30 = 28.6k cells, 431 factors)
  - Config B: Synthetic stress panel `T=500, N=500` (250k cells, 450 factors)
  - Config C: Synthetic full-market panel `T=500, N=1000` (500k cells, 450 factors)
  - Config D (optional `--include-n2000`): Synthetic `T=500, N=2000` (1.0M cells, key stages)

Stages profiled:
  1. Data load & panel assembly (`AlfarsLab.from_data_spec` + initial panel load)
  2. Factor evaluation by family (`eval_many_raw` vs `eval_many`, single-thread vs multi-thread,
     and idiomatic Pandas/NumPy Alpha158 baseline)
  3. Top-25 slowest individual factors + per-operator aggregation & isolated kernel microbench
     at `500 x 500`
  4. Equal-weight & rank-average composite synthesis (`lab.strat.preview` vs NumPy/SciPy)
  5. Covariance estimation (`estimate_covariance` vs `sklearn.covariance.LedoitWolf`) + rolling
     Clarabel QP & KKT across `N = 50, 100, 300, 500, 1000` (vs Python `sklearn` + dense `clarabel`)
  6. Tier-1 (`tier="t1"`) / Tier-2 (`tier="t2"`, compounding NAV) backtest (`evaluate_t1_nav`, `simulate_nav_backtest`, `lab.backtest`) &
     mechanical PIT causality audit (`audit_truncation(..., tol=0.0)`)

Usage:
    uv run --project py-alfars --no-sync python py-alfars/benches/bench_alpha_zoo_pipeline.py
    uv run --project py-alfars --no-sync python py-alfars/benches/bench_alpha_zoo_pipeline.py --only-qp
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import platform
import re
import statistics
import tempfile
import time
import warnings
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata

try:
    import polars as pl
except ImportError:  # pragma: no cover - optional benchmark baseline dep
    pl = None

try:
    import clarabel as _py_clarabel
    from sklearn.covariance import LedoitWolf as _SklearnLedoitWolf
except ImportError:  # pragma: no cover - optional benchmark baseline deps
    _py_clarabel = None
    _SklearnLedoitWolf = None

try:
    from threadpoolctl import threadpool_limits as _threadpool_limits
except ImportError:  # pragma: no cover - optional
    _threadpool_limits = None

import alfars as al
from alfars import alpha_zoo as az
from alfars.akshare import AkShareLake

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_LAKE = _REPO_ROOT / ".data" / "akshare"
_CALL_RE = re.compile(r"\b([a-z][a-z0-9_]*)\s*\(")

# Priority order for classifying a factor's dominant/heaviest operator family
_OP_PRIORITY: tuple[str, ...] = (
    "ts_regbeta",
    "ts_regresi",
    "ts_corr",
    "ts_cov",
    "ts_quantile",
    "ts_rank",
    "ts_decay_linear",
    "ts_decay_exp",
    "ts_slope",
    "ts_rsquare",
    "ts_resi",
    "ts_product",
    "ts_cumprod",
    "ts_cond_count",
    "ts_cond_sum",
    "group_neutralize",
    "sma",
    "ema",
    "ts_std",
    "ts_argmax",
    "ts_argmin",
    "ts_max",
    "ts_min",
    "ts_mean",
    "ts_sum",
    "cs_rank_pct",
    "cs_zscore",
    "cs_sum",
)


def time_ms(
    fn: Callable[[], Any],
    *,
    repeats: int = 3,
    single_run_cutoff_s: float = 15.0,
) -> tuple[float, Any, int]:
    """Return `(median_ms, last_result, timed_runs)` with 1 warmup unless first run > cutoff."""
    t0 = time.perf_counter()
    res = fn()
    first_s = time.perf_counter() - t0
    if first_s >= single_run_cutoff_s or repeats <= 1:
        return first_s * 1000.0, res, 1
    samples = []
    for _ in range(repeats):
        t_start = time.perf_counter()
        res = fn()
        samples.append((time.perf_counter() - t_start) * 1000.0)
    return statistics.median(samples), res, repeats


def _deduplicate_catalog(catalog: dict[str, str]) -> dict[str, str]:
    seen: set[str] = set()
    out: dict[str, str] = {}
    for name, expr in catalog.items():
        if expr not in seen:
            seen.add(expr)
            out[name] = expr
    return out


def _dominant_operator(expr: str) -> str:
    ops = set(_CALL_RE.findall(expr))
    for candidate in _OP_PRIORITY:
        if candidate in ops:
            return candidate
    return "elementwise"


def _make_synthetic_panel(
    tmp_dir: Path,
    *,
    n_days: int,
    n_assets: int,
    seed: int = 20261213,
    with_wide_dfs: bool = False,
) -> dict[str, Any]:
    """Generate a deterministic synthetic OHLCV + benchmark + industry + cap Parquet panel."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]
    symbols = [f"{600000 + i:06d}.SH" for i in range(n_assets)]

    bench_rets = rng.normal(0.0002, 0.011, size=n_days)
    bench_close = 3500.0 * np.exp(np.cumsum(bench_rets))
    bench_open = bench_close * np.exp(rng.normal(0.0, 0.004, size=n_days))

    betas = rng.uniform(0.65, 1.35, size=n_assets)
    idio = rng.normal(0.0001, 0.018, size=(n_days, n_assets))
    stock_rets = bench_rets[:, None] * betas[None, :] + idio

    base_px = rng.uniform(8.0, 120.0, size=n_assets)
    close = base_px[None, :] * np.exp(np.cumsum(stock_rets, axis=0))
    open_px = close * np.exp(rng.normal(0.0, 0.006, size=(n_days, n_assets)))
    body_hi = np.maximum(open_px, close)
    body_lo = np.minimum(open_px, close)
    high = body_hi * (1.0 + rng.uniform(0.002, 0.022, size=(n_days, n_assets)))
    low = body_lo * (1.0 - rng.uniform(0.002, 0.022, size=(n_days, n_assets)))
    vwap = low + rng.uniform(0.25, 0.75, size=(n_days, n_assets)) * (high - low)
    volume = rng.lognormal(mean=13.5, sigma=0.45, size=(n_days, n_assets))
    amount = vwap * volume
    prev_close = np.empty_like(close)
    prev_close[0] = base_px
    prev_close[1:] = close[:-1]

    shares_out = rng.uniform(5e7, 9e8, size=n_assets)
    cap = close * shares_out[None, :]
    industry_codes = np.array([(j % 28) + 1 for j in range(n_assets)], dtype=np.float64)
    industry = np.broadcast_to(industry_codes[None, :], (n_days, n_assets)).copy()

    stock_path = tmp_dir / f"synth_{n_days}x{n_assets}_stocks.parquet"
    stock_df = pd.DataFrame(
        {
            "trade_date": np.repeat(date_strs, n_assets),
            "ts_code": np.tile(symbols, n_days),
            "open": open_px.ravel(),
            "high": high.ravel(),
            "low": low.ravel(),
            "close": close.ravel(),
            "prev_close": prev_close.ravel(),
            "volume": volume.ravel(),
            "amount": amount.ravel(),
            "vwap": vwap.ravel(),
            "cap": cap.ravel(),
            "industry": industry.ravel(),
        }
    )
    stock_df.to_parquet(stock_path, index=False)

    bench_path = tmp_dir / f"synth_{n_days}x{n_assets}_bench.parquet"
    pd.DataFrame(
        {
            "trade_date": date_strs,
            "benchmark_open": bench_open,
            "benchmark_close": bench_close,
        }
    ).to_parquet(bench_path, index=False)

    spec = al.DataSpec(
        primary=al.TableSource(stock_path),
        joins=[
            al.DateAsofJoin(
                al.TableSource(bench_path, key="", date_col="trade_date"),
                event_date="trade_date",
                fields=["benchmark_open", "benchmark_close"],
                date_offset_days=0,
            )
        ],
    )

    wide: dict[str, pd.DataFrame] | None = None
    if with_wide_dfs:
        wide = {
            "open": pd.DataFrame(open_px, index=dates, columns=symbols),
            "high": pd.DataFrame(high, index=dates, columns=symbols),
            "low": pd.DataFrame(low, index=dates, columns=symbols),
            "close": pd.DataFrame(close, index=dates, columns=symbols),
            "vwap": pd.DataFrame(vwap, index=dates, columns=symbols),
            "volume": pd.DataFrame(volume, index=dates, columns=symbols),
        }

    return {
        "spec": spec,
        "stock_path": stock_path,
        "dates": date_strs,
        "symbols": symbols,
        "start": date_strs[0],
        "end": date_strs[-1],
        "wide": wide,
        "close": close,
        "vwap": vwap,
        "returns": stock_rets,
    }


def _pandas_eval_alpha158_full(wide: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Idiomatic vectorized Pandas/NumPy baseline evaluating all 158 Qlib Alpha158 factors."""
    o = wide["open"]
    h = wide["high"]
    l_px = wide["low"]
    c = wide["close"]
    vw = wide["vwap"]
    v = wide["volume"]
    eps = 1e-12
    c_eps = c + eps
    o_eps = o + eps
    hl_eps = (h - l_px) + eps
    v_eps = v + eps
    out: dict[str, pd.DataFrame] = {}

    # 9 KBAR + 4 PRICE
    body_hi = np.maximum(o, c)
    body_lo = np.minimum(o, c)
    out["KMID"] = (c - o) / o_eps
    out["KLEN"] = (h - l_px) / o_eps
    out["KMID2"] = (c - o) / hl_eps
    out["KUP"] = (h - body_hi) / o_eps
    out["KUP2"] = (h - body_hi) / hl_eps
    out["KLOW"] = (body_lo - l_px) / o_eps
    out["KLOW2"] = (body_lo - l_px) / hl_eps
    out["KSFT"] = (2.0 * c - h - l_px) / o_eps
    out["KSFT2"] = (2.0 * c - h - l_px) / hl_eps
    out["OPEN0"] = o / c_eps
    out["HIGH0"] = h / c_eps
    out["LOW0"] = l_px / c_eps
    out["VWAP0"] = vw / c_eps

    # Precompute common shifted/diff series (fair idiomatic CSE in Pandas)
    c_prev = c.shift(1)
    v_prev = v.shift(1)
    c_diff = c - c_prev
    v_diff = v - v_prev
    c_up = (c > c_prev).astype(np.float64)
    c_dn = (c < c_prev).astype(np.float64)
    c_pos = c_diff.clip(lower=0.0)
    c_neg = (-c_diff).clip(lower=0.0)
    c_abs = c_diff.abs()
    v_pos = v_diff.clip(lower=0.0)
    v_neg = (-v_diff).clip(lower=0.0)
    v_abs = v_diff.abs()
    log_v = np.log(v + 1.0)
    c_rat = c / (c_prev + eps)
    log_v_rat = np.log(v / (v_prev + eps) + 1.0)
    wv_series = (c_rat - 1.0).abs() * v

    c_np = c.to_numpy(dtype=np.float64)
    h_np = h.to_numpy(dtype=np.float64)
    l_np = l_px.to_numpy(dtype=np.float64)
    t_len, n_cols = c_np.shape

    for w in (5, 10, 20, 30, 60):
        out[f"ROC{w}"] = c.shift(w) / c_eps
        out[f"MA{w}"] = c.rolling(w, min_periods=1).mean() / c_eps
        out[f"STD{w}"] = c.rolling(w, min_periods=2).std(ddof=1) / c_eps

        # Vectorized rolling OLS (slope, rsquare, resi) via NumPy sliding_window_view
        slope_arr = np.full((t_len, n_cols), np.nan, dtype=np.float64)
        rsqr_arr = np.full((t_len, n_cols), np.nan, dtype=np.float64)
        resi_arr = np.full((t_len, n_cols), np.nan, dtype=np.float64)
        argmax_arr = np.full((t_len, n_cols), np.nan, dtype=np.float64)
        argmin_arr = np.full((t_len, n_cols), np.nan, dtype=np.float64)
        if t_len >= w:
            x_idx = np.arange(w, dtype=np.float64)
            x_mean = x_idx.mean()
            xd = x_idx - x_mean
            sxx = float(np.dot(xd, xd))
            c_win = np.lib.stride_tricks.sliding_window_view(c_np, w, axis=0)  # (T-w+1, N, w)
            y_mean = c_win.mean(axis=2)
            yd = c_win - y_mean[:, :, None]
            sxy = np.tensordot(yd, xd, axes=([2], [0]))
            syy = np.sum(yd * yd, axis=2)
            b1 = sxy / sxx
            b0 = y_mean - b1 * x_mean
            slope_arr[w - 1 :] = b1
            with np.errstate(divide="ignore", invalid="ignore"):
                rsqr_arr[w - 1 :] = np.where(syy > 0.0, (sxy * sxy) / (sxx * syy), np.nan)
            resi_arr[w - 1 :] = c_np[w - 1 :] - (b0 + b1 * (w - 1))

            h_win = np.lib.stride_tricks.sliding_window_view(h_np, w, axis=0)
            l_win = np.lib.stride_tricks.sliding_window_view(l_np, w, axis=0)
            argmax_arr[w - 1 :] = (w - 1 - np.argmax(h_win[:, :, ::-1], axis=2)) / float(w)
            argmin_arr[w - 1 :] = (w - 1 - np.argmin(l_win[:, :, ::-1], axis=2)) / float(w)

        out[f"BETA{w}"] = pd.DataFrame(slope_arr, index=c.index, columns=c.columns) / c_eps
        out[f"RSQR{w}"] = pd.DataFrame(rsqr_arr, index=c.index, columns=c.columns)
        out[f"RESI{w}"] = pd.DataFrame(resi_arr, index=c.index, columns=c.columns) / c_eps

        rmax = h.rolling(w, min_periods=1).max()
        rmin = l_px.rolling(w, min_periods=1).min()
        out[f"MAX{w}"] = rmax / c_eps
        out[f"MIN{w}"] = rmin / c_eps
        out[f"QTLU{w}"] = c.rolling(w, min_periods=1).quantile(0.8) / c_eps
        out[f"QTLD{w}"] = c.rolling(w, min_periods=1).quantile(0.2) / c_eps
        out[f"RANK{w}"] = c.rolling(w, min_periods=1).rank(pct=True)
        out[f"RSV{w}"] = (c - rmin) / (rmax - rmin + eps)
        out[f"IMAX{w}"] = pd.DataFrame(argmax_arr, index=c.index, columns=c.columns)
        out[f"IMIN{w}"] = pd.DataFrame(argmin_arr, index=c.index, columns=c.columns)
        out[f"IMXD{w}"] = out[f"IMAX{w}"] - out[f"IMIN{w}"]

        out[f"CORR{w}"] = c.rolling(w, min_periods=2).corr(log_v)
        out[f"CORD{w}"] = c_rat.rolling(w, min_periods=2).corr(log_v_rat)

        cntp = c_up.rolling(w, min_periods=1).mean()
        cntn = c_dn.rolling(w, min_periods=1).mean()
        out[f"CNTP{w}"] = cntp
        out[f"CNTN{w}"] = cntn
        out[f"CNTD{w}"] = cntp - cntn

        sump = c_pos.rolling(w, min_periods=1).sum()
        sumn = c_neg.rolling(w, min_periods=1).sum()
        suma = c_abs.rolling(w, min_periods=1).sum() + eps
        out[f"SUMP{w}"] = sump / suma
        out[f"SUMN{w}"] = sumn / suma
        out[f"SUMD{w}"] = (sump - sumn) / suma

        out[f"VMA{w}"] = v.rolling(w, min_periods=1).mean() / v_eps
        out[f"VSTD{w}"] = v.rolling(w, min_periods=2).std(ddof=1) / v_eps
        out[f"WVMA{w}"] = wv_series.rolling(w, min_periods=2).std(ddof=1) / (
            wv_series.rolling(w, min_periods=1).mean() + eps
        )

        vsump = v_pos.rolling(w, min_periods=1).sum()
        vsumn = v_neg.rolling(w, min_periods=1).sum()
        vsuma = v_abs.rolling(w, min_periods=1).sum() + eps
        out[f"VSUMP{w}"] = vsump / vsuma
        out[f"VSUMN{w}"] = vsumn / vsuma
        out[f"VSUMD{w}"] = (vsump - vsumn) / vsuma

    return out


def _pandas_eval_alpha158_from_parquet(parquet_path: Path) -> dict[str, pd.DataFrame]:
    cols = ["trade_date", "ts_code", "open", "high", "low", "close", "vwap", "volume"]
    df = pd.read_parquet(parquet_path, columns=cols)
    wide = {
        col: df.pivot(index="trade_date", columns="ts_code", values=col)
        for col in ("open", "high", "low", "close", "vwap", "volume")
    }
    return _pandas_eval_alpha158_full(wide)


def _numpy_eval_alpha158_full(arrs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Pure vectorized NumPy Alpha158 baseline over contiguous (T, N) float64 arrays."""
    o = arrs["open"]
    h = arrs["high"]
    l_px = arrs["low"]
    c = arrs["close"]
    vw = arrs["vwap"]
    v = arrs["volume"]
    t_len, n_cols = c.shape
    eps = 1e-12
    c_eps = c + eps
    o_eps = o + eps
    hl_eps = (h - l_px) + eps
    v_eps = v + eps
    out: dict[str, np.ndarray] = {}

    body_hi = np.maximum(o, c)
    body_lo = np.minimum(o, c)
    out["KMID"] = (c - o) / o_eps
    out["KLEN"] = (h - l_px) / o_eps
    out["KMID2"] = (c - o) / hl_eps
    out["KUP"] = (h - body_hi) / o_eps
    out["KUP2"] = (h - body_hi) / hl_eps
    out["KLOW"] = (body_lo - l_px) / o_eps
    out["KLOW2"] = (body_lo - l_px) / hl_eps
    out["KSFT"] = (2.0 * c - h - l_px) / o_eps
    out["KSFT2"] = (2.0 * c - h - l_px) / hl_eps
    out["OPEN0"] = o / c_eps
    out["HIGH0"] = h / c_eps
    out["LOW0"] = l_px / c_eps
    out["VWAP0"] = vw / c_eps

    def _shift(x: np.ndarray, k: int) -> np.ndarray:
        res = np.full_like(x, np.nan)
        if k < t_len:
            res[k:] = x[:-k]
        return res

    def _prefix_sum(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fin = np.isfinite(x)
        x0 = np.where(fin, x, 0.0)
        cs = np.zeros((t_len + 1, n_cols), dtype=np.float64)
        np.cumsum(x0, axis=0, out=cs[1:])
        cn = np.zeros((t_len + 1, n_cols), dtype=np.int64)
        np.cumsum(fin, axis=0, out=cn[1:])
        return cs, cn

    def _roll_sum_from_cs(
        cs: np.ndarray, cn: np.ndarray, w: int
    ) -> tuple[np.ndarray, np.ndarray]:
        idx = np.arange(1, t_len + 1)
        lo = np.maximum(0, idx - w)
        return cs[idx] - cs[lo], cn[idx] - cn[lo]

    c_prev = _shift(c, 1)
    v_prev = _shift(v, 1)
    c_diff = c - c_prev
    v_diff = v - v_prev
    c_up = (c > c_prev).astype(np.float64)
    c_dn = (c < c_prev).astype(np.float64)
    c_pos = np.maximum(c_diff, 0.0)
    c_neg = np.maximum(-c_diff, 0.0)
    c_abs = np.abs(c_diff)
    v_pos = np.maximum(v_diff, 0.0)
    v_neg = np.maximum(-v_diff, 0.0)
    v_abs = np.abs(v_diff)
    log_v = np.log(v + 1.0)
    c_rat = c / (c_prev + eps)
    log_v_rat = np.log(v / (v_prev + eps) + 1.0)
    wv_series = np.abs(c_rat - 1.0) * v

    cs_c, cn_c = _prefix_sum(c)
    cs_v, cn_v = _prefix_sum(v)
    cs_up, cn_up = _prefix_sum(c_up)
    cs_dn, cn_dn = _prefix_sum(c_dn)
    cs_cpos, cn_cpos = _prefix_sum(c_pos)
    cs_cneg, cn_cneg = _prefix_sum(c_neg)
    cs_cabs, cn_cabs = _prefix_sum(c_abs)
    cs_vpos, cn_vpos = _prefix_sum(v_pos)
    cs_vneg, cn_vneg = _prefix_sum(v_neg)
    cs_vabs, cn_vabs = _prefix_sum(v_abs)
    cs_wv, cn_wv = _prefix_sum(wv_series)

    for w in (5, 10, 20, 30, 60):
        out[f"ROC{w}"] = _shift(c, w) / c_eps
        s_c, n_c = _roll_sum_from_cs(cs_c, cn_c, w)
        out[f"MA{w}"] = (s_c / np.maximum(n_c, 1)) / c_eps
        s_v, n_v = _roll_sum_from_cs(cs_v, cn_v, w)
        out[f"VMA{w}"] = (s_v / np.maximum(n_v, 1)) / v_eps

        std_c = np.full((t_len, n_cols), np.nan, dtype=np.float64)
        std_v = np.full((t_len, n_cols), np.nan, dtype=np.float64)
        std_wv = np.full((t_len, n_cols), np.nan, dtype=np.float64)
        slope_arr = np.full((t_len, n_cols), np.nan, dtype=np.float64)
        rsqr_arr = np.full((t_len, n_cols), np.nan, dtype=np.float64)
        resi_arr = np.full((t_len, n_cols), np.nan, dtype=np.float64)
        rmax_arr = np.full((t_len, n_cols), np.nan, dtype=np.float64)
        rmin_arr = np.full((t_len, n_cols), np.nan, dtype=np.float64)
        qtlu_arr = np.full((t_len, n_cols), np.nan, dtype=np.float64)
        qtld_arr = np.full((t_len, n_cols), np.nan, dtype=np.float64)
        rank_arr = np.full((t_len, n_cols), np.nan, dtype=np.float64)
        argmax_arr = np.full((t_len, n_cols), np.nan, dtype=np.float64)
        argmin_arr = np.full((t_len, n_cols), np.nan, dtype=np.float64)
        corr_arr = np.full((t_len, n_cols), np.nan, dtype=np.float64)
        cord_arr = np.full((t_len, n_cols), np.nan, dtype=np.float64)

        if t_len >= w:
            x_idx = np.arange(w, dtype=np.float64)
            x_mean = x_idx.mean()
            xd = x_idx - x_mean
            sxx = float(np.dot(xd, xd))

            c_win = np.lib.stride_tricks.sliding_window_view(c, w, axis=0)
            y_mean = c_win.mean(axis=2)
            yd = c_win - y_mean[:, :, None]
            syy = np.sum(yd * yd, axis=2)
            std_c[w - 1 :] = np.sqrt(syy / (w - 1))
            sxy = np.tensordot(yd, xd, axes=([2], [0]))
            b1 = sxy / sxx
            b0 = y_mean - b1 * x_mean
            slope_arr[w - 1 :] = b1
            with np.errstate(divide="ignore", invalid="ignore"):
                rsqr_arr[w - 1 :] = np.where(syy > 0.0, (sxy * sxy) / (sxx * syy), np.nan)
            resi_arr[w - 1 :] = c[w - 1 :] - (b0 + b1 * (w - 1))

            qs = np.quantile(c_win, [0.8, 0.2], axis=2)
            qtlu_arr[w - 1 :] = qs[0]
            qtld_arr[w - 1 :] = qs[1]

            cur = c_win[:, :, -1:]
            lt = np.sum(c_win < cur, axis=2)
            le = np.sum(c_win <= cur, axis=2)
            rank_arr[w - 1 :] = 0.5 * (lt + le + 1.0) / float(w)

            h_win = np.lib.stride_tricks.sliding_window_view(h, w, axis=0)
            l_win = np.lib.stride_tricks.sliding_window_view(l_px, w, axis=0)
            rmax_arr[w - 1 :] = h_win.max(axis=2)
            rmin_arr[w - 1 :] = l_win.min(axis=2)
            argmax_arr[w - 1 :] = (w - 1 - np.argmax(h_win[:, :, ::-1], axis=2)) / float(w)
            argmin_arr[w - 1 :] = (w - 1 - np.argmin(l_win[:, :, ::-1], axis=2)) / float(w)

            lv_win = np.lib.stride_tricks.sliding_window_view(log_v, w, axis=0)
            lvd = lv_win - lv_win.mean(axis=2, keepdims=True)
            s_lv = np.sum(lvd * lvd, axis=2)
            with np.errstate(divide="ignore", invalid="ignore"):
                corr_arr[w - 1 :] = np.sum(yd * lvd, axis=2) / np.sqrt(syy * s_lv)

            if t_len > w:
                cr_win = np.lib.stride_tricks.sliding_window_view(c_rat[1:], w, axis=0)
                lvr_win = np.lib.stride_tricks.sliding_window_view(log_v_rat[1:], w, axis=0)
                crd = cr_win - cr_win.mean(axis=2, keepdims=True)
                lvrd = lvr_win - lvr_win.mean(axis=2, keepdims=True)
                with np.errstate(divide="ignore", invalid="ignore"):
                    cord_arr[w:] = np.sum(crd * lvrd, axis=2) / np.sqrt(
                        np.sum(crd * crd, axis=2) * np.sum(lvrd * lvrd, axis=2)
                    )

            v_win = np.lib.stride_tricks.sliding_window_view(v, w, axis=0)
            std_v[w - 1 :] = v_win.std(axis=2, ddof=1)
            if t_len > w:
                wv_win = np.lib.stride_tricks.sliding_window_view(wv_series[1:], w, axis=0)
                std_wv[w:] = wv_win.std(axis=2, ddof=1)

        out[f"STD{w}"] = std_c / c_eps
        out[f"BETA{w}"] = slope_arr / c_eps
        out[f"RSQR{w}"] = rsqr_arr
        out[f"RESI{w}"] = resi_arr / c_eps
        out[f"MAX{w}"] = rmax_arr / c_eps
        out[f"MIN{w}"] = rmin_arr / c_eps
        out[f"QTLU{w}"] = qtlu_arr / c_eps
        out[f"QTLD{w}"] = qtld_arr / c_eps
        out[f"RANK{w}"] = rank_arr
        out[f"RSV{w}"] = (c - rmin_arr) / (rmax_arr - rmin_arr + eps)
        out[f"IMAX{w}"] = argmax_arr
        out[f"IMIN{w}"] = argmin_arr
        out[f"IMXD{w}"] = argmax_arr - argmin_arr
        out[f"CORR{w}"] = corr_arr
        out[f"CORD{w}"] = cord_arr

        s_up, n_up = _roll_sum_from_cs(cs_up, cn_up, w)
        s_dn, n_dn = _roll_sum_from_cs(cs_dn, cn_dn, w)
        cntp = s_up / np.maximum(n_up, 1)
        cntn = s_dn / np.maximum(n_dn, 1)
        out[f"CNTP{w}"] = cntp
        out[f"CNTN{w}"] = cntn
        out[f"CNTD{w}"] = cntp - cntn

        sump, _ = _roll_sum_from_cs(cs_cpos, cn_cpos, w)
        sumn, _ = _roll_sum_from_cs(cs_cneg, cn_cneg, w)
        suma, _ = _roll_sum_from_cs(cs_cabs, cn_cabs, w)
        suma = suma + eps
        out[f"SUMP{w}"] = sump / suma
        out[f"SUMN{w}"] = sumn / suma
        out[f"SUMD{w}"] = (sump - sumn) / suma

        out[f"VSTD{w}"] = std_v / v_eps
        s_wv, n_wv = _roll_sum_from_cs(cs_wv, cn_wv, w)
        out[f"WVMA{w}"] = std_wv / (s_wv / np.maximum(n_wv, 1) + eps)

        vsump, _ = _roll_sum_from_cs(cs_vpos, cn_vpos, w)
        vsumn, _ = _roll_sum_from_cs(cs_vneg, cn_vneg, w)
        vsuma, _ = _roll_sum_from_cs(cs_vabs, cn_vabs, w)
        vsuma = vsuma + eps
        out[f"VSUMP{w}"] = vsump / vsuma
        out[f"VSUMN{w}"] = vsumn / vsuma
        out[f"VSUMD{w}"] = (vsump - vsumn) / vsuma

    return out


def _polars_eval_alpha158_full(df_sorted: Any) -> tuple[Any, list[Any]]:
    """Fastest native-Rust Polars Alpha158 over long panel pre-sorted by (ts_code, trade_date)
    with zero Python UDFs (`group_by + explode` + native `rolling(arg_max/arg_min)`)."""
    assert pl is not None
    eps = 1e-12
    o, h, l_px, c, vw, v = (
        pl.col(k) for k in ("open", "high", "low", "close", "vwap", "volume")
    )
    lf = df_sorted.lazy().with_columns(
        [
            (c + eps).alias("_c_eps"),
            (o + eps).alias("_o_eps"),
            (h - l_px + eps).alias("_hl_eps"),
            (v + eps).alias("_v_eps"),
            pl.max_horizontal(o, c).alias("_body_hi"),
            pl.min_horizontal(o, c).alias("_body_lo"),
            (v + 1.0).log().alias("_log_v"),
        ]
    )
    c_eps = pl.col("_c_eps")
    o_eps = pl.col("_o_eps")
    hl_eps = pl.col("_hl_eps")
    v_eps = pl.col("_v_eps")

    agg_exprs = [
        ((c - o) / o_eps).alias("KMID"),
        ((h - l_px) / o_eps).alias("KLEN"),
        ((c - o) / hl_eps).alias("KMID2"),
        ((h - pl.col("_body_hi")) / o_eps).alias("KUP"),
        ((h - pl.col("_body_hi")) / hl_eps).alias("KUP2"),
        ((pl.col("_body_lo") - l_px) / o_eps).alias("KLOW"),
        ((pl.col("_body_lo") - l_px) / hl_eps).alias("KLOW2"),
        ((2.0 * c - h - l_px) / o_eps).alias("KSFT"),
        ((2.0 * c - h - l_px) / hl_eps).alias("KSFT2"),
        (o / c_eps).alias("OPEN0"),
        (h / c_eps).alias("HIGH0"),
        (l_px / c_eps).alias("LOW0"),
        (vw / c_eps).alias("VWAP0"),
    ]

    c_prev = c.shift(1)
    v_prev = v.shift(1)
    c_diff = c - c_prev
    v_diff = v - v_prev
    c_up = (c > c_prev).cast(pl.Float64)
    c_dn = (c < c_prev).cast(pl.Float64)
    c_pos = c_diff.clip(lower_bound=0.0)
    c_neg = (-c_diff).clip(lower_bound=0.0)
    c_abs = c_diff.abs()
    v_pos = v_diff.clip(lower_bound=0.0)
    v_neg = (-v_diff).clip(lower_bound=0.0)
    v_abs = v_diff.abs()
    c_rat = c / (c_prev + eps)
    log_v_rat = ((v / (v_prev + eps)) + 1.0).log()
    wv = (c_rat - 1.0).abs() * v

    for w in (5, 10, 20, 30, 60):
        x_mean = 0.5 * (w - 1)
        xd = [float(k) - x_mean for k in range(w)]
        sxx = sum(d * d for d in xd)
        c_ma = c.rolling_mean(w, min_samples=1)
        c_var = c.rolling_var(w, min_samples=2, ddof=1)
        sxy = c.rolling_sum(w, weights=xd, min_samples=w)
        syy = c_var * float(w - 1)
        b1 = sxy / sxx
        b0 = c_ma - b1 * x_mean
        rsqr = pl.when(syy > 0.0).then((sxy * sxy) / (sxx * syy)).otherwise(None)
        resi = c - (b0 + b1 * float(w - 1))
        rmax = h.rolling_max(w, min_samples=1)
        rmin = l_px.rolling_min(w, min_samples=1)
        cntp = c_up.rolling_mean(w, min_samples=1)
        cntn = c_dn.rolling_mean(w, min_samples=1)
        sump = c_pos.rolling_sum(w, min_samples=1)
        sumn = c_neg.rolling_sum(w, min_samples=1)
        suma = c_abs.rolling_sum(w, min_samples=1) + eps
        vsump = v_pos.rolling_sum(w, min_samples=1)
        vsumn = v_neg.rolling_sum(w, min_samples=1)
        vsuma = v_abs.rolling_sum(w, min_samples=1) + eps

        agg_exprs.extend(
            [
                (c.shift(w) / c_eps).alias(f"ROC{w}"),
                (c_ma / c_eps).alias(f"MA{w}"),
                (c.rolling_std(w, min_samples=2, ddof=1) / c_eps).alias(f"STD{w}"),
                (b1 / c_eps).alias(f"BETA{w}"),
                rsqr.alias(f"RSQR{w}"),
                (resi / c_eps).alias(f"RESI{w}"),
                (rmax / c_eps).alias(f"MAX{w}"),
                (rmin / c_eps).alias(f"MIN{w}"),
                (c.rolling_quantile(0.8, window_size=w, min_samples=1) / c_eps).alias(f"QTLU{w}"),
                (c.rolling_quantile(0.2, window_size=w, min_samples=1) / c_eps).alias(f"QTLD{w}"),
                (c.rolling_rank(w, method="average", min_samples=1) / float(w)).alias(f"RANK{w}"),
                ((c - rmin) / (rmax - rmin + eps)).alias(f"RSV{w}"),
                pl.rolling_corr(c, pl.col("_log_v"), window_size=w, min_samples=2).alias(
                    f"CORR{w}"
                ),
                pl.rolling_corr(c_rat, log_v_rat, window_size=w, min_samples=2).alias(f"CORD{w}"),
                cntp.alias(f"CNTP{w}"),
                cntn.alias(f"CNTN{w}"),
                (cntp - cntn).alias(f"CNTD{w}"),
                (sump / suma).alias(f"SUMP{w}"),
                (sumn / suma).alias(f"SUMN{w}"),
                ((sump - sumn) / suma).alias(f"SUMD{w}"),
                (v.rolling_mean(w, min_samples=1) / v_eps).alias(f"VMA{w}"),
                (v.rolling_std(w, min_samples=2, ddof=1) / v_eps).alias(f"VSTD{w}"),
                (
                    wv.rolling_std(w, min_samples=2, ddof=1)
                    / (wv.rolling_mean(w, min_samples=1) + eps)
                ).alias(f"WVMA{w}"),
                (vsump / vsuma).alias(f"VSUMP{w}"),
                (vsumn / vsuma).alias(f"VSUMN{w}"),
                ((vsump - vsumn) / vsuma).alias(f"VSUMD{w}"),
            ]
        )

    main_df = (
        lf.group_by("ts_code", maintain_order=True)
        .agg(agg_exprs)
        .explode(pl.exclude("ts_code"), empty_as_null=True)
        .collect()
    )
    idx_dfs = [
        df_sorted.rolling("_row", period=f"{w}i", group_by="ts_code").agg(
            [
                (pl.col("high").arg_max() / float(w)).alias(f"IMAX{w}"),
                (pl.col("low").arg_min() / float(w)).alias(f"IMIN{w}"),
                ((pl.col("high").arg_max() - pl.col("low").arg_min()) / float(w)).alias(
                    f"IMXD{w}"
                ),
            ]
        )
        for w in (5, 10, 20, 30, 60)
    ]
    return main_df, idx_dfs


def _polars_eval_alpha158_from_parquet(parquet_path: Path) -> tuple[Any, list[Any]]:
    assert pl is not None
    cols = ["trade_date", "ts_code", "open", "high", "low", "close", "vwap", "volume"]
    df_sorted = (
        pl.scan_parquet(parquet_path)
        .select(cols)
        .sort(["ts_code", "trade_date"])
        .with_columns(pl.int_range(pl.len(), dtype=pl.Int32).over("ts_code").alias("_row"))
        .collect()
    )
    return _polars_eval_alpha158_full(df_sorted)


_CS_TS_10_FACTORS: dict[str, str] = {
    "csts_mom20": "cs_zscore(ts_delta(close, 20) / ts_delay(close, 20))",
    "csts_rev5": "cs_zscore(-(ts_delta(close, 5) / ts_delay(close, 5)))",
    "csts_lowvol20": "cs_zscore(-ts_std(ts_delta(close, 1) / ts_delay(close, 1), 20))",
    "csts_pvcorr10": "cs_zscore(-ts_corr(close, volume, 10))",
    "csts_a003_like": "-ts_corr(cs_rank_pct(open), cs_rank_pct(volume), 10)",
    "csts_a044_like": "-ts_corr(cs_rank_pct(high), cs_rank_pct(volume), 5)",
    "csts_vol_body": "cs_rank_pct(ts_mean(volume, 20) / volume) * cs_rank_pct(close - open)",
    "csts_a004_like": "-ts_rank(cs_rank_pct(low), 9)",
    "csts_rank_corr20": "cs_zscore(ts_corr(cs_rank_pct(close), cs_rank_pct(volume), 20))",
    "csts_vol_ma_spread": "cs_rank_pct(ts_std(close, 10)) - cs_rank_pct(ts_mean(close, 10) / close)",
}


def _pandas_eval_csts10(wide: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    def cs_z(df: pd.DataFrame) -> pd.DataFrame:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1, ddof=1), axis=0)

    def cs_r(df: pd.DataFrame) -> pd.DataFrame:
        return df.rank(axis=1, pct=True)

    o, h, l_px, c, v = wide["open"], wide["high"], wide["low"], wide["close"], wide["volume"]
    ro, rv, rh, rl, rc = cs_r(o), cs_r(v), cs_r(h), cs_r(l_px), cs_r(c)
    ret1 = c.pct_change(1)
    return {
        "csts_mom20": cs_z(c.pct_change(20)),
        "csts_rev5": cs_z(-c.pct_change(5)),
        "csts_lowvol20": cs_z(-ret1.rolling(20, min_periods=2).std(ddof=1)),
        "csts_pvcorr10": cs_z(-c.rolling(10, min_periods=2).corr(v)),
        "csts_a003_like": -ro.rolling(10, min_periods=2).corr(rv),
        "csts_a044_like": -rh.rolling(5, min_periods=2).corr(rv),
        "csts_vol_body": cs_r(v.rolling(20, min_periods=1).mean() / v) * cs_r(c - o),
        "csts_a004_like": -rl.rolling(9, min_periods=1).rank(pct=True),
        "csts_rank_corr20": cs_z(rc.rolling(20, min_periods=2).corr(rv)),
        "csts_vol_ma_spread": cs_r(c.rolling(10, min_periods=2).std(ddof=1))
        - cs_r(c.rolling(10, min_periods=1).mean() / c),
    }


def _numpy_eval_csts10(arrs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    o, h, l_px, c, v = arrs["open"], arrs["high"], arrs["low"], arrs["close"], arrs["volume"]
    t_len, n_cols = c.shape

    def cs_z(x: np.ndarray) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            m = np.nanmean(x, axis=1, keepdims=True)
            s = np.nanstd(x, axis=1, ddof=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(s > 0.0, (x - m) / s, np.nan)

    def cs_r(x: np.ndarray) -> np.ndarray:
        fin = np.isfinite(x)
        cnt = fin.sum(axis=1, keepdims=True)
        rk = rankdata(x, axis=1, method="average", nan_policy="omit")
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(cnt > 0, rk / cnt, np.nan)

    def ts_corr(x: np.ndarray, y: np.ndarray, w: int) -> np.ndarray:
        res = np.full((t_len, n_cols), np.nan, dtype=np.float64)
        xw = np.lib.stride_tricks.sliding_window_view(x, w, axis=0)
        yw = np.lib.stride_tricks.sliding_window_view(y, w, axis=0)
        xd = xw - xw.mean(axis=2, keepdims=True)
        yd = yw - yw.mean(axis=2, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            res[w - 1 :] = np.sum(xd * yd, axis=2) / np.sqrt(
                np.sum(xd * xd, axis=2) * np.sum(yd * yd, axis=2)
            )
        return res

    ro, rv, rh, rl, rc = cs_r(o), cs_r(v), cs_r(h), cs_r(l_px), cs_r(c)
    ret1 = np.full_like(c, np.nan)
    ret1[1:] = c[1:] / c[:-1] - 1.0
    mom20 = np.full_like(c, np.nan)
    mom20[20:] = c[20:] / c[:-20] - 1.0
    rev5 = np.full_like(c, np.nan)
    rev5[5:] = -(c[5:] / c[:-5] - 1.0)
    lv20 = np.full_like(c, np.nan)
    lv20[20:] = -np.lib.stride_tricks.sliding_window_view(ret1[1:], 20, axis=0).std(axis=2, ddof=1)
    vma20 = np.full_like(v, np.nan)
    vma20[19:] = np.lib.stride_tricks.sliding_window_view(v, 20, axis=0).mean(axis=2)
    rl_w = np.lib.stride_tricks.sliding_window_view(rl, 9, axis=0)
    rl_cur = rl_w[:, :, -1:]
    a004 = np.full_like(c, np.nan)
    a004[8:] = -(0.5 * (np.sum(rl_w < rl_cur, axis=2) + np.sum(rl_w <= rl_cur, axis=2) + 1.0) / 9.0)
    c10_w = np.lib.stride_tricks.sliding_window_view(c, 10, axis=0)
    c_std10 = np.full_like(c, np.nan)
    c_std10[9:] = c10_w.std(axis=2, ddof=1)
    c_ma10 = np.full_like(c, np.nan)
    c_ma10[9:] = c10_w.mean(axis=2)

    return {
        "csts_mom20": cs_z(mom20),
        "csts_rev5": cs_z(rev5),
        "csts_lowvol20": cs_z(lv20),
        "csts_pvcorr10": cs_z(-ts_corr(c, v, 10)),
        "csts_a003_like": -ts_corr(ro, rv, 10),
        "csts_a044_like": -ts_corr(rh, rv, 5),
        "csts_vol_body": cs_r(vma20 / v) * cs_r(c - o),
        "csts_a004_like": a004,
        "csts_rank_corr20": cs_z(ts_corr(rc, rv, 20)),
        "csts_vol_ma_spread": cs_r(c_std10) - cs_r(c_ma10 / c),
    }


def _polars_eval_csts10(df_sorted: Any) -> Any:
    """Cleanly staged Polars LazyFrame evaluation of 10 nested TS+CS factors (zero nested .over())."""
    assert pl is not None

    def cs_z(col: str):
        e = pl.col(col)
        return (e - e.mean().over("trade_date")) / e.std(ddof=1).over("trade_date")

    def cs_r(col: str):
        e = pl.col(col)
        return e.rank("average").over("trade_date") / e.count().over("trade_date")

    lf = (
        df_sorted.lazy()
        .with_columns(
            [
                cs_r("open").alias("_ro"),
                cs_r("volume").alias("_rv"),
                cs_r("high").alias("_rh"),
                cs_r("low").alias("_rl"),
                cs_r("close").alias("_rc"),
                (pl.col("close") - pl.col("open")).alias("_co"),
                pl.col("close").pct_change(1).over("ts_code").alias("_r1"),
                pl.col("close").pct_change(20).over("ts_code").alias("_m20"),
                (-pl.col("close").pct_change(5).over("ts_code")).alias("_rv5"),
                (
                    -pl.rolling_corr(
                        pl.col("close"), pl.col("volume"), window_size=10, min_samples=2
                    ).over("ts_code")
                ).alias("_pv10"),
                (
                    pl.col("volume").rolling_mean(20, min_samples=1).over("ts_code")
                    / pl.col("volume")
                ).alias("_vrat20"),
                pl.col("close").rolling_std(10, min_samples=2, ddof=1).over("ts_code").alias(
                    "_std10"
                ),
                (
                    pl.col("close").rolling_mean(10, min_samples=1).over("ts_code")
                    / pl.col("close")
                ).alias("_ma10r"),
            ]
        )
        .with_columns(
            [
                (-pl.col("_r1").rolling_std(20, min_samples=2, ddof=1).over("ts_code")).alias(
                    "_lv20"
                ),
                (
                    -pl.rolling_corr(
                        pl.col("_ro"), pl.col("_rv"), window_size=10, min_samples=2
                    ).over("ts_code")
                ).alias("csts_a003_like"),
                (
                    -pl.rolling_corr(
                        pl.col("_rh"), pl.col("_rv"), window_size=5, min_samples=2
                    ).over("ts_code")
                ).alias("csts_a044_like"),
                (
                    -pl.col("_rl")
                    .rolling_rank(9, method="average", min_samples=1)
                    .over("ts_code")
                    / 9.0
                ).alias("csts_a004_like"),
                pl.rolling_corr(
                    pl.col("_rc"), pl.col("_rv"), window_size=20, min_samples=2
                )
                .over("ts_code")
                .alias("_crv20"),
            ]
        )
        .select(
            [
                cs_z("_m20").alias("csts_mom20"),
                cs_z("_rv5").alias("csts_rev5"),
                cs_z("_lv20").alias("csts_lowvol20"),
                cs_z("_pv10").alias("csts_pvcorr10"),
                pl.col("csts_a003_like"),
                pl.col("csts_a044_like"),
                (cs_r("_vrat20") * cs_r("_co")).alias("csts_vol_body"),
                pl.col("csts_a004_like"),
                cs_z("_crv20").alias("csts_rank_corr20"),
                (cs_r("_std10") - cs_r("_ma10r")).alias("csts_vol_ma_spread"),
            ]
        )
    )
    return lf.collect()


def _numpy_equal_weight_blend(stack: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(stack, axis=0)


def _numpy_rank_average_blend(stack: np.ndarray) -> np.ndarray:
    """Idiomatic vectorized SciPy/NumPy cross-sectional rank-average over `(K, T, N)` stack."""
    k, t_len, n_assets = stack.shape
    acc = np.zeros((t_len, n_assets), dtype=np.float64)
    cnt = np.zeros((t_len, n_assets), dtype=np.int32)
    for f in range(k):
        mat = stack[f]
        fin = np.isfinite(mat)
        row_cnt = fin.sum(axis=1, keepdims=True)
        ranks = rankdata(mat, axis=1, method="average", nan_policy="omit")
        with np.errstate(divide="ignore", invalid="ignore"):
            norm = np.where(row_cnt >= 2, (ranks - 1.0) / (row_cnt - 1.0) - 0.5, np.nan)
        valid = np.isfinite(norm)
        acc += np.where(valid, norm, 0.0)
        cnt += valid.astype(np.int32)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(cnt > 0, acc / cnt, np.nan)


def _profile_config_core(
    label: str,
    spec: al.DataSpec,
    start: str,
    end: str,
    *,
    has_industry: bool,
    parquet_path: Path | None,
    wide_dfs: dict[str, pd.DataFrame] | None,
    repeats: int,
    run_pandas: bool,
    run_eval_many: bool,
    run_blend_and_bt: bool,
) -> dict[str, Any]:
    """Profile load, factor eval by family, blend, backtest, and truncation audit for one scale."""
    print(f"\n{'=' * 78}")
    print(f"CONFIG {label}")
    print(f"{'=' * 78}")

    # 1. Cold data load + panel assembly
    def _cold_load() -> tuple[int, int]:
        with al.AlfarsLab.from_data_spec(spec, cutoff=end, data_range=(start, end)) as lab_c:
            p = lab_c.data.panel(
                fields=[
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "amount",
                    "vwap",
                    "benchmark_open",
                    "benchmark_close",
                ],
                adjusted=False,
            )
            return len(p["dates"]), len(p["codes"])

    load_ms, (n_days, n_assets), _ = time_ms(_cold_load, repeats=repeats)
    cells = n_days * n_assets
    print(f"Shape: T={n_days}, N={n_assets} ({cells:,} cells) | Cold Load+Panel: {load_ms:7.1f} ms")

    out: dict[str, Any] = {
        "label": label,
        "days": n_days,
        "assets": n_assets,
        "cells": cells,
        "cold_load_ms": round(load_ms, 2),
        "families": {},
    }

    a158 = az.ALPHA158
    a101 = az.ALPHA101 if has_industry else az.ALPHA101_PRICE_VOLUME
    a191 = az.ALPHA191
    all_cat = {**a158, **a101, **a191}

    with al.AlfarsLab.from_data_spec(spec, cutoff=end, data_range=(start, end)) as lab:
        # Warm panel load
        warm_load_ms, _, _ = time_ms(
            lambda: lab.data.panel(fields=["open", "high", "low", "close", "volume", "vwap"]),
            repeats=repeats,
        )
        out["warm_panel_ms"] = round(warm_load_ms, 2)
        print(f"Warm Panel Read: {warm_load_ms:7.1f} ms")

        # 2. Factor evaluation by family (`eval_many_raw` vs `eval_many`, plus 1-thread scaling)
        families = [
            ("alpha158", a158),
            ("alpha101", a101),
            ("alpha191", a191),
            ("all_zoo", all_cat),
        ]
        for fam_name, fam_cat in families:
            raw_ms, raw_res, n_r = time_ms(
                lambda c=fam_cat: lab.factor.eval_many_raw(c),
                repeats=repeats,
            )
            assert raw_res["failed"] == 0, f"{fam_name} eval_many_raw failed: {raw_res['failures']}"
            entry: dict[str, Any] = {
                "count": len(fam_cat),
                "eval_many_raw_ms": round(raw_ms, 2),
                "eval_many_raw_runs": n_r,
                "ms_per_factor_raw": round(raw_ms / len(fam_cat), 3),
                "mcells_per_sec_raw": round(
                    (cells * len(fam_cat) / 1e6) / (raw_ms / 1000.0), 2
                ),
            }
            if fam_name in ("alpha158", "all_zoo"):
                t1_ms, _, _ = time_ms(
                    lambda c=fam_cat: lab.factor.eval_many_raw(c, max_threads=1),
                    repeats=1,
                )
                entry["eval_many_raw_1thread_ms"] = round(t1_ms, 2)
                entry["thread_speedup"] = round(t1_ms / raw_ms, 2) if raw_ms > 0 else 0.0

            if run_eval_many:
                em_ms, em_res, n_em = time_ms(
                    lambda c=fam_cat: lab.factor.eval_many(c),
                    repeats=repeats,
                )
                assert em_res["failed"] == 0, f"{fam_name} eval_many failed: {em_res['failures']}"
                entry["eval_many_ms"] = round(em_ms, 2)
                entry["eval_many_runs"] = n_em
                entry["eval_many_overhead_x"] = round(em_ms / raw_ms, 2) if raw_ms > 0 else 0.0

            out["families"][fam_name] = entry
            em_str = (
                f" | eval_many={entry['eval_many_ms']:8.1f} ms ({entry['eval_many_overhead_x']:.2f}x)"
                if "eval_many_ms" in entry
                else ""
            )
            t1_str = (
                f" | 1-thr={entry['eval_many_raw_1thread_ms']:8.1f} ms "
                f"(scale={entry['thread_speedup']:.2f}x)"
                if "eval_many_raw_1thread_ms" in entry
                else ""
            )
            print(
                f"  {fam_name:<10s} ({len(fam_cat):3d}): raw={raw_ms:8.1f} ms "
                f"({entry['ms_per_factor_raw']:5.2f} ms/f, {entry['mcells_per_sec_raw']:6.1f} Mcells/s)"
                f"{em_str}{t1_str}"
            )

        # 4-way Alpha158 & Nested TS+CS baselines (Pandas / Pure NumPy / Polars vs alfa.rs)
        if run_pandas and wide_dfs is not None:
            wide_np = {k: df.to_numpy(dtype=np.float64) for k, df in wide_dfs.items()}
            rs_158_ms = out["families"]["alpha158"]["eval_many_raw_ms"]

            pd_mem_ms, _, _ = time_ms(
                lambda: _pandas_eval_alpha158_full(wide_dfs),
                repeats=min(repeats, 2),
            )
            np_mem_ms, _, _ = time_ms(
                lambda: _numpy_eval_alpha158_full(wide_np),
                repeats=min(repeats, 2),
            )
            out["pandas_alpha158_mem_ms"] = round(pd_mem_ms, 2)
            out["numpy_alpha158_mem_ms"] = round(np_mem_ms, 2)
            out["rust_vs_pandas_158_mem_speedup"] = round(pd_mem_ms / rs_158_ms, 2)
            out["rust_vs_numpy_158_mem_speedup"] = round(np_mem_ms / rs_158_ms, 2)
            print(
                f"  Alpha158 (in-memory): Pandas={pd_mem_ms:7.1f} ms ({pd_mem_ms / rs_158_ms:4.2f}x) | "
                f"NumPy={np_mem_ms:7.1f} ms ({np_mem_ms / rs_158_ms:4.2f}x) | "
                f"alfa.rs={rs_158_ms:6.1f} ms"
            )

            pl_sorted = None
            if pl is not None and parquet_path is not None:
                cols = ["trade_date", "ts_code", "open", "high", "low", "close", "vwap", "volume"]
                pl_sorted = (
                    pl.scan_parquet(parquet_path)
                    .select(cols)
                    .sort(["ts_code", "trade_date"])
                    .with_columns(
                        pl.int_range(pl.len(), dtype=pl.Int32).over("ts_code").alias("_row")
                    )
                    .collect()
                )
                pl_mem_ms, _, _ = time_ms(
                    lambda d=pl_sorted: _polars_eval_alpha158_full(d),
                    repeats=min(repeats, 2),
                )
                out["polars_alpha158_mem_ms"] = round(pl_mem_ms, 2)
                out["rust_vs_polars_158_mem_speedup"] = round(pl_mem_ms / rs_158_ms, 2)
                print(
                    f"  Alpha158 (Polars pre-sorted Rust LazyFrame): {pl_mem_ms:7.1f} ms "
                    f"| alfa.rs vs Polars = {pl_mem_ms / rs_158_ms:4.2f}x"
                )

            if parquet_path is not None:
                pd_e2e_ms, _, _ = time_ms(
                    lambda: _pandas_eval_alpha158_from_parquet(parquet_path),
                    repeats=1,
                )
                rs_e2e_ms = load_ms + rs_158_ms
                out["pandas_alpha158_e2e_ms"] = round(pd_e2e_ms, 2)
                out["rust_vs_pandas_158_e2e_speedup"] = round(pd_e2e_ms / rs_e2e_ms, 2)
                pl_e2e_str = ""
                if pl is not None:
                    pl_e2e_ms, _, _ = time_ms(
                        lambda: _polars_eval_alpha158_from_parquet(parquet_path),
                        repeats=min(repeats, 2),
                    )
                    out["polars_alpha158_e2e_ms"] = round(pl_e2e_ms, 2)
                    out["rust_vs_polars_158_e2e_speedup"] = round(pl_e2e_ms / rs_e2e_ms, 2)
                    pl_e2e_str = f" | Polars={pl_e2e_ms:7.1f} ms ({pl_e2e_ms / rs_e2e_ms:4.2f}x)"
                print(
                    f"  Alpha158 (E2E Parquet): Pandas={pd_e2e_ms:7.1f} ms "
                    f"({pd_e2e_ms / rs_e2e_ms:4.2f}x){pl_e2e_str} | alfa.rs={rs_e2e_ms:6.1f} ms"
                )

            # 10 Nested TS+CS factors (Alpha101-style alternating cs_rank/cs_zscore + ts_corr/std)
            rs_csts_ms, _, _ = time_ms(
                lambda: lab.factor.eval_many_raw(_CS_TS_10_FACTORS),
                repeats=repeats,
            )
            pd_csts_ms, _, _ = time_ms(
                lambda: _pandas_eval_csts10(wide_dfs),
                repeats=min(repeats, 2),
            )
            np_csts_ms, _, _ = time_ms(
                lambda: _numpy_eval_csts10(wide_np),
                repeats=min(repeats, 2),
            )
            csts_entry: dict[str, Any] = {
                "rust_ms": round(rs_csts_ms, 2),
                "pandas_ms": round(pd_csts_ms, 2),
                "numpy_ms": round(np_csts_ms, 2),
                "vs_pandas": round(pd_csts_ms / rs_csts_ms, 2),
                "vs_numpy": round(np_csts_ms / rs_csts_ms, 2),
            }
            pl_csts_str = ""
            if pl_sorted is not None:
                pl_csts_ms, _, _ = time_ms(
                    lambda d=pl_sorted: _polars_eval_csts10(d),
                    repeats=repeats,
                )
                csts_entry["polars_ms"] = round(pl_csts_ms, 2)
                csts_entry["vs_polars"] = round(pl_csts_ms / rs_csts_ms, 2)
                pl_csts_str = f" | Polars={pl_csts_ms:6.1f} ms ({pl_csts_ms / rs_csts_ms:4.2f}x)"
            out["nested_csts_10"] = csts_entry
            print(
                f"  10 Nested TS+CS Factors (in-memory): "
                f"Pandas={pd_csts_ms:6.1f} ms ({pd_csts_ms / rs_csts_ms:4.2f}x) | "
                f"NumPy={np_csts_ms:6.1f} ms ({np_csts_ms / rs_csts_ms:4.2f}x){pl_csts_str} | "
                f"alfa.rs={rs_csts_ms:5.1f} ms"
            )
            del pl_sorted, wide_np

        # 4. Blend synthesis (`lab.strat.preview` vs NumPy/SciPy)
        if run_blend_and_bt:
            out["synthesis"] = {}
            dedup_all = _deduplicate_catalog(all_cat)
            for b_label, b_cat in [("alpha158", a158), ("all_unique", dedup_all)]:
                em_res = lab.factor.eval_many(b_cat)
                factor_objs = list(em_res["factors"].values())

                ew_ms, _ew_prev, _ = time_ms(
                    lambda fo=factor_objs: lab.strat.preview(
                        fo, method="equal_weight", missing_policy="renormalize"
                    ),
                    repeats=repeats,
                )
                ra_ms, ra_prev, _ = time_ms(
                    lambda fo=factor_objs: lab.strat.preview(
                        fo, method="rank_average", missing_policy="renormalize"
                    ),
                    repeats=repeats,
                )

                # Build `(K, T, N)` NumPy stack after releasing Rust Factor handles to avoid swap pressure
                raw_arrays = [np.asarray(f.values, dtype=np.float64) for f in factor_objs]
                del factor_objs, em_res
                gc.collect()
                stack = np.stack(raw_arrays, axis=0)
                del raw_arrays
                np_ew_ms, _, _ = time_ms(
                    lambda s=stack: _numpy_equal_weight_blend(s),
                    repeats=repeats,
                )
                np_ra_ms, _, _ = time_ms(
                    lambda s=stack: _numpy_rank_average_blend(s),
                    repeats=1,
                )
                del stack
                gc.collect()

                out["synthesis"][b_label] = {
                    "n_factors": len(b_cat),
                    "rust_equal_weight_ms": round(ew_ms, 2),
                    "rust_rank_average_ms": round(ra_ms, 2),
                    "numpy_equal_weight_ms": round(np_ew_ms, 2),
                    "numpy_rank_average_ms": round(np_ra_ms, 2),
                    "ew_speedup_vs_numpy": round(np_ew_ms / ew_ms, 2) if ew_ms > 0 else 0.0,
                    "ra_speedup_vs_numpy": round(np_ra_ms / ra_ms, 2) if ra_ms > 0 else 0.0,
                }
                print(
                    f"  Synthesis [{b_label:<10s}, K={len(b_cat):3d}]: "
                    f"Rust EW={ew_ms:7.1f} ms (NumPy={np_ew_ms:7.1f} ms, {np_ew_ms / ew_ms:.2f}x) | "
                    f"Rust RA={ra_ms:7.1f} ms (SciPy={np_ra_ms:8.1f} ms, {np_ra_ms / ra_ms:.2f}x)"
                )

                # Keep `ra_prev` from `alpha158` for pure backtest timing
                if b_label == "alpha158":
                    kkt_opt = lab.opt.optimize(
                        ra_prev,
                        spec=al.BookSpec(
                            solver="kkt",
                            mode="long_only",
                            alpha_transform="zscore",
                            max_weight=0.10,
                            rebalance_every=5,
                            turnover_l1=0.002,
                            gamma=10.0,
                        ),
                    )
                    w_mat = np.asarray(kkt_opt.values, dtype=np.float64)
                    p_bt = lab.data.panel(fields=["close", "vwap", "open"], adjusted=True)
                    c_mat = np.asarray(p_bt["close"], dtype=np.float64)
                    v_mat = np.asarray(p_bt["vwap"], dtype=np.float64)
                    # Mask NaNs for stateless kernel timing only if needed (synthetic has 0 NaNs)
                    if np.all(np.isfinite(c_mat)) and np.all(np.isfinite(v_mat)):
                        t1_kern_ms, _, _ = time_ms(
                            lambda w=w_mat, v=v_mat, c=c_mat: al.evaluate_t1_nav(w, v, c),
                            repeats=repeats,
                        )
                        t2_kern_ms, _, _ = time_ms(
                            lambda w=w_mat, v=v_mat, c=c_mat: al.simulate_nav_backtest(
                                w, v, c, booksize=1e6
                            ),
                            repeats=repeats,
                        )
                    else:
                        t1_kern_ms = float("nan")
                        t2_kern_ms = float("nan")

                    t2_lab_ms, _, _ = time_ms(
                        lambda opt=kkt_opt: lab.backtest(
                            opt,
                            exec=al.ExecutionSpec(
                                tier="t2",
                                sizing="nav",
                                execution="open",
                                fee=0.0005,
                                slippage=0.0002,
                                booksize=1_000_000.0,
                                tradable=True,
                            ),
                        ),
                        repeats=repeats,
                    )
                    # Truncation audit on a 20-factor representative basket + full Alpha158
                    dates_list = list(p_bt["dates"])
                    mid_date = dates_list[len(dates_list) // 2]
                    pipe_158 = al.Pipeline(
                        name="audit_alpha158",
                        factors=a158,
                        blend=al.BlendSpec(method="rank_average", missing_policy="renormalize"),
                        optimizer=al.BookSpec(
                            solver="kkt",
                            mode="long_only",
                            alpha_transform="zscore",
                            max_weight=0.10,
                            rebalance_every=5,
                            turnover_l1=0.002,
                            gamma=10.0,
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
                    audit_ms, audit_rep, _ = time_ms(
                        lambda p=pipe_158, md=mid_date: lab.audit_truncation(
                            p, trunc_dates=[md], tol=0.0
                        ),
                        repeats=1,
                    )
                    assert audit_rep.passed and audit_rep.max_abs_diff == 0.0
                    out["backtest"] = {
                        "t1_kernel_ms": None if np.isnan(t1_kern_ms) else round(t1_kern_ms, 2),
                        "t2_kernel_ms": None if np.isnan(t2_kern_ms) else round(t2_kern_ms, 2),
                        "lab_backtest_t2_ms": round(t2_lab_ms, 2),
                        "audit_truncation_158_1date_ms": round(audit_ms, 2),
                        "audit_passed": bool(audit_rep.passed),
                    }
                    print(
                        f"  Backtest: t1_kern={t1_kern_ms:6.2f} ms | t2_kern={t2_kern_ms:6.2f} ms | "
                        f"lab.backtest(t2)={t2_lab_ms:7.1f} ms | "
                        f"audit_truncation(158f, 1 date)={audit_ms:7.1f} ms (passed={audit_rep.passed})"
                    )
                gc.collect()

    return out


def _profile_hotspots_500x500(
    spec: al.DataSpec,
    start: str,
    end: str,
    *,
    repeats: int,
) -> dict[str, Any]:
    """Profile all 450 individual factors + isolated per-operator kernels at `500 x 500`."""
    print(f"\n{'=' * 78}")
    print("PER-FACTOR TOP-25 & ISOLATED PER-OPERATOR MICROBENCHMARK (500 x 500 = 250k cells)")
    print(f"{'=' * 78}")

    all_450 = az.get_catalog("all")
    fam_by_name: dict[str, str] = {}
    for k in az.ALPHA158:
        fam_by_name[k] = "Alpha158"
    for k in az.ALPHA101:
        fam_by_name[k] = "Alpha101"
    for k in az.ALPHA191:
        fam_by_name[k] = "Alpha191"

    with al.AlfarsLab.from_data_spec(spec, cutoff=end, data_range=(start, end)) as lab:
        # Warm up data pool with all required fields
        lab.factor.eval_many_raw({"__warm": "close + open + high + low + vwap + volume + amount + industry + cap + benchmark_close + benchmark_open"})

        # Baseline minimal lookup overhead
        base_ms, _, _ = time_ms(lambda: lab.factor.eval_many_raw({"__id": "close"}), repeats=repeats)
        print(f"Baseline panel-lookup + PyO3 transfer (`close` identity): {base_ms:.2f} ms")

        # 1. Isolated per-operator microbenchmark (median of 3 runs)
        op_probes: list[tuple[str, str]] = [
            ("elementwise_kbar", "(close - open) / (open + 1e-12)"),
            ("ts_delay(20)", "ts_delay(close, 20)"),
            ("ts_delta(20)", "ts_delta(close, 20)"),
            ("ts_mean(20)", "ts_mean(close, 20)"),
            ("ts_mean(60)", "ts_mean(close, 60)"),
            ("ts_sum(60)", "ts_sum(close, 60)"),
            ("ts_std(20)", "ts_std(close, 20)"),
            ("ts_std(60)", "ts_std(close, 60)"),
            ("ts_max(60)", "ts_max(high, 60)"),
            ("ts_min(60)", "ts_min(low, 60)"),
            ("ts_argmax(20)", "ts_argmax(high, 20)"),
            ("ts_argmax(60)", "ts_argmax(high, 60)"),
            ("ts_quantile(20, 0.8)", "ts_quantile(close, 20, 0.8)"),
            ("ts_quantile(60, 0.8)", "ts_quantile(close, 60, 0.8)"),
            ("ts_rank(20)", "ts_rank(close, 20)"),
            ("ts_rank(60)", "ts_rank(close, 60)"),
            ("ts_decay_linear(20)", "ts_decay_linear(close, 20)"),
            ("ts_decay_exp(20, 0.9)", "ts_decay_exp(close, 20, 0.9)"),
            ("sma(20, 1)", "sma(close, 20, 1)"),
            ("ema(20)", "ema(close, 20)"),
            ("ts_corr(20)", "ts_corr(close, volume, 20)"),
            ("ts_corr(60)", "ts_corr(close, volume, 60)"),
            ("ts_corr(200)", "ts_corr(close, volume, 200)"),
            ("ts_cov(20)", "ts_cov(close, volume, 20)"),
            ("ts_slope(20)", "ts_slope(close, 20)"),
            ("ts_slope(60)", "ts_slope(close, 60)"),
            ("ts_rsquare(20)", "ts_rsquare(close, 20)"),
            ("ts_rsquare(60)", "ts_rsquare(close, 60)"),
            ("ts_resi(20)", "ts_resi(close, 20)"),
            ("ts_resi(60)", "ts_resi(close, 60)"),
            ("ts_regresi(60)", "ts_regresi(returns(close), returns(benchmark_close), 60)"),
            ("ts_regbeta(252)", "ts_regbeta(returns(close), returns(benchmark_close), 252)"),
            ("ts_product(14)", "ts_product(close / ts_delay(close, 1), 14)"),
            ("ts_cumprod", "ts_cumprod(where(close > ts_delay(close, 1), 1.0 + returns(close), 1.0))"),
            ("ts_cond_count(50)", "ts_cond_count(1.0, close > open, 50)"),
            ("ts_cond_sum(20)", "ts_cond_sum(volume, close > open, 20)"),
            ("cs_rank_pct", "cs_rank_pct(close)"),
            ("cs_zscore", "cs_zscore(close)"),
            ("cs_sum", "cs_sum(abs(close))"),
            ("group_neutralize", "group_neutralize(close, industry)"),
        ]
        op_bench: list[dict[str, Any]] = []
        print("\n--- Isolated Operator Kernel Microbenchmark (500 x 500, median of 3) ---")
        for op_label, expr in op_probes:
            ms, _, _ = time_ms(lambda e=expr: lab.factor.eval_many_raw({"__p": e}), repeats=repeats)
            net_ms = max(0.0, ms - base_ms)
            op_bench.append(
                {
                    "operator": op_label,
                    "total_ms": round(ms, 2),
                    "net_ms": round(net_ms, 2),
                    "mcells_per_sec": round(0.25 / (ms / 1000.0), 2) if ms > 0 else 0.0,
                }
            )
        for row in sorted(op_bench, key=lambda r: -r["total_ms"]):
            print(
                f"  {row['operator']:<24s}: total={row['total_ms']:7.2f} ms | "
                f"net={row['net_ms']:7.2f} ms | {row['mcells_per_sec']:6.1f} Mcells/s"
            )

        # 2. Time all 450 factors individually (1 timed run each after global warmup)
        print("\n--- Timing All 450 Individual Factors (500 x 500) ---")
        per_factor: list[dict[str, Any]] = []
        by_op_sum: dict[str, float] = defaultdict(float)
        by_op_cnt: dict[str, int] = defaultdict(int)
        for name, expr in all_450.items():
            t0 = time.perf_counter()
            res = lab.factor.eval_many_raw({name: expr})
            ms = (time.perf_counter() - t0) * 1000.0
            assert res["failed"] == 0
            dom = _dominant_operator(expr)
            per_factor.append(
                {
                    "name": name,
                    "family": fam_by_name[name],
                    "ms": round(ms, 2),
                    "dominant_op": dom,
                    "expr_len": len(expr),
                    "expr": expr,
                }
            )
            by_op_sum[dom] += ms
            by_op_cnt[dom] += 1

        per_factor.sort(key=lambda r: -r["ms"])
        total_serial_ms = sum(r["ms"] for r in per_factor)
        print(f"Sum of 450 single-factor calls: {total_serial_ms:.1f} ms")
        print("\nTop-25 Slowest Individual Factors (500 x 500):")
        for rank, row in enumerate(per_factor[:25], start=1):
            snippet = row["expr"] if len(row["expr"]) <= 68 else row["expr"][:65] + "..."
            print(
                f"  {rank:2d}. {row['name']:<14s} [{row['family']:<8s}] "
                f"{row['ms']:7.2f} ms | {row['dominant_op']:<16s} | {snippet}"
            )

        op_agg = [
            {
                "dominant_op": op,
                "count": by_op_cnt[op],
                "total_ms": round(tot, 2),
                "mean_ms": round(tot / by_op_cnt[op], 2),
                "share_pct": round(100.0 * tot / total_serial_ms, 2) if total_serial_ms > 0 else 0.0,
            }
            for op, tot in sorted(by_op_sum.items(), key=lambda kv: -kv[1])
        ]
        print("\nAggregate Time by Dominant Operator Across 450 Factors:")
        for row in op_agg:
            print(
                f"  {row['dominant_op']:<18s}: count={row['count']:3d} | "
                f"total={row['total_ms']:8.1f} ms ({row['share_pct']:5.1f}%) | "
                f"mean={row['mean_ms']:6.2f} ms"
            )

    return {
        "baseline_identity_ms": round(base_ms, 2),
        "isolated_operators": op_bench,
        "total_450_individual_sum_ms": round(total_serial_ms, 2),
        "top25_factors": per_factor[:25],
        "operator_aggregate": op_agg,
    }


def _single_thread_blas() -> contextlib.AbstractContextManager[Any]:
    """Pin BLAS/OpenMP to 1 thread around small-T sklearn baselines to avoid thread oversubscription."""
    if _threadpool_limits is not None:
        return _threadpool_limits(limits=1)
    return contextlib.nullcontext()


def _solve_dense_clarabel_python(
    alpha: np.ndarray,
    sigma: np.ndarray,
    h_prev: np.ndarray,
    *,
    risk_aversion: float = 1.0,
    reg_l2: float = 0.05,
    turnover_l1: float = 0.002,
    max_weight: float = 0.10,
) -> np.ndarray:
    """Standard dense `clarabel` Python formulation for long-only QP with L1 turnover epigraph."""
    assert _py_clarabel is not None
    n = alpha.size
    q_mat = risk_aversion * sigma + reg_l2 * np.eye(n, dtype=np.float64)
    q_mat = 0.5 * (q_mat + q_mat.T)
    p_upper = sp.triu(sp.csc_matrix(q_mat), format="csc")
    p_full = sp.block_diag([p_upper, sp.csc_matrix((n, n))], format="csc")
    q_vec = np.concatenate([-alpha, np.full(n, turnover_l1, dtype=np.float64)])

    a_eq = sp.hstack(
        [sp.csc_matrix(np.ones((1, n), dtype=np.float64)), sp.csc_matrix((1, n))],
        format="csc",
    )
    b_eq = np.array([1.0], dtype=np.float64)

    eye_n = sp.eye(n, format="csc", dtype=np.float64)
    zero_n = sp.csc_matrix((n, n), dtype=np.float64)
    a_mat = sp.vstack(
        [
            a_eq,
            sp.hstack([-eye_n, zero_n], format="csc"),
            sp.hstack([eye_n, zero_n], format="csc"),
            sp.hstack([eye_n, -eye_n], format="csc"),
            sp.hstack([-eye_n, -eye_n], format="csc"),
        ],
        format="csc",
    )
    b_vec = np.concatenate(
        [
            b_eq,
            np.zeros(n, dtype=np.float64),
            np.full(n, max_weight, dtype=np.float64),
            h_prev,
            -h_prev,
        ]
    )
    cones = [_py_clarabel.ZeroConeT(1), _py_clarabel.NonnegativeConeT(4 * n)]
    settings = _py_clarabel.DefaultSettings()
    settings.verbose = False
    sol = _py_clarabel.DefaultSolver(p_full, q_vec, a_mat, b_vec, cones, settings).solve()
    return np.asarray(sol.x[:n], dtype=np.float64)


def _profile_covariance_and_qp(
    tmp_dir: Path,
    *,
    repeats: int,
    run_python_baseline: bool = True,
) -> list[dict[str, Any]]:
    """Profile `estimate_covariance` and rolling Clarabel QP + KKT over 50 rebalance dates
    at `N = 50, 100, 300, 500, 1000` (with optional single-thread-BLAS `sklearn` + dense
    Python `clarabel` baseline)."""
    print(f"\n{'=' * 78}")
    print("COVARIANCE ESTIMATION & ROLLING CLARABEL QP SCALING (50 Rebalance Dates)")
    print(f"{'=' * 78}")

    n_days = 310  # 60d cov_lookback warmup + 250d active window / rebalance_every=5 -> 50 solves
    rows: list[dict[str, Any]] = []
    has_py_cov_qp = run_python_baseline and _SklearnLedoitWolf is not None and _py_clarabel is not None
    if run_python_baseline and not has_py_cov_qp:
        print("  [note] sklearn/clarabel not installed; skipping Python Cov/QP baseline.")

    for n_assets in (50, 100, 300, 500, 1000):
        sub_dir = tmp_dir / f"qp_n{n_assets}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        panel = _make_synthetic_panel(sub_dir, n_days=n_days, n_assets=n_assets, seed=1000 + n_assets)
        rets_60 = panel["returns"][:60]

        lw_1_ms, _, _ = time_ms(
            lambda r=rets_60: al.estimate_covariance(r, method="ledoit_wolf"),
            repeats=repeats,
        )
        ewma_1_ms, _, _ = time_ms(
            lambda r=rets_60: al.estimate_covariance(r, method="ewma", halflife=60.0),
            repeats=repeats,
        )

        win = (panel["dates"][60], panel["dates"][-1])  # 250 dates, rebalance_every=5 -> 50 solves
        with al.AlfarsLab.from_data_spec(
            panel["spec"], cutoff=panel["end"], data_range=(panel["start"], panel["end"])
        ) as lab:
            sig = lab.factor.eval("cs_zscore(ts_delta(close, 20) / ts_delay(close, 20))")

            # 1. Exact KKT (diagonal baseline)
            kkt_ms, _, _ = time_ms(
                lambda s=sig, w=win, lb=lab: lb.opt.optimize(
                    s,
                    window=w,
                    spec=al.BookSpec(
                        solver="kkt",
                        mode="long_only",
                        alpha_transform="zscore",
                        max_weight=0.10,
                        rebalance_every=5,
                        turnover_l1=0.002,
                        gamma=10.0,
                    ),
                ),
                repeats=repeats,
            )

            # 2. Clarabel QP with diagonal `regularization_l2=0.05` (`covariance="none"`)
            qp_diag_ms, _, n_qd = time_ms(
                lambda s=sig, w=win, lb=lab: lb.opt.optimize(
                    s,
                    window=w,
                    spec=al.BookSpec(
                        solver="qp",
                        mode="long_only",
                        alpha_transform="zscore",
                        covariance="none",
                        max_weight=0.10,
                        rebalance_every=5,
                        turnover_l1=0.002,
                        regularization_l2=0.05,
                    ),
                ),
                repeats=repeats,
            )

            # 3. Clarabel QP with rolling `ledoit_wolf` covariance (`cov_lookback=60`, `to=0.002`)
            qp_lw_ms, _, n_qlw = time_ms(
                lambda s=sig, w=win, lb=lab: lb.opt.optimize(
                    s,
                    window=w,
                    spec=al.BookSpec(
                        solver="qp",
                        mode="long_only",
                        alpha_transform="zscore",
                        covariance="ledoit_wolf",
                        cov_lookback=60,
                        risk_aversion=1.0,
                        max_weight=0.10,
                        rebalance_every=5,
                        turnover_l1=0.002,
                        regularization_l2=0.05,
                    ),
                ),
                repeats=repeats,
            )

            # 4. Clarabel QP with rolling `ledoit_wolf` covariance (`turnover_l1=0.0`, parallel)
            qp_lw_par_ms, _, _ = time_ms(
                lambda s=sig, w=win, lb=lab: lb.opt.optimize(
                    s,
                    window=w,
                    spec=al.BookSpec(
                        solver="qp",
                        mode="long_only",
                        alpha_transform="zscore",
                        covariance="ledoit_wolf",
                        cov_lookback=60,
                        risk_aversion=1.0,
                        max_weight=0.10,
                        rebalance_every=5,
                        turnover_l1=0.0,
                        regularization_l2=0.05,
                    ),
                ),
                repeats=repeats,
            )

            sig_vals = np.asarray(sig.values, dtype=np.float64)

        rec: dict[str, Any] = {
            "n_assets": n_assets,
            "rebalances": 50,
            "cov_lw_1date_ms": round(lw_1_ms, 3),
            "cov_ewma_1date_ms": round(ewma_1_ms, 3),
            "kkt_50reb_ms": round(kkt_ms, 2),
            "qp_diag_50reb_ms": round(qp_diag_ms, 2),
            "qp_diag_per_reb_ms": round(qp_diag_ms / 50.0, 2),
            "qp_diag_runs": n_qd,
            "qp_lw_50reb_ms": round(qp_lw_ms, 2),
            "qp_lw_per_reb_ms": round(qp_lw_ms / 50.0, 2),
            "qp_lw_runs": n_qlw,
            "qp_lw_par_50reb_ms": round(qp_lw_par_ms, 2),
            "qp_lw_par_per_reb_ms": round(qp_lw_par_ms / 50.0, 2),
        }

        py_str = ""
        if has_py_cov_qp:
            assert _SklearnLedoitWolf is not None
            with _single_thread_blas():
                sk_lw_ms, _, _ = time_ms(
                    lambda r=rets_60: _SklearnLedoitWolf().fit(r).covariance_,
                    repeats=repeats,
                )
            rec["sklearn_cov_lw_1date_ms"] = round(sk_lw_ms, 3)
            rec["cov_lw_speedup_vs_sklearn"] = round(sk_lw_ms / lw_1_ms, 2) if lw_1_ms > 0 else 0.0
            py_str = f" | sk_lw={sk_lw_ms:6.2f} ms ({sk_lw_ms / lw_1_ms:4.1f}x)"

            # Time a 5-rebalance rolling Python sklearn + dense Clarabel loop for N <= 500
            if n_assets <= 500:
                sample_rebs = 5
                reb_indices = [60 + 5 * k for k in range(sample_rebs)]
                rets_all = panel["returns"]

                def _py_rolling_5reb(
                    r_all: np.ndarray = rets_all,
                    s_all: np.ndarray = sig_vals,
                    idxs: list[int] = reb_indices,
                    n_a: int = n_assets,
                ) -> np.ndarray:
                    h_prev = np.zeros(n_a, dtype=np.float64)
                    for idx in idxs:
                        cov = _SklearnLedoitWolf().fit(r_all[idx - 60 : idx]).covariance_
                        row = np.nan_to_num(s_all[idx], nan=0.0)
                        std = float(np.std(row, ddof=1))
                        alpha = (row - float(np.mean(row))) / std if std > 1e-12 else np.zeros_like(row)
                        h_prev = _solve_dense_clarabel_python(alpha, cov, h_prev)
                    return h_prev

                with _single_thread_blas():
                    py_5reb_ms, _, _ = time_ms(_py_rolling_5reb, repeats=min(repeats, 2))
                py_per_reb_ms = py_5reb_ms / sample_rebs
                py_50reb_est_ms = py_per_reb_ms * 50.0
                rec["py_qp_lw_per_reb_ms"] = round(py_per_reb_ms, 2)
                rec["py_qp_lw_50reb_est_ms"] = round(py_50reb_est_ms, 1)
                rec["qp_lw_speedup_vs_python"] = (
                    round(py_50reb_est_ms / qp_lw_ms, 2) if qp_lw_ms > 0 else 0.0
                )
                rec["qp_lw_par_speedup_vs_python"] = (
                    round(py_50reb_est_ms / qp_lw_par_ms, 2) if qp_lw_par_ms > 0 else 0.0
                )
                py_str += (
                    f" | py_QP_LW(50~)={py_50reb_est_ms:8.1f} ms "
                    f"(to=0.002: {py_50reb_est_ms / qp_lw_ms:4.1f}x, "
                    f"to=0 par: {py_50reb_est_ms / qp_lw_par_ms:5.1f}x)"
                )

        rows.append(rec)
        print(
            f"  N={n_assets:4d} | cov_lw={lw_1_ms:6.3f} ms/d | KKT(50)={kkt_ms:5.1f} ms | "
            f"QP_diag(50)={qp_diag_ms:6.1f} ms | "
            f"QP_LW(50)={qp_lw_ms:7.1f} ms ({qp_lw_ms / 50.0:5.2f}/reb) | "
            f"QP_LW_par(50)={qp_lw_par_ms:6.1f} ms{py_str}"
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage-by-stage Alpha Zoo pipeline benchmark & profiler."
    )
    parser.add_argument(
        "--lake",
        type=Path,
        default=_DEFAULT_LAKE,
        help="Path to local `.data/akshare` lake for Config A (default: .data/akshare).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Median repeats after 1 warmup when single run < 15s (default: 3).",
    )
    parser.add_argument(
        "--include-n2000",
        action="store_true",
        help="Also benchmark key stages at T=500, N=2000 (1.0M cells).",
    )
    parser.add_argument(
        "--skip-pandas",
        action="store_true",
        help="Skip the Pandas/NumPy Alpha158 baseline.",
    )
    parser.add_argument(
        "--skip-hotspots",
        action="store_true",
        help="Skip the 450-factor individual hotspot & isolated operator microbenchmark.",
    )
    parser.add_argument(
        "--skip-qp",
        action="store_true",
        help="Skip the N=50..1000 covariance & Clarabel QP scaling sweep.",
    )
    parser.add_argument(
        "--only-qp",
        action="store_true",
        help="Run only the N=50..1000 covariance & Clarabel QP scaling sweep.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save full structured benchmark results as JSON.",
    )
    args = parser.parse_args()

    meta = {
        "platform": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "alfars_version": al.__version__,
        "repeats": args.repeats,
    }
    print(
        f"=== alfa.rs Alpha Zoo Pipeline Profiler ===\n"
        f"Host: {meta['platform']} | CPUs: {meta['cpu_count']} | "
        f"Python: {meta['python']} | alfars: {meta['alfars_version']}"
    )

    report: dict[str, Any] = {"meta": meta, "configs": {}}

    # Config A: Live `.data/akshare` (955 x 30 = 28.6k cells, 431 factors)
    state_file = args.lake / "_akshare_state.json"
    if not args.only_qp and state_file.is_file():
        state = json.loads(state_file.read_text(encoding="utf-8"))
        st = state["tables"]["stock_daily"]
        lake = AkShareLake(args.lake)
        spec_a = lake.data_spec("stock", benchmark_index="000300.SH", benchmark_lag=0)
        report["configs"]["A_live_akshare"] = _profile_config_core(
            "A: LIVE AkShare (955 x 30, 431 factors)",
            spec_a,
            st["min_date"],
            st["max_date"],
            has_industry=False,
            parquet_path=None,
            wide_dfs=None,
            repeats=args.repeats,
            run_pandas=False,
            run_eval_many=True,
            run_blend_and_bt=True,
        )
    elif not args.only_qp:
        print(f"[Skip Config A] AkShare lake not found at {args.lake}")

    with tempfile.TemporaryDirectory(prefix="alfars_zoo_prof_") as td:
        tmp_root = Path(td)

        if not args.only_qp:
            # Config B: Synthetic 500 x 500 (250,000 cells, 450 factors)
            panel_b = _make_synthetic_panel(
                tmp_root / "cfg_b",
                n_days=500,
                n_assets=500,
                seed=20261213,
                with_wide_dfs=not args.skip_pandas,
            )
            report["configs"]["B_synth_500x500"] = _profile_config_core(
                "B: Synthetic Stress Panel (500 x 500, 450 factors)",
                panel_b["spec"],
                panel_b["start"],
                panel_b["end"],
                has_industry=True,
                parquet_path=panel_b["stock_path"],
                wide_dfs=panel_b["wide"],
                repeats=args.repeats,
                run_pandas=not args.skip_pandas,
                run_eval_many=True,
                run_blend_and_bt=True,
            )
            panel_b["wide"] = None
            gc.collect()

            # Hotspots & Per-Operator Microbenchmark at 500 x 500
            if not args.skip_hotspots:
                report["hotspots_500x500"] = _profile_hotspots_500x500(
                    panel_b["spec"],
                    panel_b["start"],
                    panel_b["end"],
                    repeats=args.repeats,
                )

            # Config C: Synthetic 500 x 1,000 (500,000 cells, 450 factors)
            panel_c = _make_synthetic_panel(
                tmp_root / "cfg_c",
                n_days=500,
                n_assets=1000,
                seed=20261214,
                with_wide_dfs=not args.skip_pandas,
            )
            report["configs"]["C_synth_500x1000"] = _profile_config_core(
                "C: Full-Market Stress Panel (500 x 1,000, 450 factors)",
                panel_c["spec"],
                panel_c["start"],
                panel_c["end"],
                has_industry=True,
                parquet_path=panel_c["stock_path"],
                wide_dfs=panel_c["wide"],
                repeats=args.repeats,
                run_pandas=not args.skip_pandas,
                run_eval_many=True,
                run_blend_and_bt=True,
            )
            panel_c["wide"] = None
            gc.collect()

            # Optional Config D: 500 x 2,000 (1,000,000 cells, key stages)
            if args.include_n2000:
                panel_d = _make_synthetic_panel(
                    tmp_root / "cfg_d",
                    n_days=500,
                    n_assets=2000,
                    seed=20261215,
                    with_wide_dfs=False,
                )
                report["configs"]["D_synth_500x2000"] = _profile_config_core(
                    "D: 2,000-Stock Key Stages (500 x 2,000, 450 factors)",
                    panel_d["spec"],
                    panel_d["start"],
                    panel_d["end"],
                    has_industry=True,
                    parquet_path=None,
                    wide_dfs=None,
                    repeats=1,
                    run_pandas=False,
                    run_eval_many=False,
                    run_blend_and_bt=False,
                )
                gc.collect()

        # Covariance & Clarabel QP Scaling (`N = 50, 100, 300, 500, 1000`)
        if not args.skip_qp:
            report["covariance_and_qp"] = _profile_covariance_and_qp(
                tmp_root / "qp_sweep",
                repeats=args.repeats,
                run_python_baseline=not args.skip_pandas,
            )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved full JSON profile to {args.json_out}")


if __name__ == "__main__":
    main()
