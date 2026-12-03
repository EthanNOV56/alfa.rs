"""Regression & performance suite for AF-008: eval_many lag wrapping & columnar 1d_panel Parquet load."""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl

from alfars import AlfarsLab


def test_af008_eval_many_wrapping_and_columnar_1d_panel_perf():
    rng = np.random.default_rng(42)
    T, N = 484, 659
    dt_series = pl.date_range(pl.date(2023, 1, 1), pl.date(2024, 12, 31), eager=True)[:T]
    dates = dt_series.dt.strftime("%Y%m%d").to_list()
    end_iso = dt_series[-1].isoformat()
    codes = [f"11{i:04d}.SH" for i in range(N)]

    df = pl.DataFrame(
        {
            "ts_code": np.repeat(codes, T),
            "trade_date": np.tile(dates, N),
            "cb_close": rng.uniform(80.0, 140.0, size=T * N),
            "conv_prem": rng.uniform(5.0, 50.0, size=T * N),
            "conv_val": rng.uniform(70.0, 130.0, size=T * N),
        }
    )
    exprs = {
        f"f_{i}": f"ts_mean(cb_close, {5 + (i % 20)}) + conv_prem * {0.1 + 0.01 * i:.2f}"
        for i in range(50)
    }

    with tempfile.TemporaryDirectory() as td:
        pq_path = Path(td) / "panel_1d.parquet"
        df.write_parquet(pq_path)

        with AlfarsLab.from_parquet(pq_path, fields=["cb_close", "conv_prem", "conv_val"]) as lab:
            lab.set_cutoff(end_iso)
            lab.set_data_range("2023-01-01", end_iso)

            t0 = time.perf_counter()
            r_cold = lab.factor.eval_many_raw(exprs)
            t_cold = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            r_raw = lab.factor.eval_many_raw(exprs)
            t_raw = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            r_lag = lab.factor.eval_many(exprs)
            t_lag = (time.perf_counter() - t0) * 1000.0

            assert r_cold["succeeded"] == 50 and r_cold["failed"] == 0
            assert r_raw["succeeded"] == 50 and r_raw["failed"] == 0
            assert r_lag["succeeded"] == 50 and r_lag["failed"] == 0

            # Correctness: lagged Factor values[1:] must equal raw values[:-1] and row 0 must be NaN
            f0 = r_lag["factors"]["f_0"]
            assert f0.lag_sessions == 1
            assert np.all(np.isnan(f0.values[0]))
            np.testing.assert_allclose(f0.values[1:], r_raw["values"]["f_0"][:-1], equal_nan=True)

            # Direct eval == eval_many deterministic fingerprint equivalence (F2)
            f0_direct = lab.factor.eval(exprs["f_0"])
            assert f0.deterministic_fingerprint == f0_direct.deterministic_fingerprint

            # Lazy load of 3rd column (conv_val) hits zero-copy columnar Pool fast path
            t0 = time.perf_counter()
            r_div = lab.factor.eval_raw("cb_close / conv_val")
            t_lazy_col = (time.perf_counter() - t0) * 1000.0
            assert r_div["values"].shape == (T, N)

            # Verification budgets (allow modest wall-clock headroom on shared CI runners)
            ci_scale = 4.0 if os.environ.get("CI") else 1.0
            assert t_lag < 500.0 * ci_scale, (
                f"eval_many warm too slow: {t_lag:.1f}ms (raw={t_raw:.1f}ms)"
            )
            assert (t_cold - t_raw) < 150.0 * ci_scale, (
                f"cold 1d_panel load delta too slow: {t_cold - t_raw:.1f}ms"
            )
            assert t_lazy_col < 150.0 * ci_scale, f"lazy 1-field load too slow: {t_lazy_col:.1f}ms"
