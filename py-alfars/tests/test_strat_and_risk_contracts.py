"""End-to-end Python contract, external oracle (SciPy/NumPy/Polars), and PIT truncation
certification tests for alfa.rs v0.9.0 (AF-062, AF-065..AF-077A, AF-079, AF-080).

Synthetic-data discipline: all market panels, fundamental filings, corporate events,
and option/bond inputs in this module are explicitly constructed mathematical and
regression fixtures (never presented as real market evidence), cross-checked against
independent external oracles and physical future truncation (`lab.audit_truncation(..., tol=0.0)`).
"""

from __future__ import annotations

import ctypes
import datetime as dt
import math
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import alfars as al

try:
    from scipy import special as sp_special
    from scipy import stats as sp_stats
except ImportError:  # pragma: no cover - scipy is installed in workspace .venv
    sp_special = None
    sp_stats = None


def _bday_strs(start: dt.date, count: int) -> list[str]:
    out: list[str] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur.strftime("%Y-%m-%d"))
        cur += dt.timedelta(days=1)
    return out


def _make_df_lab(
    df: pl.DataFrame,
    *,
    cutoff: str | None = None,
    calendar_dates: list[str] | None = None,
    data_range: tuple[str, str] | None = None,
) -> al.AlfarsLab:
    dates = sorted(df["trade_date"].unique().to_list())
    eff_cutoff = cutoff or dates[-1]
    eff_range = data_range or (dates[0], eff_cutoff)
    lab = al.AlfarsLab.from_dataframe(
        df,
        calendar_dates=calendar_dates,
        allow_custom_fields=True,
        cutoff=eff_cutoff,
        data_range=eff_range,
    )
    lab.set_cutoff(eff_cutoff)
    lab.set_data_range(eff_range[0], eff_range[1])
    return lab


# ---------------------------------------------------------------------------
# AF-065: group_* aggregations, cs_std, cs_wmean
# ---------------------------------------------------------------------------


def test_af065_group_stats_cs_std_and_cs_wmean():
    dates = _bday_strs(dt.date(2024, 1, 2), 3)
    codes = ["A1", "A2", "A3", "A4", "A5", "A6", "A7"]
    # Per date:
    # G1 active: A1=10, A2=20, A3=40; A4=1000 is OUTSIDE universe mask
    # G2 active: A5=50, A6=70
    # Null/NaN group: A7=90 (ind=None -> NaN group must be isolated & yield NaN)
    rows: list[dict[str, object]] = []
    for d in dates:
        vals = [10.0, 20.0, 40.0, 1000.0, 50.0, 70.0, 90.0]
        inds = ["G1", "G1", "G1", "G1", "G2", "G2", None]
        weights = [1.0, 2.0, 3.0, 100.0, 4.0, 6.0, 5.0]
        univ = [1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]
        for c, v, g, w, u in zip(codes, vals, inds, weights, univ, strict=True):
            rows.append(
                {
                    "trade_date": d,
                    "ts_code": c,
                    "open": v,
                    "high": v,
                    "low": v,
                    "close": v,
                    "volume": w,
                    "ind": g,
                    "in_u": u,
                }
            )

    df = pl.DataFrame(rows)
    with _make_df_lab(df) as lab:
        lab.universe.from_field("active_u", "in_u")

        def raw(expr: str) -> np.ndarray:
            res = lab.factor.eval_raw(expr, mask="active_u")
            assert res["codes"] == codes
            return res["values"][-1]

        gmean = raw("group_mean(close, ind)")
        gsum = raw("group_sum(close, ind)")
        gstd1 = raw("group_std(close, ind)")
        gstd0 = raw("group_std(close, ind, 0)")
        gcnt = raw("group_count(close, ind)")
        grk = raw("group_rank(close, ind)")
        grkd = raw("group_rank_desc(close, ind)")
        gdem = raw("group_demean(close, ind)")
        gneu = raw("group_neutralize(close, ind)")
        gpct = raw("group_pct(close, ind)")

        # G1 active = [10, 20, 40] (A4=1000 excluded by mask!)
        g1_mean = (10.0 + 20.0 + 40.0) / 3.0
        np.testing.assert_allclose(gmean[:3], [g1_mean] * 3, rtol=0, atol=1e-12)
        np.testing.assert_allclose(gmean[4:6], [60.0, 60.0], rtol=0, atol=1e-12)
        assert math.isnan(gmean[3])  # masked out
        assert math.isnan(gmean[6])  # null group excluded

        np.testing.assert_allclose(gsum[:3], [70.0] * 3, rtol=0, atol=1e-12)
        np.testing.assert_allclose(gsum[4:6], [120.0, 120.0], rtol=0, atol=1e-12)

        exp_std1 = float(np.std([10.0, 20.0, 40.0], ddof=1))
        exp_std0 = float(np.std([10.0, 20.0, 40.0], ddof=0))
        np.testing.assert_allclose(gstd1[:3], [exp_std1] * 3, rtol=0, atol=1e-12)
        np.testing.assert_allclose(gstd0[:3], [exp_std0] * 3, rtol=0, atol=1e-12)
        np.testing.assert_allclose(gcnt[:3], [3.0, 3.0, 3.0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(gcnt[4:6], [2.0, 2.0], rtol=0, atol=1e-12)

        # group_rank & group_rank_desc: ordinal average-tie ranks in 1..n (AF-065)
        np.testing.assert_allclose(grk[:3], [1.0, 2.0, 3.0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(grkd[:3], [3.0, 2.0, 1.0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(grk[:3] / gcnt[:3], [1.0 / 3.0, 2.0 / 3.0, 1.0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(gdem[:3], [10.0 - g1_mean, 20.0 - g1_mean, 40.0 - g1_mean], atol=1e-12)
        np.testing.assert_allclose(gneu[:3], gdem[:3], atol=1e-12)

        # group_pct documented contract: values in [0, 1], strictly monotone across G1
        assert np.all((gpct[:3] >= 0.0) & (gpct[:3] <= 1.0))
        assert gpct[0] < gpct[1] < gpct[2]
        assert math.isnan(gpct[3]) and math.isnan(gpct[6])

        # cs_std and cs_wmean over active universe [10, 20, 40, 50, 70, 90] with weights [1, 2, 3, 4, 6, 5]
        active_vals = np.array([10.0, 20.0, 40.0, 50.0, 70.0, 90.0])
        active_w = np.array([1.0, 2.0, 3.0, 4.0, 6.0, 5.0])
        cstd = raw("cs_std(close)")
        cwmean = raw("cs_wmean(close, volume)")
        exp_cstd = float(np.std(active_vals, ddof=1))
        exp_cwmean = float(np.sum(active_vals * active_w) / np.sum(active_w))
        for idx in (0, 1, 2, 4, 5, 6):
            assert math.isclose(cstd[idx], exp_cstd, abs_tol=1e-12)
            assert math.isclose(cwmean[idx], exp_cwmean, abs_tol=1e-12)
        assert math.isnan(cstd[3]) and math.isnan(cwmean[3])


# ---------------------------------------------------------------------------
# AF-066: ts core ops, min_samples parity, cal_trading_days_between, 3-val cmp
# ---------------------------------------------------------------------------


def test_af066_ts_core_ops_min_samples_cal_days_and_nan_cmp():
    all_cal = _bday_strs(dt.date(2024, 1, 2), 20)
    panel_dates = all_cal[:8]
    # Maturity date is post-cutoff (all_cal[15] > panel_dates[-1])!
    maturity_epoch = float((dt.date.fromisoformat(all_cal[15]) - dt.date(1970, 1, 1)).days)

    close_s = [10.0, 12.0, 11.0, 14.0, 16.0, 15.0, 18.0, 20.0]
    close_nan_s = [float("nan"), 10.0, 12.0, float("nan"), 14.0, 16.0, 15.0, 18.0]
    vol_s = [2.0, 5.0, 3.0, 8.0, 10.0, 9.0, 13.0, 15.0]
    cond_s = [0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0]

    rows = []
    for i, d in enumerate(panel_dates):
        d_epoch = float((dt.date.fromisoformat(d) - dt.date(1970, 1, 1)).days)
        rows.append(
            {
                "trade_date": d,
                "ts_code": "A1",
                "open": close_s[i],
                "high": close_s[i],
                "low": close_s[i],
                "close": close_s[i],
                "close_nan": close_nan_s[i],
                "volume": vol_s[i],
                "cond": cond_s[i],
                "c_big": 100000.1,
                "d_cur": d_epoch,
                "d_mat": maturity_epoch,
            }
        )

    df = pl.DataFrame(rows)
    with _make_df_lab(df, calendar_dates=all_cal) as lab:
        def raw(expr: str) -> np.ndarray:
            return lab.factor.eval_raw(expr)["values"][:, 0]

        # ts_var, ts_zscore, ts_rankcorr, ts_streak
        tvar = raw("ts_var(close, 3)")
        assert math.isclose(tvar[2], float(np.var(close_s[:3], ddof=1)), abs_tol=1e-12)
        tz = raw("ts_zscore(close, 3)")
        w3 = np.array(close_s[:3])
        assert math.isclose(tz[2], (w3[-1] - w3.mean()) / np.std(w3, ddof=1), abs_tol=1e-12)
        assert math.isnan(raw("ts_zscore(c_big, 4)")[-1])

        rc = raw("ts_rankcorr(close, volume, 4, 3)")
        assert math.isfinite(rc[-1]) and rc[-1] > 0.8
        assert math.isnan(raw("ts_rankcorr(close, c_big, 4, 3)")[-1])

        stk = raw("ts_streak(cond)")
        np.testing.assert_allclose(stk, [0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 0.0], atol=1e-12)

        # ts_cond_*
        np.testing.assert_allclose(raw("ts_cond_count(close, cond, 3)")[3], 3.0, atol=1e-12)
        np.testing.assert_allclose(raw("ts_cond_sum(close, cond, 3)")[3], 12.0 + 11.0 + 14.0, atol=1e-12)
        np.testing.assert_allclose(raw("ts_cond_mean(close, cond, 3)")[3], (12.0 + 11.0 + 14.0) / 3.0, atol=1e-12)
        np.testing.assert_allclose(
            raw("ts_cond_std(close, cond, 3)")[3],
            float(np.std([12.0, 11.0, 14.0], ddof=1)),
            atol=1e-12,
        )
        np.testing.assert_allclose(raw("ts_cond_max(close, cond, 3)")[3], 14.0, atol=1e-12)
        np.testing.assert_allclose(raw("ts_cond_min(close, cond, 3)")[3], 11.0, atol=1e-12)

        # ts_topk_mean
        assert math.isclose(raw("ts_topk_mean(close, 3, 2)")[2], (12.0 + 11.0) / 2.0, abs_tol=1e-12)
        assert math.isclose(raw("ts_topk_mean(close, 3, 2, 0)")[2], (10.0 + 11.0) / 2.0, abs_tol=1e-12)

        # cumprod, cummax, cummin, ts_expanding_mean/std
        assert math.isclose(raw("cumprod(close)")[2], 10.0 * 12.0 * 11.0, abs_tol=1e-10)
        np.testing.assert_allclose(raw("cummax(close)")[:4], [10.0, 12.0, 12.0, 14.0], atol=1e-12)
        np.testing.assert_allclose(raw("cummin(close)")[:4], [10.0, 10.0, 10.0, 10.0], atol=1e-12)
        assert math.isclose(raw("ts_expanding_mean(close_nan, 2)")[2], 11.0, abs_tol=1e-12)
        assert math.isclose(
            raw("ts_expanding_std(close_nan, 2)")[2],
            float(np.std([10.0, 12.0], ddof=1)),
            abs_tol=1e-12,
        )

        # clip / clamp / signed_power
        cl = raw("clip(close_nan, 11.0, 15.0)")
        assert math.isnan(cl[0]) and cl[1] == 11.0 and cl[2] == 12.0 and cl[5] == 15.0
        assert math.isnan(raw("clamp(close, 15.0, 11.0)")[0])
        sp = raw("signed_power(close - 12.0, 0.5)")
        assert math.isclose(sp[0], -math.sqrt(2.0), abs_tol=1e-12)
        assert math.isclose(sp[1], 0.0, abs_tol=1e-12)
        assert math.isclose(sp[3], math.sqrt(2.0), abs_tol=1e-12)

        # ts_mad partial-window fix + ts_regresi / ts_slope / ts_rsquare / returns(x, k)
        mad_min = raw("ts_mad(close_nan, 4, 2)")
        mad_leg = raw("ts_mad(close_nan, 4)")
        assert math.isfinite(mad_min[2]) and math.isnan(mad_leg[2])
        assert math.isfinite(raw("ts_slope(close_nan, 4, 2)")[2])
        assert math.isfinite(raw("ts_regresi(close, volume, 4, 2)")[3])
        assert math.isfinite(raw("ts_rsquare(close, volume, 4, 3)")[3])
        assert math.isclose(raw("returns(close, 2)")[2], 11.0 / 10.0 - 1.0, abs_tol=1e-12)

        # 3-valued comparisons, 2-valued NaN-safe ne_safe, & frozen v2 ne(NaN, 10.0) == 1.0 compatibility
        ne_v2 = raw("ne(close_nan, 10.0)")
        assert ne_v2[0] == 1.0
        ne_s = raw("ne_safe(close_nan, 10.0)")
        assert ne_s[0] == 0.0 and ne_s[1] == 0.0 and ne_s[2] == 1.0
        for op in ("eq3", "ne3", "gt3", "ge3", "lt3", "le3"):
            assert math.isnan(raw(f"{op}(close_nan, 10.0)")[0])

        # cal_trading_days_between with POST-CUTOFF maturity date + tol=0.0 truncation invariance!
        cal_td = raw("cal_trading_days_between(d_cur, d_mat)")
        # Row 0 is all_cal[0], d_mat is all_cal[15] -> 15 trading days remaining
        assert cal_td[0] == 15.0 and cal_td[5] == 10.0
        audit = lab.audit_truncation(
            lambda sub: sub.factor.eval("cal_trading_days_between(d_cur, d_mat)"),
            trunc_dates=[panel_dates[4], panel_dates[6]],
            tol=0.0,
        )
        assert audit.passed, audit.per_date
        assert audit.max_abs_diff == 0.0


# ---------------------------------------------------------------------------
# AF-067: ts_ema_dynamic & ts_ewm_* moments / WLS
# ---------------------------------------------------------------------------


def test_af067_dynamic_ema_and_ewm_moments():
    dates = _bday_strs(dt.date(2024, 1, 2), 12)
    x_s = [float(i + 1) + 0.1 * ((i % 3) - 1) for i in range(12)]
    y_s = [2.5 + 1.8 * x for x in x_s]
    alpha_s = [0.5, 0.3, 1.3, 0.2, 0.4, 0.5, 0.6, 0.2, 0.3, 0.5, 0.4, 0.25]

    rows = [
        {
            "trade_date": d,
            "ts_code": "A1",
            "open": y_s[i],
            "high": y_s[i],
            "low": y_s[i],
            "close": x_s[i],
            "y_lin": y_s[i],
            "alpha_col": alpha_s[i],
            "c_big": 100000.1,
        }
        for i, d in enumerate(dates)
    ]
    df = pl.DataFrame(rows)
    with _make_df_lab(df) as lab:
        def raw(expr: str) -> np.ndarray:
            return lab.factor.eval_raw(expr)["values"][:, 0]

        # Legacy ts_ema_var still works
        legacy = raw("ts_ema_var(close, 0.2)")
        assert math.isfinite(legacy[-1]) and legacy[-1] > 0.0

        # ts_ema_dynamic clamps alpha=1.3 -> 1.0, so at t=2 output == close[2]
        dyn = raw("ts_ema_dynamic(close, alpha_col)")
        assert math.isclose(dyn[2], x_s[2], abs_tol=1e-12)

        # Independent oracle for EWM moments (halflife=3.0, adjust=False, ignore_nulls=True)
        lam = 2.0 ** (-1.0 / 3.0)
        a = 1.0 - lam
        mean = x_s[0]
        var_biased = 0.0
        sum_w = 1.0
        sum_w2 = 1.0
        for t in range(1, len(x_s)):
            delta = x_s[t] - mean
            mean += a * delta
            var_biased = (1.0 - a) * (var_biased + a * delta * delta)
            sum_w = (1.0 - a) * sum_w + a
            sum_w2 = (1.0 - a) * (1.0 - a) * sum_w2 + a * a
        var_unbiased = var_biased / (1.0 - sum_w2 / (sum_w * sum_w))
        ev = raw("ts_ewm_var(close, 3.0, 2, 0)")
        es = raw("ts_ewm_std(close, 3.0, 2, 0)")
        ev_b = raw("ts_ewm_var(close, 3.0, 2, 1)")
        assert math.isclose(ev[-1], var_unbiased, rel_tol=1e-10, abs_tol=1e-12)
        assert math.isclose(es[-1], math.sqrt(var_unbiased), rel_tol=1e-10, abs_tol=1e-12)
        assert math.isclose(ev_b[-1], var_biased, rel_tol=1e-10, abs_tol=1e-12)

        # EWM WLS beta/alpha/resid on exact linear relation y = 2.5 + 1.8 * x
        ecov = raw("ts_ewm_cov(y_lin, close, 3.0, 2, 0)")
        ebeta = raw("ts_ewm_beta(y_lin, close, 3.0, 3)")
        ealpha = raw("ts_ewm_alpha(y_lin, close, 3.0, 3)")
        eresid = raw("ts_ewm_resid(y_lin, close, 3.0, 3)")
        assert math.isclose(ecov[-1] / ev[-1], 1.8, rel_tol=1e-10, abs_tol=1e-10)
        assert math.isclose(ebeta[-1], 1.8, abs_tol=1e-10)
        assert math.isclose(ealpha[-1], 2.5, abs_tol=1e-10)
        assert math.isclose(eresid[-1], 0.0, abs_tol=1e-10)
        assert math.isnan(raw("ts_ewm_beta(y_lin, c_big, 3.0, 3)")[-1])


# ---------------------------------------------------------------------------
# AF-068: ts_multi_{ols,wls}_* and ts_poly_*
# ---------------------------------------------------------------------------


def test_af068_rolling_multi_ols_wls_and_poly_ols():
    n = 30
    dates = _bday_strs(dt.date(2024, 1, 2), n)
    rows = []
    for i, d in enumerate(dates):
        t = float(i)
        x1 = t * 0.5 + math.sin(t)
        x2 = math.cos(t * 0.7) + 0.1 * t
        y = 1.5 + 2.0 * x1 - 3.0 * x2
        y_poly = 3.0 + 0.4 * t + 0.02 * t * t
        y_cubic = 1.0 - 0.2 * t + 0.01 * t * t - 0.001 * t * t * t
        rows.append(
            {
                "trade_date": d,
                "ts_code": "A1",
                "open": y,
                "high": y,
                "low": y,
                "close": y,
                "x1": x1,
                "x2": x2,
                "wgt": 1.0 + float(i % 5),
                "y_poly": y_poly,
                "y_cubic": y_cubic,
                "y_const": 100000.1,
            }
        )

    df = pl.DataFrame(rows)
    with _make_df_lab(df) as lab:
        def raw(expr: str) -> np.ndarray:
            return lab.factor.eval_raw(expr)["values"][:, 0]

        assert math.isclose(raw("ts_multi_ols_beta(close, [x1, x2], 10, 0)")[-1], 1.5, abs_tol=1e-9)
        assert math.isclose(raw("ts_multi_ols_beta(close, [x1, x2], 10, 1)")[-1], 2.0, abs_tol=1e-9)
        assert math.isclose(raw("ts_multi_ols_beta(close, x1, x2, 10, 2)")[-1], -3.0, abs_tol=1e-9)
        assert math.isclose(raw("ts_multi_ols_resid(close, [x1, x2], 10)")[-1], 0.0, abs_tol=1e-9)
        assert math.isclose(raw("ts_multi_ols_rsquare(close, [x1, x2], 10)")[-1], 1.0, abs_tol=1e-9)

        assert math.isclose(raw("ts_multi_wls_beta(close, [x1, x2], wgt, 10, 1)")[-1], 2.0, abs_tol=1e-9)
        assert math.isclose(raw("ts_multi_wls_resid(close, [x1, x2], wgt, 10)")[-1], 0.0, abs_tol=1e-9)
        assert math.isclose(raw("ts_multi_wls_rsquare(close, [x1, x2], wgt, 10)")[-1], 1.0, abs_tol=1e-9)

        # Degree 2 and degree 3 polynomial OLS + constant large-magnitude R^2 -> NaN
        assert math.isclose(raw("ts_poly_coef(y_poly, 20, 2, 2)")[-1], 0.02, abs_tol=1e-10)
        assert math.isclose(raw("ts_poly_resid(y_poly, 20, 2)")[-1], 0.0, abs_tol=1e-10)
        assert math.isclose(raw("ts_poly_rsquare(y_poly, 20, 2)")[-1], 1.0, abs_tol=1e-10)
        exp_last = 3.0 + 0.4 * 29.0 + 0.02 * 29.0 * 29.0
        assert math.isclose(raw("ts_poly_ols(y_poly, 20, 2)")[-1], exp_last, abs_tol=1e-9)
        assert math.isclose(raw("ts_poly_coef(y_cubic, 20, 3, 3)")[-1], -0.001, abs_tol=1e-9)
        assert math.isnan(raw("ts_poly_rsquare(y_const, 20, 2)")[-1])


# ---------------------------------------------------------------------------
# AF-069: cs_regbetas, cs_ind_cap_neu, cs_qbucket, cs_peer_wmean, corr-graph
# ---------------------------------------------------------------------------


def test_af069_cs_regbetas_ind_cap_neu_qbucket_peer_and_corr_graph():
    dates = _bday_strs(dt.date(2024, 1, 2), 15)
    codes = ["A1", "A2", "A3", "A4", "A5", "A6"]
    inds_singleton = ["G1", "G1", "G1", "G2", "G2", "G3"]
    y_singleton = [10.0, 20.0, 40.0, 50.0, 70.0, 90.0]

    rows = []
    for d_idx, d in enumerate(dates):
        for j, c in enumerate(codes):
            v1 = float(j + 1)
            v2 = float((j % 3) + 1)
            ret = 0.02 * math.sin(d_idx * 0.4 + j * 0.65) + 0.01 * math.cos(d_idx * (j + 2) * 0.3)
            rows.append(
                {
                    "trade_date": d,
                    "ts_code": c,
                    "open": 10.0,
                    "high": 10.0,
                    "low": 10.0,
                    "close": 2.0 + 3.0 * v1 - 1.0 * v2,
                    "x1": v1,
                    "x2": v2,
                    "cap": v1,
                    "const_x": 5.0,
                    "w": 10.0 * v1,
                    "ind_s": inds_singleton[j],
                    "y_s": y_singleton[j],
                    "ind_ab": "A" if j < 3 else "B",
                    "ret": ret,
                }
            )

    df = pl.DataFrame(rows)
    with _make_df_lab(df) as lab:
        def raw(expr: str) -> np.ndarray:
            return lab.factor.eval_raw(expr)["values"]

        # cs_ind_cap_neu singleton industry G3 -> residual == 0.0; constant regressor -> NaN
        neu = raw("cs_ind_cap_neu(y_s, cap, ind_s, 0, 3)")[0]
        np.testing.assert_allclose(
            neu,
            [8.0 / 3.0, -10.0 / 3.0, 2.0 / 3.0, -2.0, 2.0, 0.0],
            atol=1e-10,
        )
        assert np.all(np.isnan(raw("cs_ind_cap_neu(y_s, const_x, ind_s, 0, 3)")[0]))

        # cs_regbetas
        np.testing.assert_allclose(raw("cs_regbetas(close, [x1, x2], 0, 4)")[0], [2.0] * 6, atol=1e-10)
        np.testing.assert_allclose(raw("cs_regbetas(close, [x1, x2], 1, 4)")[0], [3.0] * 6, atol=1e-10)
        np.testing.assert_allclose(raw("cs_regbetas(close, x1, x2, 2, 4)")[0], [-1.0] * 6, atol=1e-10)

        # cs_qbucket
        np.testing.assert_allclose(raw("cs_qbucket(x1, 3)")[0], [1.0, 1.0, 2.0, 2.0, 3.0, 3.0], atol=1e-12)

        # cs_peer_wmean exact AF-069 oracle: A1 leave-one-out == (20*2 + 30*3) / 50 == 2.6
        pm = raw("cs_peer_wmean(x1, ind_ab, w, 1)")[0]
        assert math.isclose(pm[0], 2.6, abs_tol=1e-12)

        # cs_mean_abs_tscorr, cs_topk_corr_mean, cs_topk_corr_csad
        mc = raw("cs_mean_abs_tscorr(ret, 10, 6)")
        tkm = raw("cs_topk_corr_mean(ret, 10, 2, 6)")
        csad = raw("cs_topk_corr_csad(ret, 10, 2, 6)")
        assert np.all(np.isnan(mc[:5]))
        assert np.all(np.isfinite(mc[5:]))
        assert np.all(np.isfinite(tkm[5:]))
        assert np.all(np.isfinite(csad[5:]) & (csad[5:] >= 0.0))


# ---------------------------------------------------------------------------
# AF-070 & AF-071: Finmath in BOTH DataSpec.derived and Expr DSL
# ---------------------------------------------------------------------------


def test_af070_af071_finmath_in_dataspec_derived_and_expr_dsl():
    dates = _bday_strs(dt.date(2024, 1, 2), 3)
    primary = pl.DataFrame(
        {
            "ts_code": ["B1", "B2"] * len(dates),
            "trade_date": [d for d in dates for _ in range(2)],
            "open": [96.0, 98.0] * len(dates),
            "high": [96.0, 98.0] * len(dates),
            "low": [96.0, 98.0] * len(dates),
            "close": [96.0, 98.0] * len(dates),
            "volume": [1000.0, 1000.0] * len(dates),
            "rem_y": [2.0, 6.0] * len(dates),
            "redemp": [103.0, 110.0] * len(dates),
            "avg_cpn": [1.35, 1.0] * len(dates),
            "spot": [12.0, 12.0] * len(dates),
            "strike": [10.0, 10.0] * len(dates),
            "tau": [3.0, 1.0] * len(dates),
            "vol": [0.35, 0.35] * len(dates),
            "rf": [0.025, 0.025] * len(dates),
            "cs": [0.02, 0.02] * len(dates),
            "opt_px": [2.5, 1.5] * len(dates),
            "fwd": [12.0, -2.0] * len(dates),
            "k_fwd": [10.0, -3.0] * len(dates),
            "eq": [100.0, 100.0] * len(dates),
            "debt": [60.0, 60.0] * len(dates),
        }
    )

    spec = al.DataSpec(
        primary=primary,
        derived={
            "d_ytm_incl": "bond_ytm(close, rem_y, redemp, avg_cpn, 0, 1)",
            "d_irr_put": "cashflow_irr(close, 1.35, 1.0, 103.0, 2.0)",
            "d_irr_cb6": "cashflow_irr(close, 0.3, 1.0, 0.5, 2.0, 1.0, 3.0, 1.5, 4.0, 2.0, 5.0, 110.0, 6.0)",
            "d_tf_cb": "tf_binomial_cb(spot, strike, 100.0, 110.0, 3.0, rf, vol, cs, 50, 130.0, 0.0, 103.0, 1.0, 103.0, 0.015, 1.0)",
            "d_bs_call": "bs_call(spot, strike, tau, vol, rf)",
            "d_bs_put": "bs_put(spot, strike, tau, vol, rf)",
            "d_bs_delta": "bs_delta(spot, strike, tau, vol, rf)",
            "d_bs_gamma": "bs_gamma(spot, strike, tau, vol, rf)",
            "d_bs_vega": "bs_vega(spot, strike, tau, vol, rf)",
            "d_bs_theta": "bs_theta(spot, strike, tau, vol, rf)",
            "d_b76_iv": "black76_iv(opt_px, fwd, k_fwd, 1.0, rf, 1)",
            "d_bach_iv": "bachelier_iv(opt_px, fwd, k_fwd, 1.0, rf, 1)",
            "d_merton": "merton_dd(eq, debt, vol, rf)",
        },
        allow_custom_fields=True,
    )

    with al.AlfarsLab.from_data_spec(spec, cutoff=dates[-1]) as lab:
        def raw(expr: str) -> np.ndarray:
            return lab.factor.eval_raw(expr)["values"][0]

        # AF-070 DataSpec.derived & Expr DSL parity
        ytm_d = raw("d_ytm_incl")[0]
        ytm_e = raw("bond_ytm(close, rem_y, redemp, avg_cpn, 0, 1)")[0]
        assert math.isclose(ytm_d, 0.042872, abs_tol=1e-5)
        assert math.isclose(ytm_e, ytm_d, abs_tol=1e-12)

        irr_put_d = raw("d_irr_put")[0]
        irr_put_e = raw("cashflow_irr(close, 1.35, 1.0, 103.0, 2.0)")[0]
        assert math.isclose(irr_put_d, ytm_d, abs_tol=1e-11)
        assert math.isclose(irr_put_e, ytm_d, abs_tol=1e-11)

        irr_cb6_d = raw("d_irr_cb6")[1]
        irr_cb6_e = raw(
            "cashflow_irr(close, 0.3, 1.0, 0.5, 2.0, 1.0, 3.0, 1.5, 4.0, 2.0, 5.0, 110.0, 6.0)"
        )[1]
        assert math.isclose(irr_cb6_d, 0.027955, abs_tol=1e-5)
        assert math.isclose(irr_cb6_e, irr_cb6_d, abs_tol=1e-12)

        # AF-071 DataSpec.derived & Expr DSL parity
        tf_d = raw("d_tf_cb")[0]
        tf_e = raw(
            "tf_binomial_cb(spot, strike, 100.0, 110.0, 3.0, rf, vol, cs, 50, 130.0, 0.0, 103.0, 1.0, 103.0, 0.015, 1)"
        )[0]
        assert math.isclose(tf_d, 125.998000, abs_tol=1e-4)
        assert math.isclose(tf_e, tf_d, abs_tol=1e-12)

        c_d, c_e = raw("d_bs_call")[0], raw("bs_call(spot, strike, tau, vol, rf)")[0]
        p_d, p_e = raw("d_bs_put")[0], raw("bs_put(spot, strike, tau, vol, rf)")[0]
        assert math.isclose(c_d, 4.111977, abs_tol=1e-5) and math.isclose(c_e, c_d, abs_tol=1e-12)
        assert math.isclose(p_e, p_d, abs_tol=1e-12)
        assert math.isclose(c_e - p_e, 12.0 - 10.0 * math.exp(-0.025 * 3.0), abs_tol=1e-12)
        assert math.isclose(raw("d_bs_delta")[0], raw("bs_delta(spot, strike, tau, vol, rf)")[0], abs_tol=1e-12)
        assert raw("bs_gamma(spot, strike, tau, vol, rf)")[0] > 0.0
        assert raw("bs_vega(spot, strike, tau, vol, rf)")[0] > 0.0
        assert raw("bs_theta(spot, strike, tau, vol, rf)")[0] < 0.0

        b76_d = raw("d_b76_iv")
        b76_e = raw("black76_iv(opt_px, fwd, k_fwd, 1.0, rf, 1)")
        assert math.isclose(b76_d[0], b76_e[0], abs_tol=1e-12) and b76_e[0] > 0.1
        assert math.isnan(b76_d[1]) and math.isnan(b76_e[1])

        bach_d = raw("d_bach_iv")
        bach_e = raw("bachelier_iv(opt_px, fwd, k_fwd, 1.0, rf, 1)")
        # Negative forward/strike (-2.0, -3.0) succeeds cleanly in both DataSpec & Expr DSL!
        assert math.isfinite(bach_d[1]) and bach_d[1] > 0.0
        assert math.isclose(bach_d[1], bach_e[1], abs_tol=1e-12)

        dd_d = raw("d_merton")[0]
        dd_e = raw("merton_dd(eq, debt, vol, rf)")[0]
        assert 3.0 < dd_d < 6.0 and math.isclose(dd_d, dd_e, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# AF-072: t_cdf, norm_inv, ts_arma_resi, ts_hill, ts_gpd_gamma, ts_es, ts_mdd
# ---------------------------------------------------------------------------


def test_af072_distributions_arma_evt_es_and_mdd():
    n = 60
    dates = _bday_strs(dt.date(2024, 1, 2), n)
    rng = np.random.default_rng(2026)
    eps = rng.normal(0.0, 0.01, size=n)
    ar1 = np.zeros(n)
    for t in range(1, n):
        ar1[t] = 0.6 * ar1[t - 1] + eps[t]
    arma11 = np.zeros(n)
    for t in range(1, n):
        arma11[t] = 0.5 * arma11[t - 1] + eps[t] - 0.3 * eps[t - 1]

    t_vals = np.linspace(-2.5, 2.5, n)
    p_vals = np.linspace(0.02, 0.98, n)
    # Heavy-tailed Pareto-like series so GPD POT shape xi lies strictly inside (-0.5, 0.99)
    tail_x = np.array([1.0 + math.exp(0.6 * (i % 10)) for i in range(n)], dtype=float)
    nav = 100.0 * np.exp(np.cumsum(0.002 * np.sin(np.arange(n) * 0.4) - 0.003 * ((np.arange(n) % 7) == 3)))

    df = pl.DataFrame(
        {
            "trade_date": dates,
            "ts_code": ["A1"] * n,
            "open": nav,
            "high": nav,
            "low": nav,
            "close": nav,
            "volume": [100.0] * n,
            "x_t": t_vals,
            "df_col": [5.0] * n,
            "p_col": p_vals,
            "ar1": ar1,
            "arma11": arma11,
            "tail_x": tail_x,
        }
    )

    with _make_df_lab(df) as lab:
        def raw(expr: str) -> np.ndarray:
            return lab.factor.eval_raw(expr)["values"][:, 0]

        tc = raw("t_cdf(x_t, df_col)")
        ni = raw("norm_inv(p_col)")
        if sp_stats is not None and sp_special is not None:
            np.testing.assert_allclose(tc, sp_stats.t.cdf(t_vals, df=5.0), rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(ni, sp_special.ndtri(p_vals), rtol=1e-6, atol=1e-6)
        else:
            # Exact df=1 Cauchy & normal CDF roundtrip fallback
            assert math.isclose(tc[n // 2], 0.5, abs_tol=0.05)
            assert ni[0] < 0.0 < ni[-1]

        res_ar1 = raw("ts_arma_resi(ar1, 30, 1, 0)")
        res_arma11 = raw("ts_arma_resi(arma11, 50, 1, 1)")
        assert np.all(np.isfinite(res_ar1[30:]))
        assert np.all(np.isfinite(res_arma11[50:]))

        hill = raw("ts_hill(tail_x, 10, 0.3)")
        gpd = raw("ts_gpd_gamma(tail_x, 10, 0.4)")
        es = raw("ts_es(tail_x, 10, 0.2)")
        mdd = raw("ts_mdd(close, 10)")
        mdd_dur = raw("ts_mdd_dur(close, 10)")
        assert math.isfinite(hill[-1]) and hill[-1] > 0.0
        assert math.isfinite(gpd[-1]) and -0.5 < gpd[-1] < 0.99
        assert math.isfinite(es[-1])
        assert math.isfinite(mdd[-1]) and 0.0 <= mdd[-1] <= 1.0
        assert math.isfinite(mdd_dur[-1]) and mdd_dur[-1] >= 0.0


# ---------------------------------------------------------------------------
# AF-073A: crowd_contrast, volume_clock_vpin, ekop_pin_mle
# ---------------------------------------------------------------------------


def test_af073a_crowd_contrast_vpin_and_ekop_pin():
    dates = _bday_strs(dt.date(2024, 1, 2), 40)
    rows = []
    for t, d in enumerate(dates):
        p0 = 100.0 + 0.5 * t + (-0.2 if t % 3 == 0 else 0.3)
        v0 = 1.0e9 if t == 25 else 100.0
        b_inf, s_inf = (170.0, 50.0) if t % 4 == 0 else ((50.0, 170.0) if t % 4 == 1 else (50.0, 50.0))
        assets = [
            ("A1", p0, v0, 10.0, 1.0, 1.0, b_inf, s_inf),
            ("A2", p0 + 1.0, 100.0, 20.0, 1.0, 1.0, b_inf * 1e4, s_inf * 1e4),
            ("A3", p0 + 2.0, 100.0, 30.0, 2.0, 1.0, 50.0, 50.0),
            ("A4", p0 + 3.0, 100.0, 50.0, 2.0, 1.0, 0.0, 0.0),
            ("A5", p0 + 4.0, 100.0, 9999.0, 1.0, 0.0, 50.0, 50.0),
        ]
        for code, px, vol, val, grp, mask_v, buy, sell in assets:
            rows.append(
                {
                    "trade_date": d,
                    "ts_code": code,
                    "open": px,
                    "high": px,
                    "low": px,
                    "close": px,
                    "volume": vol,
                    "val": val,
                    "grp": grp,
                    "in_u": mask_v,
                    "buy": buy,
                    "sell": sell,
                }
            )

    df = pl.DataFrame(rows)
    with _make_df_lab(df) as lab:
        lab.universe.from_field("u_active", "in_u")

        # crowd_contrast respects active universe (A5=9999 does NOT pollute grp 1!)
        cc = lab.factor.eval_raw("crowd_contrast(val, grp)", mask="u_active")["values"][-1]
        np.testing.assert_allclose(cc[:4], [-5.0, 5.0, -10.0, 10.0], atol=1e-12)
        assert math.isnan(cc[4])

        # volume_clock_vpin handles 1e9 spike in O(1) bounded time & passes tol=0.0 truncation!
        t0 = time.monotonic()
        vpin = lab.factor.eval_raw("volume_clock_vpin(close, volume, 10, 10, 5)")["values"][:, 0]
        assert time.monotonic() - t0 < 2.0
        assert math.isfinite(vpin[25]) and 0.0 <= vpin[25] <= 1.0
        assert math.isfinite(vpin[-1]) and 0.0 <= vpin[-1] <= 1.0

        audit = lab.audit_truncation(
            lambda sub: sub.factor.eval("volume_clock_vpin(close, volume, 10, 10, 5)"),
            trunc_dates=[dates[24], dates[26], dates[35]],
            tol=0.0,
        )
        assert audit.passed, audit.per_date
        assert audit.max_abs_diff == 0.0

        # ekop_pin_mle: informed > balanced, scale invariant, all-zero -> NaN
        pin = lab.factor.eval_raw("ekop_pin_mle(buy, sell, 20, 20, 60, 0)")["values"][-1]
        assert 0.2 < pin[0] < 0.6
        assert math.isclose(pin[0], pin[1], abs_tol=1e-4)
        assert 0.0 < pin[2] < 0.05
        assert math.isnan(pin[3])


# ---------------------------------------------------------------------------
# AF-074: postprocess_many, corr_matrix, callback audit_truncation
# ---------------------------------------------------------------------------


def test_af074_postprocess_many_corr_matrix_and_callback_audit():
    dates = _bday_strs(dt.date(2024, 1, 2), 25)
    codes = [f"S{i:02d}" for i in range(12)]
    rng = np.random.default_rng(74)
    rows = []
    for t, d in enumerate(dates):
        for j, c in enumerate(codes):
            px = 10.0 + 0.3 * j + 0.1 * t + float(rng.normal(0.0, 0.25))
            rows.append(
                {
                    "trade_date": d,
                    "ts_code": c,
                    "open": px,
                    "high": px * 1.02,
                    "low": px * 0.98,
                    "close": px,
                    "volume": 1000.0 + 50.0 * j + float(abs(rng.normal(0.0, 100.0))),
                    "circ_mv": 1e8 * (j + 1),
                    "in_u": 0.0 if j == 11 else 1.0,
                }
            )

    df = pl.DataFrame(rows)
    with _make_df_lab(df) as lab:
        lab.universe.from_field("u11", "in_u")
        lab.set_default_mask("u11")

        ev = lab.factor.eval_many(
            {
                "f1": "close",
                "f2": "close * 2.0 + 1.0",
                "f3": "neg(close)",
                "f4": "volume",
            }
        )
        # Auto-unwrap eval_many envelope in postprocess_many with rank_gauss
        pp_many = lab.factor.postprocess_many(
            ev,
            winsorize="mad",
            industry=None,
            size=None,
            standardize="rank_gauss",
        )
        assert set(pp_many.keys()) == {"f1", "f2", "f3", "f4"}
        for name, f_batch in pp_many.items():
            f_single = lab.factor.postprocess(
                ev["factors"][name],
                winsorize="mad",
                industry=None,
                size=None,
                standardize="rank_gauss",
            )
            np.testing.assert_allclose(f_batch.values, f_single.values, equal_nan=True, rtol=0, atol=0)

        # corr_matrix: Spearman & Pearson + mask + cutoff guard + exports
        cm_sp = lab.factor.corr_matrix(pp_many, method="spearman", min_obs=5, min_days=3)
        assert isinstance(cm_sp, al.FactorCorrMatrix)
        assert cm_sp.method == "spearman"
        assert cm_sp.names == list(pp_many.keys())
        idx = {name: i for i, name in enumerate(cm_sp.names)}
        # f1 & f2 are strictly positive monotone -> rho == +1.0; f1 & f3 -> -1.0
        assert math.isclose(cm_sp.values[idx["f1"], idx["f2"]], 1.0, abs_tol=1e-12)
        assert math.isclose(cm_sp.values[idx["f1"], idx["f3"]], -1.0, abs_tol=1e-12)
        assert math.isclose(cm_sp.max_abs_offdiag, 1.0, abs_tol=1e-12)
        assert cm_sp.valid_days.shape == (4, 4)

        cm_pe = lab.factor.corr_matrix(pp_many, method="pearson", min_obs=5, min_days=3)
        assert cm_pe.method == "pearson"
        assert math.isclose(cm_pe.values[idx["f1"], idx["f2"]], 1.0, abs_tol=1e-12)
        assert cm_pe.to_polars().shape == (4, 5)
        assert cm_pe.to_pandas().shape == (4, 4)
        assert set(cm_pe.to_dict().keys()) == {
            "names",
            "values",
            "valid_days",
            "method",
            "max_abs_offdiag",
        }

        # OOS cutoff guard on corr_matrix
        with pytest.raises((al.LookaheadError, ValueError)):
            lab.factor.corr_matrix(pp_many, cutoff="2099-01-01")

        # Callback-based audit_truncation: single Factor & Mapping[str, Factor]
        def causal_dict_builder(sub_lab: al.AlfarsLab) -> dict[str, al.Factor]:
            raw_map = sub_lab.factor.eval_many({"m1": "ts_mean(close, 3)", "m2": "ts_std(close, 3)"})
            return sub_lab.factor.postprocess_many(
                raw_map,
                winsorize="mad",
                industry=None,
                size=None,
                standardize="rank_gauss",
            )

        audit_ok = lab.audit_truncation(
            causal_dict_builder,
            trunc_dates=[dates[12], dates[18]],
            tol=0.0,
        )
        assert audit_ok.passed, audit_ok.per_date
        assert audit_ok.max_abs_diff == 0.0

        # Leaky callback (uses future full-sample mean across all available dates in sub_lab) MUST fail!
        def leaky_builder(sub_lab: al.AlfarsLab) -> al.Factor:
            f = sub_lab.factor.eval("close")
            arr = f.values.copy()
            # Leak future full-series column mean into every past date
            col_mean = np.nanmean(arr, axis=0, keepdims=True)
            return sub_lab.factor.from_matrix(
                f.date_strs, f.symbols, arr - col_mean, name="leaky", already_lagged=True
            )

        audit_bad = lab.audit_truncation(leaky_builder, trunc_dates=[dates[12]], tol=1e-12)
        assert not audit_bad.passed

        # trunc_date > lab.cutoff rejected with ValueError
        with pytest.raises(ValueError, match="exceeds lab.cutoff"):
            lab.audit_truncation(causal_dict_builder, trunc_dates=["2099-01-01"])


# ---------------------------------------------------------------------------
# AF-075: FundamentalAsofJoin + tol=0.0 truncation invariance
# ---------------------------------------------------------------------------


def test_af075_fundamental_asof_join_and_truncation():
    cal_dates = [
        "2023-04-28",
        "2023-08-30",
        "2023-10-30",
        "2024-04-29",
        "2024-04-30",
        "2024-05-06",
        "2024-08-30",
    ]
    cal_df = pl.DataFrame({"cal_date": [d.replace("-", "") for d in cal_dates], "is_open": [1] * len(cal_dates)})
    primary = pl.DataFrame(
        {
            "ts_code": ["000001.SZ"] * len(cal_dates),
            "trade_date": [d.replace("-", "") for d in cal_dates],
            "open": [10.0] * len(cal_dates),
            "high": [10.0] * len(cal_dates),
            "low": [10.0] * len(cal_dates),
            "close": [10.0] * len(cal_dates),
            "volume": [100.0] * len(cal_dates),
        }
    )
    # Quarterly filings with restatement on 2024-04-30 (f_ann_date=20240429, ann_date=20240430, update_flag="1")
    # and a non-trading Saturday announcement 2024-05-04 -> mapped to next_open 2024-05-06!
    filings = pl.DataFrame(
        {
            "ts_code": ["000001.SZ"] * 6,
            "end_date": ["20230331", "20230630", "20230930", "20231231", "20231231", "20240331"],
            "ann_date": ["20230428", "20230830", "20231030", "20240429", "20240430", "20240504"],
            "f_ann_date": ["20230428", "20230830", "20231030", "20240429", "20240429", "20240504"],
            "update_flag": ["0", "0", "0", "0", "1", "0"],
            "revenue": [100.0, 220.0, 360.0, 500.0, 520.0, 130.0],
            "total_assets": [1000.0, 1100.0, 1200.0, 1300.0, 1350.0, 1400.0],
        }
    )

    def make_spec(mode: str) -> al.DataSpec:
        fj = al.FundamentalAsofJoin(
            filings,
            dedup_mode=mode,
            ytd_flow_fields={"revenue": "rev"},
            stock_fields={"total_assets": "assets"},
            quarter_lags={"rev_q": [1, 4], "assets": [1]},
            expose_period_index="q_idx",
        )
        return al.DataSpec(primary=primary, calendar=cal_df, joins=[fj], allow_custom_fields=True)

    with al.AlfarsLab.from_data_spec(make_spec("first_filing"), cutoff="2024-08-30") as lab_ff:
        rev_q = lab_ff.factor.eval_raw("rev_q")["values"][:, 0]
        rev_ttm = lab_ff.factor.eval_raw("rev_ttm")["values"][:, 0]
        rev_q_lag4 = lab_ff.factor.eval_raw("rev_q_lag4q")["values"][:, 0]
        assets = lab_ff.factor.eval_raw("assets")["values"][:, 0]
        q_idx = lab_ff.factor.eval_raw("q_idx")["values"][:, 0]

        # 2023Q1=100, 2023Q2=220-100=120, 2023Q3=360-220=140, 2023Q4=500-360=140 (first_filing ignores restatement 520!)
        # 2024-05-06 (Monday after Sat 2024-05-04 ann): 2024Q1=130, TTM=120+140+140+130=530, lag4q=100!
        np.testing.assert_allclose(rev_q[:6], [100.0, 120.0, 140.0, 140.0, 140.0, 130.0], atol=1e-12)
        assert math.isclose(rev_ttm[3], 500.0, abs_tol=1e-12)
        assert math.isclose(rev_ttm[5], 530.0, abs_tol=1e-12)
        assert math.isclose(rev_q_lag4[5], 100.0, abs_tol=1e-12)
        assert math.isclose(assets[4], 1300.0, abs_tol=1e-12)  # first_filing keeps 1300 on 2024-04-30
        assert q_idx[5] == 2024 * 4 + 1

        audit = lab_ff.audit_truncation(
            lambda sub: {
                "rev_q": sub.factor.eval("rev_q"),
                "rev_ttm": sub.factor.eval("rev_ttm"),
                "rev_lag4": sub.factor.eval("rev_q_lag4q"),
            },
            trunc_dates=["2024-04-29", "2024-04-30", "2024-05-06"],
            tol=0.0,
        )
        assert audit.passed, audit.per_date
        assert audit.max_abs_diff == 0.0

    with al.AlfarsLab.from_data_spec(make_spec("latest_restatement"), cutoff="2024-08-30") as lab_lr:
        assets_lr = lab_lr.factor.eval_raw("assets")["values"][:, 0]
        # On 2024-04-29 restatement (ann_date=20240430) is NOT yet known -> 1300; on 2024-04-30 -> 1350!
        assert math.isclose(assets_lr[3], 1300.0, abs_tol=1e-12)
        assert math.isclose(assets_lr[4], 1350.0, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# AF-076: EventStateJoin, EventAggJoin extensions, Asof/DateAsof/IntervalJoin
# ---------------------------------------------------------------------------


def test_af076_event_state_event_agg_asof_and_interval_joins():
    dates = _bday_strs(dt.date(2024, 1, 8), 15)
    primary = pl.DataFrame(
        {
            "ts_code": ["A1"] * len(dates),
            "trade_date": [d.replace("-", "") for d in dates],
            "open": [10.0] * len(dates),
            "high": [10.0] * len(dates),
            "low": [10.0] * len(dates),
            "close": [10.0] * len(dates),
            "volume": [100.0] * len(dates),
        }
    )

    # 1. EventStateJoin: CB call state machine (warning=1, non_call=-1 with expiry, call=2)
    call_ev = pl.DataFrame(
        {
            "ts_code": ["A1", "A1", "A1"],
            "ann_date": [dates[1].replace("-", ""), dates[3].replace("-", ""), dates[10].replace("-", "")],
            "call_type": ["warning", "non_call", "call"],
            "non_call_end": [None, dates[7].replace("-", ""), None],
        }
    )
    es_call = al.EventStateJoin(
        call_ev,
        alias="cb_call_state",
        initial_state=0.0,
        expiry_date_col="non_call_end",
        transitions=[
            ("eq_str(call_type, 'warning')", 1.0, 1),
            ("eq_str(call_type, 'non_call')", -1.0, 2),
            ("eq_str(call_type, 'call')", 2.0, 3),
        ],
    )

    # 2. EventStateJoin subkey mode: active shareholder holdings sum
    hold_ev = pl.DataFrame(
        {
            "ts_code": ["A1", "A1", "A1"],
            "ann_date": [dates[1].replace("-", ""), dates[2].replace("-", ""), dates[6].replace("-", "")],
            "holder": ["H1", "H2", "H1"],
            "pct": [5.0, 3.0, 2.0],
        }
    )
    es_hold = al.EventStateJoin(
        hold_ev,
        alias="top_hold_pct",
        subkey="holder",
        subkey_value_col="pct",
        subkey_agg="sum",
    )

    # 3. EventAggJoin: dedup_by + revision_mean + dual-date target_date/target_window_days
    rc_ev = pl.DataFrame(
        {
            "ts_code": ["A1", "A1", "A1"],
            "ann_date": [dates[1].replace("-", ""), dates[4].replace("-", ""), dates[5].replace("-", "")],
            "broker": ["B1", "B1", "B2"],
            "eps": [1.0, 1.5, 2.0],
        }
    )
    ea_rev = al.EventAggJoin(
        rc_ev,
        window_days=30,
        dedup_by="broker",
        aggs={
            "eps_mean": "mean(eps)",
            "eps_rev_mean": "revision_mean(eps)",
            "eps_rev_med": "revision_median(eps)",
            "eps_rev_up": "revision_up_ratio(eps)",
        },
    )

    unlock_ev = pl.DataFrame(
        {
            "ts_code": ["A1"],
            "ann_date": [dates[1].replace("-", "")],
            "float_date": [dates[6].replace("-", "")],
            "shares": [50.0],
        }
    )
    ea_dual = al.EventAggJoin(
        unlock_ev,
        event_date="ann_date",
        target_date="float_date",
        target_window_days=(0, 5),
        aggs={"unlock_5d": "sum(shares)"},
    )

    # 4. AsofJoin with strict_after=True, date_offset_days=1, vintage_date
    asof_ev = pl.DataFrame(
        {
            "ts_code": ["A1", "A1"],
            "ann_date": [dates[2].replace("-", ""), dates[2].replace("-", "")],
            "vintage": [dates[2].replace("-", ""), dates[6].replace("-", "")],
            "score": [10.0, 25.0],
        }
    )
    aj = al.AsofJoin(
        asof_ev,
        event_date="ann_date",
        fields=["score"],
        strict_after=True,
        date_offset_days=1,
        vintage_date="vintage",
    )

    # 5. DateAsofJoin with strict_after & vintage_date
    macro_ev = pl.DataFrame(
        {
            "trade_date": [dates[1].replace("-", ""), dates[1].replace("-", "")],
            "rel_date": [dates[1].replace("-", ""), dates[5].replace("-", "")],
            "cpi": [2.1, 2.4],
        }
    )
    daj = al.DateAsofJoin(
        macro_ev,
        event_date="trade_date",
        fields=["cpi"],
        strict_after=True,
        vintage_date="rel_date",
    )

    # 6. IntervalJoin with causal ann_date gating
    iv_ev = pl.DataFrame(
        {
            "ts_code": ["A1"],
            "start_date": [dates[1].replace("-", "")],
            "end_date": [dates[9].replace("-", "")],
            "ann_date": [dates[4].replace("-", "")],
        }
    )
    ivj = al.IntervalJoin(iv_ev, alias="in_st", ann_date="ann_date")

    # Negative date_offset_days rejected at construction
    with pytest.raises(ValueError, match="date_offset_days"):
        al.AsofJoin(asof_ev, date_offset_days=-1)

    spec = al.DataSpec(
        primary=primary,
        joins=[es_call, es_hold, ea_rev, ea_dual, aj, daj, ivj],
        allow_custom_fields=True,
    )
    with al.AlfarsLab.from_data_spec(spec, cutoff=dates[-1]) as lab:
        def raw(expr: str) -> np.ndarray:
            return lab.factor.eval_raw(expr)["values"][:, 0]

        cb_st = raw("cb_call_state")
        assert cb_st[0] == 0.0 and cb_st[1] == 1.0 and cb_st[3] == -1.0
        # After non_call_end (dates[7]), state reverts to initial_state=0.0 until call at dates[10]
        assert cb_st[8] == 0.0 and cb_st[10] == 2.0

        hold = raw("top_hold_pct")
        assert hold[1] == 5.0 and hold[2] == 8.0 and hold[6] == 5.0  # H1 updated 5->2, plus H2=3

        assert math.isclose(raw("eps_mean")[5], (1.5 + 2.0) / 2.0, abs_tol=1e-12)
        assert math.isclose(raw("eps_rev_mean")[5], 0.5, abs_tol=1e-12)
        assert math.isclose(raw("eps_rev_med")[5], 0.5, abs_tol=1e-12)
        assert math.isclose(raw("eps_rev_up")[5], 1.0, abs_tol=1e-12)
        assert raw("unlock_5d")[5] == 50.0 and math.isnan(raw("unlock_5d")[12])

        # AsofJoin with strict_after=True & vintage_date:
        # eff_event_date = dates[2]+1d (dates[3]) -> visible strictly after dates[3] (i.e. dates[4])
        # revised vintage on dates[6] -> NOT leaked on dates[6] (still 10.0), visible strictly T+1 on dates[7] (25.0)!
        sc = raw("score")
        assert math.isnan(sc[2]) and math.isnan(sc[3]) and sc[4] == 10.0 and sc[6] == 10.0 and sc[7] == 25.0

        # DateAsofJoin with strict_after=True & vintage_date:
        # revised vintage on dates[5] -> NOT leaked on dates[5] (still 2.1), visible strictly T+1 on dates[6] (2.4)!
        cpi = raw("cpi")
        assert math.isnan(cpi[1]) and cpi[2] == 2.1 and cpi[5] == 2.1 and cpi[6] == 2.4

        # IntervalJoin with ann_date=dates[4]: NOT active before dates[4], active [dates[4]..dates[9]]
        in_st = raw("in_st")
        assert in_st[2] == 0.0 and in_st[4] == 1.0 and in_st[11] == 0.0

        audit = lab.audit_truncation(
            lambda sub: {
                "cb": sub.factor.eval("cb_call_state"),
                "hold": sub.factor.eval("top_hold_pct"),
                "eps": sub.factor.eval("eps_mean"),
                "score": sub.factor.eval("score"),
                "cpi": sub.factor.eval("cpi"),
                "st": sub.factor.eval("in_st"),
            },
            trunc_dates=[dates[5], dates[8]],
            tol=0.0,
        )
        assert audit.passed, audit.per_date
        assert audit.max_abs_diff == 0.0


# ---------------------------------------------------------------------------
# AF-077A: resample_calendar exact oracle & tol=0.0 truncation
# ---------------------------------------------------------------------------


def test_af077a_resample_calendar_oracle_and_truncation():
    jan_days = ["2024-01-29", "2024-01-30", "2024-01-31"]
    feb_days = ["2024-02-01", "2024-02-02", "2024-02-05"]
    dates = jan_days + feb_days
    closes = [10.1, 10.4, 10.7, 11.0, 11.2, 11.5]
    df = pl.DataFrame(
        {
            "trade_date": dates,
            "ts_code": ["A1"] * len(dates),
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": [100.0] * len(dates),
        }
    )
    with _make_df_lab(df) as lab:
        res = lab.factor.eval_raw('resample_calendar(close, "1M", "last")')["values"][:, 0]
        # Strict completed-period causal semantics: NaN in Jan, 10.7 (Jan month-end close) throughout Feb!
        assert np.all(np.isnan(res[:3]))
        np.testing.assert_allclose(res[3:], [10.7, 10.7, 10.7], atol=1e-12)

        audit = lab.audit_truncation(
            lambda sub: sub.factor.eval('resample_calendar(close, "1M", "last")'),
            trunc_dates=["2024-01-31", "2024-02-02"],
            tol=0.0,
        )
        assert audit.passed, audit.per_date
        assert audit.max_abs_diff == 0.0


# ---------------------------------------------------------------------------
# AF-079 & AF-080: DataEnv routes & from_config product="cb"/"index" & 1m/5m
# ---------------------------------------------------------------------------


def test_af079_af080_data_env_routes_and_from_config(tmp_path: Path):
    # 1. DataEnv multi-frequency route resolution (AF-080 verification oracle)
    src_1d = al.DataSource("ts_stock", "tushare", ["1d", "1m", "5m"], {"product": "stock"})
    env = al.DataEnv(
        "research",
        [src_1d],
        None,
        None,
        "ts_stock",
        "ts_stock",
        routes={"1d": "ts_stock", "1m": "ts_stock", "5m": "ts_stock"},
    )
    assert env.resolve("close", "1m") == "ts_stock"
    assert env.resolve("close", "5m") == "ts_stock"
    with pytest.raises(ValueError, match="unsupported frequency"):
        env.resolve("close", "15m")

    # 2. Synthetic mini Tushare lake + from_config with product="cb", product="index", and 1m/5m bars
    lake = tmp_path / "lake"
    hive = lake / "hive"
    (hive / "trade_cal").mkdir(parents=True)
    (hive / "cb_basic").mkdir(parents=True)
    (hive / "cb_daily" / "trade_date=20240401").mkdir(parents=True)
    (hive / "index_daily" / "trade_date=20240401").mkdir(parents=True)
    (lake / "_fetch_state.json").write_text(
        '{"tables":{"trade_cal":{"last_observed_at":"20240402T000000000000000Z"},'
        '"cb_daily":{"last_observed_at":"20240402T000000000000000Z"},'
        '"cb_basic":{"last_observed_at":"20240402T000000000000000Z"},'
        '"index_daily":{"last_observed_at":"20240402T000000000000000Z"}}}',
        encoding="utf-8",
    )
    pl.DataFrame({"cal_date": ["20240401"], "is_open": [1]}).write_parquet(
        hive / "trade_cal" / "trade_cal.parquet"
    )
    pl.DataFrame({"ts_code": ["110059.SH"], "issue_size": [20.0]}).write_parquet(
        hive / "cb_basic" / "cb_basic.parquet"
    )
    pl.DataFrame(
        {
            "ts_code": ["110059.SH"],
            "trade_date": ["20240401"],
            "open": [118.0],
            "high": [121.0],
            "low": [117.5],
            "close": [120.0],
            "pre_close": [118.5],
            "vol": [100.0],
            "amount": [1200.0],
        }
    ).write_parquet(hive / "cb_daily" / "trade_date=20240401" / "20240401.parquet")
    pl.DataFrame(
        {
            "ts_code": ["000300.SH"],
            "trade_date": ["20240401"],
            "open": [3500.0],
            "high": [3550.0],
            "low": [3490.0],
            "close": [3540.0],
            "pre_close": [3510.0],
            "vol": [1000.0],
            "amount": [500.0],
        }
    ).write_parquet(hive / "index_daily" / "trade_date=20240401" / "20240401.parquet")

    lake_str = lake.as_posix()
    for prod, sym, ac, ds in [
        ("cb", "110059.SH", "bond", "cb_1d"),
        ("index", "000300.SH", "macro", "idx_1d"),
    ]:
        cfg = tmp_path / f"{prod}.toml"
        cfg.write_text(
            f"""version = 1
[env]
scope = "research"
[instrument]
[[instrument.symbols]]
symbol = "{sym}"
asset_class = "{ac}"
[data]
[data.routes]
"1d" = "{ds}"
[[data.sources]]
name = "ts_{prod}"
kind = "tushare"
transport = "FileScan"
params = {{ root = "{lake_str}", product = "{prod}" }}
[data.sources.rename]
ts_code = "symbol"
trade_date = "trade_date"
open = "open"
high = "high"
low = "low"
close = "close"
pre_close = "prev_close"
vol = "volume"
amount = "amount"
[[data.datasets]]
name = "{ds}"
source = "ts_{prod}"
frequency = "1d"
""",
            encoding="utf-8",
        )
        with al.AlfarsLab.from_config(cfg) as lab:
            assert lab is not None

    bar_dir = tmp_path / "bars"
    bar_dir.mkdir()
    pl.DataFrame(
        {
            "symbol": ["000001.SZ"],
            "trade_date": [20240401],
            "bar_time": [93500],
            "open": [10.0],
            "high": [10.2],
            "low": [9.9],
            "close": [10.1],
            "volume": [10000.0],
            "amount": [101000.0],
            "vwap": [10.1],
        }
    ).write_parquet(bar_dir / "20240401.parquet")
    for freq in ("1m", "5m"):
        cfg = tmp_path / f"bars_{freq}.toml"
        cfg.write_text(
            f"""version = 1
[env]
scope = "research"
[instrument]
[[instrument.symbols]]
symbol = "000001.SZ"
asset_class = "equity"
[data]
[data.routes]
"{freq}" = "bars"
[[data.sources]]
name = "local_bar"
kind = "parquet"
transport = "FileScan"
params = {{ root = "{bar_dir.as_posix()}" }}
[data.sources.rename]
symbol = "symbol"
trade_date = "trade_date"
bar_time = "bar_time"
open = "open"
high = "high"
low = "low"
close = "close"
volume = "volume"
amount = "amount"
vwap = "vwap"
[[data.datasets]]
name = "bars"
source = "local_bar"
frequency = "{freq}"
""",
            encoding="utf-8",
        )
        with al.AlfarsLab.from_config(cfg) as lab:
            assert lab is not None


# ---------------------------------------------------------------------------
# AF-062: Cross-Session Asset-Scoped 3-Ledger Trial Governance
# ---------------------------------------------------------------------------


def test_af062_trial_ledger_governance_and_oos_isolation(tmp_path: Path):
    store = tmp_path / "ledger_store"

    # 1. Default mode="off" performs ZERO disk I/O
    with al.AlfarsLab.from_env() as lab_off:
        assert lab_off.trial_ledger_mode == "off"
        lab_off.configure_trial_ledger(al.TrialLedgerConfig(store, mode="off", asset_class="cn_cb"))
        assert lab_off.trial_ledger_mode == "off"
        inserted = lab_off.record_factor_trial(
            scope_window=("2021-01-01", "2023-12-31"),
            label_spec="fwd_5d",
            expr_hash="h0",
            factor_name="f0",
            mean_ic=0.05,
            hac_t=3.0,
            p_value=0.002,
        )
        assert not inserted
        assert not store.exists()
        assert lab_off.query_factor_ledger(scope_window=("2021-01-01", "2023-12-31"))["m_cum"] == 0

    # 2. Cross-session Factor ledger accumulation, idempotency, BH/BY adjustment, and OOS firewall
    cfg_rec = al.TrialLedgerConfig(
        store,
        mode="record",
        asset_class="cn_cb",
        is_val_max_date="2024-12-31",
    )
    with al.AlfarsLab.from_env() as s1:
        s1.configure_trial_ledger(cfg_rec)
        assert s1.trial_ledger_mode == "record"
        assert s1.record_factor_trial(
            scope_window=("2021-01-01", "2023-12-31"),
            label_spec="fwd_5d",
            expr_hash="ast_1",
            factor_name="mom",
            mean_ic=0.04,
            hac_t=2.8,
            p_value=0.005,
        )
        # Re-recording same key is idempotent (returns False, does not inflate m_cum)
        assert not s1.record_factor_trial(
            scope_window=("2021-01-01", "2023-12-31"),
            label_spec="fwd_5d",
            expr_hash="ast_1",
            factor_name="mom",
            mean_ic=0.04,
            hac_t=2.8,
            p_value=0.005,
        )
        # Writing beyond is_val_max_date fails closed with LookaheadError
        with pytest.raises(al.LookaheadError):
            s1.record_factor_trial(
                scope_window=("2024-01-01", "2025-06-30"),
                label_spec="fwd_5d",
                expr_hash="ast_leak",
                factor_name="leak",
                mean_ic=0.10,
                hac_t=5.0,
                p_value=1e-6,
            )

    # New session appends 2nd factor -> m_cum == 2 and bh_q/by_q adjust upward!
    with al.AlfarsLab.from_env() as s2:
        s2.configure_trial_ledger(cfg_rec)
        assert s2.record_factor_trial(
            scope_window=("2021-01-01", "2023-12-31"),
            label_spec="fwd_5d",
            expr_hash="ast_2",
            factor_name="rev",
            mean_ic=0.01,
            hac_t=0.7,
            p_value=0.40,
        )
        fq = s2.query_factor_ledger(scope_window=("2021-01-01", "2023-12-31"))
        assert fq["m_cum"] == 2
        by_name = {e["factor_name"]: e for e in fq["entries"]}
        assert math.isclose(by_name["mom"]["bh_q"], 0.01, abs_tol=1e-12)
        assert by_name["mom"]["by_q"] > by_name["mom"]["bh_q"]

    # 3. Strategy ledger: correlated vs orthogonal strategies -> n_eff & cumulative_dsr
    val_dates = _bday_strs(dt.date(2024, 1, 2), 60)
    rng = np.random.default_rng(62)
    r_base = rng.normal(0.001, 0.01, size=60)
    r_corr = r_base * 0.99 + rng.normal(0.0, 0.0005, size=60)
    r_orth = rng.normal(0.0008, 0.01, size=60)

    store_corr = tmp_path / "ledger_corr"
    store_orth = tmp_path / "ledger_orth"
    with al.AlfarsLab.from_env() as lc:
        lc.configure_trial_ledger(al.TrialLedgerConfig(store_corr, mode="record", asset_class="cb"))
        lc.record_strategy_trial(
            scope_window=(val_dates[0], val_dates[-1]),
            pipeline_fingerprint="p1",
            exec_fingerprint="e1",
            strategy_name="s1",
            sharpe_ann=1.8,
            daily_dates=val_dates,
            daily_returns=r_base.tolist(),
        )
        lc.record_strategy_trial(
            scope_window=(val_dates[0], val_dates[-1]),
            pipeline_fingerprint="p2",
            exec_fingerprint="e1",
            strategy_name="s2",
            sharpe_ann=1.2,
            daily_dates=val_dates,
            daily_returns=r_corr.tolist(),
        )
        q_corr = lc.query_strategy_ledger(scope_window=(val_dates[0], val_dates[-1]))

    with al.AlfarsLab.from_env() as lo:
        lo.configure_trial_ledger(al.TrialLedgerConfig(store_orth, mode="record", asset_class="cb"))
        lo.record_strategy_trial(
            scope_window=(val_dates[0], val_dates[-1]),
            pipeline_fingerprint="p1",
            exec_fingerprint="e1",
            strategy_name="s1",
            sharpe_ann=1.8,
            daily_dates=val_dates,
            daily_returns=r_base.tolist(),
        )
        lo.record_strategy_trial(
            scope_window=(val_dates[0], val_dates[-1]),
            pipeline_fingerprint="p3",
            exec_fingerprint="e1",
            strategy_name="s3",
            sharpe_ann=1.2,
            daily_dates=val_dates,
            daily_returns=r_orth.tolist(),
        )
        q_orth = lo.query_strategy_ledger(scope_window=(val_dates[0], val_dates[-1]))

    assert q_corr["k_trials"] == 2 and q_orth["k_trials"] == 2
    assert q_corr["n_eff"] < q_orth["n_eff"]
    assert q_corr["n_eff_corr"] < q_orth["n_eff_corr"]
    assert q_corr["sr_trials_std_ann"] > 0.0
    assert 0.0 <= q_orth["entries"][0]["cumulative_dsr"] <= 1.0

    # 4. Test unseal counter: append-only audit metadata ONLY & readonly enforcement
    with al.AlfarsLab.from_env() as lt:
        lt.configure_trial_ledger(cfg_rec)
        n1 = lt.record_test_unseal(
            scope_window=("2025-01-01", "2025-12-31"),
            strategy_fingerprint="strat_fp_1",
            pre_registered_gate_meta="val_dsr>=0.95",
        )
        assert n1 == 1
        tu = lt.query_test_unseals()
        assert tu["n_test_unseals"] == 1
        assert set(tu["entries"][0].keys()) == {
            "strategy_fingerprint",
            "eval_window",
            "pre_registered_gate_meta",
            "recorded_at",
        }

    with al.AlfarsLab.from_env() as lr:
        lr.configure_trial_ledger(al.TrialLedgerConfig(store, mode="readonly", asset_class="cn_cb"))
        assert lr.query_test_unseals()["n_test_unseals"] == 1
        with pytest.raises(RuntimeError, match="readonly"):
            lr.record_test_unseal(
                scope_window=("2025-01-01", "2025-12-31"),
                strategy_fingerprint="strat_fp_2",
            )


def test_production_safety_hardening_ffi_capsule_timestamp_and_strided_regressions():
    """Track A regression suite: LightGBM param injection, strided int64/int32 group_ids,
    overflowing .timestamp() floats, misaligned Arrow PyCapsules, and out-of-range Date32.
    """
    # 1. Strided & reversed int64/int32 group_ids in solve_kkt match contiguous copies
    alpha = np.array([0.8, 0.5, 0.2, -0.1, 0.4, 0.1], dtype=np.float64)
    h_prev = np.full(6, 1.0 / 6.0, dtype=np.float64)
    lb = np.zeros(6, dtype=np.float64)
    ub = np.full(6, 0.5, dtype=np.float64)

    g_i64_base = np.array([1, 2, 1, 2, 3, 3], dtype=np.int64)
    g_i64_rev = g_i64_base[::-1]
    assert not g_i64_rev.flags["C_CONTIGUOUS"]
    w_rev = al.solve_kkt(
        alpha,
        h_prev,
        lb,
        ub,
        group_ids=g_i64_rev,
        max_group_weight=0.5,
    )
    w_rev_contig = al.solve_kkt(
        alpha,
        h_prev,
        lb,
        ub,
        group_ids=np.ascontiguousarray(g_i64_rev),
        max_group_weight=0.5,
    )
    np.testing.assert_allclose(w_rev, w_rev_contig, rtol=1e-12, atol=1e-12)

    g_i64_strided = np.array([1, 99, 2, 99, 1, 99, 2, 99, 3, 99, 3, 99], dtype=np.int64)[::2]
    assert not g_i64_strided.flags["C_CONTIGUOUS"]
    w_stride = al.solve_kkt(
        alpha,
        h_prev,
        lb,
        ub,
        group_ids=g_i64_strided,
        max_group_weight=0.5,
    )
    w_stride_contig = al.solve_kkt(
        alpha,
        h_prev,
        lb,
        ub,
        group_ids=np.ascontiguousarray(g_i64_strided),
        max_group_weight=0.5,
    )
    np.testing.assert_allclose(w_stride, w_stride_contig, rtol=1e-12, atol=1e-12)

    g_i32_rev = g_i64_base.astype(np.int32)[::-1]
    assert not g_i32_rev.flags["C_CONTIGUOUS"]
    w_i32_rev = al.solve_kkt(
        alpha,
        h_prev,
        lb,
        ub,
        group_ids=g_i32_rev,
        max_group_weight=0.5,
    )
    np.testing.assert_allclose(w_i32_rev, w_rev_contig, rtol=1e-12, atol=1e-12)

    # 2. Overflowing / non-finite / negative .timestamp() float rejected with ValueError
    class _BadDateTime(dt.datetime):
        _fake_ts: float = 1e20

        def timestamp(self) -> float:
            return self._fake_ts

    with al.AlfarsLab.from_env() as env_lab:
        for bad_ts in (1e20, float("inf"), float("nan"), -1.0, (2**63) / 1e6):
            bad_dt = _BadDateTime(2024, 1, 2, tzinfo=dt.UTC)
            bad_dt._fake_ts = bad_ts
            with pytest.raises(ValueError, match="timestamp"):
                env_lab.set_cutoff(bad_dt)

    # 3. Malformed and misaligned Arrow PyCapsule rejected cleanly without crash
    pycapsule_new = ctypes.pythonapi.PyCapsule_New
    pycapsule_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    pycapsule_new.restype = ctypes.py_object

    class _MisalignedStream:
        def __arrow_c_stream__(self, requested_schema=None):
            return pycapsule_new(ctypes.c_void_p(1), b"arrow_array_stream", None)

    with pytest.raises(ValueError, match="misaligned"):
        al.AlfarsLab.from_dataframe(_MisalignedStream())

    class _WrongNameStream:
        def __arrow_c_stream__(self, requested_schema=None):
            return pycapsule_new(ctypes.c_void_p(16), b"wrong_capsule_name", None)

    with pytest.raises(RuntimeError, match="arrow_array_stream"):
        al.AlfarsLab.from_dataframe(_WrongNameStream())

    class _NotACapsuleStream:
        def __arrow_c_stream__(self, requested_schema=None):
            return "not-a-capsule"

    with pytest.raises(TypeError, match="PyCapsule"):
        al.AlfarsLab.from_dataframe(_NotACapsuleStream())

    # 4. LightGBM parameter injection and out-of-range Arrow Date32 rejected from Python
    dates = _bday_strs(dt.date(2024, 1, 2), 45)
    codes = [f"A{i}" for i in range(8)]
    rows = []
    for d_idx, d in enumerate(dates):
        for c_idx, c in enumerate(codes):
            px = 10.0 + 0.05 * d_idx + 0.2 * math.sin(d_idx * 0.3 + c_idx)
            rows.append(
                {
                    "trade_date": d,
                    "ts_code": c,
                    "open": px,
                    "high": px * 1.01,
                    "low": px * 0.99,
                    "close": px,
                    "vwap": px,
                    "volume": 1_000.0 + 10.0 * c_idx,
                }
            )
    df = pl.DataFrame(rows)
    with _make_df_lab(df) as lab:
        fac = lab.factor.eval("close / ts_delay(close, 1) - 1.0")
        for bad_params in (
            {"boosting_type": "gbdt objective=lambdarank"},
            {"objective": "regression\x00"},
            {"metric": "l2 objective=lambdarank"},
        ):
            with pytest.raises(ValueError):
                lab.strat.research_lgbm(
                    [fac],
                    fit_window=(dates[2], dates[25]),
                    inference_window=(dates[26], dates[-2]),
                    n_estimators=4,
                    lgbm_params=bad_params,
                )

        # Out-of-range Date32 exceeding chrono::NaiveDate bounds fails closed with ValueError
        bad_date_df = pl.DataFrame(
            {
                "trade_date": pl.Series([200_000_000], dtype=pl.Int32).cast(pl.Date),
                "ts_code": ["A0"],
                "val": [1.0],
            }
        )
        with pytest.raises(ValueError, match="Date32"):
            lab.factor.from_polars(
                bad_date_df,
                value_col="val",
                date_col="trade_date",
                code_col="ts_code",
            )
