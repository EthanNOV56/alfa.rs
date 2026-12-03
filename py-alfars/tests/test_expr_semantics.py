"""Regression & external-oracle parity suite for AF-004, AF-005, AF-006, and AF-007 (v0.5.2)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import polars as pl
import pytest

from alfars import AlfarsLab


def _align_cols(values: np.ndarray, actual_codes: list[str], target_codes: list[str]) -> np.ndarray:
    """Reorder columns of `values` from `actual_codes` order into `target_codes` order."""
    idx = [actual_codes.index(c) for c in target_codes]
    return values[:, idx]


def test_af004_log_exp_nan_literal_and_predicates():
    df = pl.DataFrame(
        {
            "ts_code": ["110001.SH"] * 4,
            "trade_date": ["20240102", "20240103", "20240104", "20240105"],
            "cb_close": [100.0, 102.0, float("nan"), 105.0],
            "cb_amount": [1e6, 0.0, 2e6, 3e6],
        }
    )
    with AlfarsLab.from_dataframe(df) as lab:
        lab.set_cutoff("2024-01-05")
        lab.set_data_range("2024-01-02", "2024-01-05")

        v_log = lab.factor.eval_raw("log(cb_amount)")["values"][:, 0]
        assert np.isfinite(v_log[0])
        assert np.isnan(v_log[1])
        assert np.isfinite(v_log[2]) and np.isfinite(v_log[3])
        assert not np.any(np.isinf(v_log))

        v_log10 = lab.factor.eval_raw("log10(cb_amount)")["values"][:, 0]
        assert np.isnan(v_log10[1]) and not np.any(np.isinf(v_log10))

        v_exp = lab.factor.eval_raw("exp(cb_close * 10)")["values"][:, 0]
        assert np.all(np.isnan(v_exp)) and not np.any(np.isinf(v_exp))

        v_nan = lab.factor.eval_raw("if(isnan(cb_close), nan, 1)")["values"][:, 0]
        assert v_nan[0] == 1.0 and v_nan[1] == 1.0 and np.isnan(v_nan[2]) and v_nan[3] == 1.0

        v_fin = lab.factor.eval_raw("if(isfinite(cb_close), if(gt(cb_close, 101), 1, 0), NaN)")[
            "values"
        ][:, 0]
        assert v_fin[0] == 0.0 and v_fin[1] == 1.0 and np.isnan(v_fin[2]) and v_fin[3] == 1.0


def test_af005_new_cb_operators_and_oracle_parity():
    rng = np.random.default_rng(123)
    T, N = 30, 8
    dates = [f"202401{d:02d}" for d in range(2, 2 + T)]
    # Use valid calendar dates via polars date_range
    dt_series = pl.date_range(pl.date(2024, 1, 2), pl.date(2024, 3, 1), eager=True)[:T]
    dates = dt_series.dt.strftime("%Y%m%d").to_list()
    end_iso = dt_series[-1].isoformat()
    codes = [f"1100{i:02d}.SH" for i in range(N)]

    cb_close = rng.uniform(90.0, 140.0, size=(T, N))
    cb_ret = rng.normal(0.0, 0.02, size=(T, N))
    stock_ret = 1.4 * cb_ret + rng.normal(0.0, 0.01, size=(T, N))
    conv_val = rng.uniform(70.0, 130.0, size=(T, N))
    conv_prem = 5.0 + 0.3 * conv_val - 0.001 * conv_val**2 + rng.normal(0.0, 1.0, size=(T, N))
    # Inject NaNs for missing-value & sparse-regression coverage
    cb_close[5, 0] = np.nan
    cb_close[6, 0] = np.nan
    cb_ret[3, 1] = np.nan
    stock_ret[4, 1] = np.nan
    conv_prem[0, 2] = np.nan

    df = pl.DataFrame(
        {
            "ts_code": np.repeat(codes, T),
            "trade_date": np.tile(dates, N),
            "cb_close": cb_close.T.ravel(),
            "cb_ret": cb_ret.T.ravel(),
            "stock_ret": stock_ret.T.ravel(),
            "conv_val": conv_val.T.ravel(),
            "conv_prem": conv_prem.T.ravel(),
        }
    )

    with AlfarsLab.from_dataframe(df) as lab:
        lab.set_cutoff(end_iso)
        lab.set_data_range("2024-01-02", end_iso)

        def eval_aligned(expr: str, **kwargs) -> np.ndarray:
            res = lab.factor.eval_raw(expr, **kwargs)
            return _align_cols(res["values"], res["codes"], codes)

        # 1. norm_cdf & norm_pdf vs SciPy (fallback to math.erf if scipy absent)
        r_cdf = eval_aligned("norm_cdf(cb_ret * 50)")
        r_pdf = eval_aligned("norm_pdf(cb_ret * 50)")
        x_scaled = cb_ret * 50.0
        try:
            from scipy.special import ndtr
            from scipy.stats import norm

            exp_cdf = ndtr(x_scaled)
            exp_pdf = norm.pdf(x_scaled)
        except ImportError:
            import math

            exp_cdf = np.vectorize(lambda z: np.nan if np.isnan(z) else 0.5 * math.erfc(-z / math.sqrt(2.0)))(
                x_scaled
            )
            exp_pdf = np.exp(-0.5 * x_scaled**2) / np.sqrt(2.0 * np.pi)
        np.testing.assert_allclose(r_cdf, exp_cdf, rtol=1e-13, atol=1e-14, equal_nan=True)
        np.testing.assert_allclose(r_pdf, exp_pdf, rtol=1e-13, atol=1e-14, equal_nan=True)

        # 2. ts_skew & ts_kurt vs Pandas rolling
        r_skew = eval_aligned("ts_skew(cb_ret, 10, 5)")
        r_kurt = eval_aligned("ts_kurt(cb_ret, 10, 6)")
        for c in range(N):
            s = pd.Series(cb_ret[:, c])
            np.testing.assert_allclose(
                r_skew[:, c],
                s.rolling(10, min_periods=5).skew().to_numpy(),
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )
            np.testing.assert_allclose(
                r_kurt[:, c],
                s.rolling(10, min_periods=6).kurt().to_numpy(),
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )

        # 3. ema vs Pandas ewm(span=5, adjust=False, min_periods=3, ignore_na=True)
        r_ema = eval_aligned("ema(cb_close, 5, 3)")
        for c in range(N):
            s = pd.Series(cb_close[:, c])
            ref = s.ewm(span=5, adjust=False, min_periods=3, ignore_na=True).mean().to_numpy()
            # Keep NaN on NaN input cells (matching sma semantics)
            ref = np.where(np.isfinite(cb_close[:, c]), ref, np.nan)
            np.testing.assert_allclose(r_ema[:, c], ref, rtol=1e-12, atol=1e-12, equal_nan=True)

        # 4. ffill unlimited and with limit=1
        r_ff = eval_aligned("ffill(cb_close)")
        r_ff1 = eval_aligned("ffill(cb_close, 1)")
        assert r_ff[5, 0] == cb_close[4, 0] and r_ff[6, 0] == cb_close[4, 0]
        assert r_ff1[5, 0] == cb_close[4, 0] and np.isnan(r_ff1[6, 0])

        # 5. ts_regbeta over joint-finite pairs with min_samples
        r_beta = eval_aligned("ts_regbeta(cb_ret, stock_ret, 10, 6)")
        for c in range(N):
            for t in range(T):
                lo = max(0, t - 9)
                xs = stock_ret[lo : t + 1, c]
                ys = cb_ret[lo : t + 1, c]
                ok = np.isfinite(xs) & np.isfinite(ys)
                if ok.sum() < 6:
                    assert np.isnan(r_beta[t, c])
                else:
                    dx = xs[ok] - xs[ok].mean()
                    dy = ys[ok] - ys[ok].mean()
                    expected = np.dot(dx, dy) / np.dot(dx, dx)
                    assert np.isclose(r_beta[t, c], expected, rtol=1e-12, atol=1e-12)

        # 6. cs_regresi with [...] list syntax, optional min_obs, and variadic form
        r_cs1 = eval_aligned("cs_regresi(conv_prem, [conv_val, power(conv_val, 2)])")
        r_cs2 = eval_aligned("cs_regresi(conv_prem, conv_val, power(conv_val, 2))")
        r_cs_min = eval_aligned("cs_regresi(conv_prem, [conv_val, power(conv_val, 2)], 8)")
        np.testing.assert_allclose(r_cs1, r_cs2, rtol=1e-13, atol=1e-13, equal_nan=True)
        # Row 0 has 1 NaN -> 7 valid < min_obs=8 -> all NaN
        assert np.all(np.isnan(r_cs_min[0]))
        assert np.all(np.isfinite(r_cs_min[1]))
        # Cross-check row 0 of r_cs1 against NumPy lstsq over joint-finite rows
        ok0 = np.isfinite(conv_prem[0])
        X0 = np.column_stack([np.ones(ok0.sum()), conv_val[0, ok0], conv_val[0, ok0] ** 2])
        beta0, *_ = np.linalg.lstsq(X0, conv_prem[0, ok0], rcond=None)
        resid0 = conv_prem[0, ok0] - X0 @ beta0
        np.testing.assert_allclose(r_cs1[0, ok0], resid0, rtol=1e-10, atol=1e-10)
        assert np.isnan(r_cs1[0, 2])

        # 7. Rolling min_samples on ts_mean / ts_std / ts_corr / ts_quantile / sma
        r_mean_mp = eval_aligned("ts_mean(cb_close, 5, 4)")
        assert np.all(np.isnan(r_mean_mp[:3]))
        assert np.all(np.isfinite(r_mean_mp[3]))
        # Column 0 has NaNs at rows 5 and 6 -> window [3..7] has 3 finite < 4 -> NaN at row 7
        assert np.isnan(r_mean_mp[7, 0])

        r_std_mp = eval_aligned("ts_std(cb_close, 5, 4)")
        assert np.all(np.isnan(r_std_mp[:3])) and np.all(np.isfinite(r_std_mp[3]))

        r_corr_mp = eval_aligned("ts_corr(cb_ret, stock_ret, 6, 5)")
        assert np.all(np.isnan(r_corr_mp[:4])) and np.isfinite(r_corr_mp[4, 0])

        r_q_mp = eval_aligned("ts_quantile(cb_close, 5, 0.5, 4)")
        assert np.all(np.isnan(r_q_mp[:3])) and np.all(np.isfinite(r_q_mp[3]))

        r_sma_mp = eval_aligned("sma(cb_close, 5, 2, 3)")
        assert np.all(np.isnan(r_sma_mp[:2])) and np.all(np.isfinite(r_sma_mp[2]))

        # 8. Custom procedural factor bridge (CB-103) strictly enforcing lag_sessions == 1
        custom_mat = rng.uniform(0.1, 0.6, size=(T, N))
        f_custom = lab.factor.from_matrix(dates, codes, custom_mat, name="cb_implied_vol")
        assert f_custom.lag_sessions == 1
        f_custom_vals = _align_cols(f_custom.values, f_custom.symbols, codes)
        assert np.all(np.isnan(f_custom_vals[0]))
        np.testing.assert_allclose(f_custom_vals[1:], custom_mat[:-1], equal_nan=True)

        # Already-lagged rejects finite row 0 (fail-closed anti-lookahead guard)
        with pytest.raises(ValueError, match="row 0"):
            lab.factor.from_matrix(dates, codes, custom_mat, already_lagged=True)

        # from_polars bridge + downstream postprocess
        iv_df = pl.DataFrame(
            {
                "trade_date": np.tile(dates, N),
                "ts_code": np.repeat(codes, T),
                "cb_iv": custom_mat.T.ravel(),
            }
        )
        f_pl = lab.factor.from_polars(iv_df, value_col="cb_iv")
        assert f_pl.lag_sessions == 1
        f_pl_vals = _align_cols(f_pl.values, f_pl.symbols, codes)
        np.testing.assert_allclose(f_pl_vals[1:], custom_mat[:-1], equal_nan=True)
        pf_custom = lab.factor.postprocess(
            f_pl, industry=None, size=None, standardize="rank_gauss"
        )
        assert pf_custom.values.shape == (T, N)


def test_af006_log_exp_speed_and_eval_many_raw_batching():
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
            "conv_val": rng.uniform(50.0, 150.0, size=T * N),
            "pure_bond_val": rng.uniform(80.0, 110.0, size=T * N),
            "rf": rng.uniform(0.015, 0.03, size=T * N),
        }
    )
    with AlfarsLab.from_dataframe(df) as lab:
        lab.set_cutoff(end_iso)
        lab.set_data_range("2023-01-01", end_iso)
        lab.factor.eval_raw("conv_val + pure_bond_val + rf")  # warm cache

        t0 = time.perf_counter()
        lab.factor.eval_raw("log(conv_val / pure_bond_val)")
        t_log = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        lab.factor.eval_raw("exp(-0.5 * rf)")
        t_exp = (time.perf_counter() - t0) * 1000.0

        assert t_log < 100.0, f"log still slow: {t_log:.1f}ms"
        assert t_exp < 100.0, f"exp still slow: {t_exp:.1f}ms"

        # Batch eval_many_raw shares one panel and matches eval_raw exactly
        exprs = {f"m_{w}": f"ts_mean(conv_val, {w})" for w in range(5, 15)}
        batch_raw = lab.factor.eval_many_raw(exprs)
        assert batch_raw["succeeded"] == 10 and batch_raw["failed"] == 0
        assert batch_raw["lag_sessions"] == 0
        ref5 = lab.factor.eval_raw("ts_mean(conv_val, 5)")["values"]
        np.testing.assert_allclose(batch_raw["values"]["m_5"], ref5, equal_nan=True)

        # eval_many uses 1 single batch for CB-sized panel
        batch_lag = lab.factor.eval_many(exprs)
        assert batch_lag["batches"] == 1 and batch_lag["succeeded"] == 10


def test_af007_dynamic_pit_mask_and_custom_postprocess_neutralization():
    rng = np.random.default_rng(7)
    T, N = 12, 10
    dt_series = pl.date_range(pl.date(2024, 1, 2), pl.date(2024, 2, 1), eager=True)[:T]
    dates = dt_series.dt.strftime("%Y%m%d").to_list()
    end_iso = dt_series[-1].isoformat()
    codes = [f"1100{i:02d}.SH" for i in range(N)]

    cb_close = rng.uniform(90.0, 130.0, size=(T, N))
    conv_val = rng.uniform(70.0, 140.0, size=(T, N))
    remain_size = rng.uniform(1e8, 2e9, size=(T, N))
    # Dynamic mask: assets 8,9 excluded always; asset 0 temporarily excluded on day 4
    u1_hard = np.ones((T, N), dtype=np.float64)
    u1_hard[:, 8:] = 0.0
    u1_hard[4, 0] = 0.0

    # Construct raw signal strongly correlated with log(conv_val) & log(remain_size)
    signal_raw = 2.5 * np.log(conv_val) - 0.8 * np.log(remain_size) + rng.normal(0.0, 0.5, size=(T, N))

    df = pl.DataFrame(
        {
            "ts_code": np.repeat(codes, T),
            "trade_date": np.tile(dates, N),
            "cb_close": cb_close.T.ravel(),
            "conv_val": conv_val.T.ravel(),
            "pit_remain_size": remain_size.T.ravel(),
            "u1_hard": u1_hard.T.ravel(),
            "sig": signal_raw.T.ravel(),
        }
    )

    with AlfarsLab.from_dataframe(df) as lab:
        lab.set_cutoff(end_iso)
        lab.set_data_range("2024-01-02", end_iso)

        # 1. Stage-2 non-row-dropping invariant:
        # On day 5, asset 0 returns to mask after dropping on day 4.
        # ts_mean(cb_close, 3) on day 5 MUST still include day 4's real cb_close!
        res_ts = lab.factor.eval_raw("ts_mean(cb_close, 3)", mask="u1_hard")
        r_ts = _align_cols(res_ts["values"], res_ts["codes"], codes)
        assert np.isnan(r_ts[4, 0])  # masked out on day 4
        assert np.all(np.isnan(r_ts[:, 8:]))  # excluded always
        expected_day5_asset0 = np.mean(cb_close[3:6, 0])
        assert np.isclose(r_ts[5, 0], expected_day5_asset0, rtol=1e-12)

        # 2. Cross-sectional ops scoped strictly to mask == True
        res_cs = lab.factor.eval_raw("cs_mean(cb_close)", mask="u1_hard")
        r_cs = _align_cols(res_cs["values"], res_cs["codes"], codes)
        expected_cs_day4 = np.mean(cb_close[4, 1:8])
        assert np.isclose(r_cs[4, 1], expected_cs_day4, rtol=1e-12)
        assert np.isnan(r_cs[4, 0]) and np.all(np.isnan(r_cs[4, 8:]))

        # 3. lab.universe.from_field registration & members() query
        uname = lab.universe.from_field("cb_u1", "u1_hard")
        assert uname == "cb_u1"
        mem_day4 = lab.universe.members("cb_u1", dates[4])
        assert codes[0] not in mem_day4 and codes[1] in mem_day4 and codes[8] not in mem_day4
        f_u = lab.factor.eval("cs_rank(cb_close)", universe="cb_u1")
        assert f_u.lag_sessions == 1
        f_u_vals = _align_cols(f_u.values, f_u.symbols, codes)
        # Row 5 (lagged from day 4) has asset 0 masked out (NaN)
        assert np.isnan(f_u_vals[5, 0]) and np.isfinite(f_u_vals[5, 1])

        # 4. Improved error message when leaving default A-share industry/size on Parquet/DataFrame lab
        f_sig = lab.factor.eval("sig")
        with pytest.raises(RuntimeError, match="industry=None, size=None"):
            lab.factor.postprocess(f_sig)

        # 5. Asset-agnostic postprocess with custom covariates & dynamic PIT mask (strictly t-1 lagged)
        pf = lab.factor.postprocess(
            f_sig,
            winsorize=None,
            industry=None,
            size=None,
            neutralize=["log(conv_val)", "log(pit_remain_size)"],
            mask="u1_hard",
            standardize=None,
        )
        pf_vals = _align_cols(pf.values, pf.symbols, codes)
        assert np.all(np.isnan(pf_vals[0]))
        # Row 5 uses t-1 = day 4 mask -> asset 0 and assets 8..9 are NaN
        assert np.isnan(pf_vals[5, 0]) and np.all(np.isnan(pf_vals[5, 8:]))
        active = np.isfinite(pf_vals[5])
        assert active.sum() == 7
        # Orthogonality against t-1 covariates (row 4) on active cells!
        y_res = pf_vals[5, active]
        c1 = np.log(conv_val[4, active])
        c2 = np.log(remain_size[4, active])
        assert abs(np.mean(y_res)) < 1e-11
        assert abs(np.dot(y_res, c1 - c1.mean())) < 1e-10
        assert abs(np.dot(y_res, c2 - c2.mean())) < 1e-10

        # 6. Passing Factor objects in neutralize= and mask=
        f_cov1 = lab.factor.eval("log(conv_val)")
        f_mask = lab.factor.eval("u1_hard")
        pf_fac = lab.factor.postprocess(
            f_sig,
            winsorize="mad",
            industry=None,
            size=None,
            neutralize=[f_cov1],
            mask=f_mask,
            standardize="rank_gauss",
        )
        pf_fac_vals = _align_cols(pf_fac.values, pf_fac.symbols, codes)
        assert np.isnan(pf_fac_vals[5, 0]) and np.all(np.isnan(pf_fac_vals[5, 8:]))
        assert np.all(np.isfinite(pf_fac_vals[5, 1:8]))
