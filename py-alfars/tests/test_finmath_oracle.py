"""Independent SciPy oracle verification for `alfars-finmath` across Stage-1 and Stage-2 DSL.

All test inputs are explicitly synthetic mathematical verification fixtures.
Oracle tolerances match `docs/developer/reference/finmath-models.md`.
"""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest

pytest.importorskip("scipy")

import alfars as al
from tests.oracles import finmath_oracle as oracle


def _synthetic_dates(n: int = 3) -> list[str]:
    base = dt.date(2024, 1, 2)
    return [(base + dt.timedelta(days=i)).isoformat() for i in range(n)]


def test_finmath_oracle_module_has_zero_alfars_imports() -> None:
    src = (Path(__file__).parent / "oracles" / "finmath_oracle.py").read_text(encoding="utf-8")
    assert "import alfars" not in src
    assert "from alfars" not in src


def test_finmath_distributions_match_scipy_oracle() -> None:
    dates = _synthetic_dates(3)
    xs = [-3.0, -1.25, 0.0, 1.25, 3.0]
    ps = [1e-6, 0.05, 0.5, 0.95, 1.0 - 1e-6]
    dfs = [1.0, 2.0, 5.0, 30.0, 1e11]
    syms = [f"S{i}" for i in range(len(xs))]

    primary = pl.DataFrame(
        {
            "ts_code": syms * len(dates),
            "trade_date": [d for d in dates for _ in syms],
            "open": [10.0] * (len(syms) * len(dates)),
            "high": [10.0] * (len(syms) * len(dates)),
            "low": [10.0] * (len(syms) * len(dates)),
            "close": [10.0] * (len(syms) * len(dates)),
            "volume": [100.0] * (len(syms) * len(dates)),
            "x": xs * len(dates),
            "p": ps * len(dates),
            "df": dfs * len(dates),
        }
    )
    spec = al.DataSpec(
        primary=primary,
        derived={
            "d_norm_inv": "norm_inv(p)",
            "d_t_cdf": "t_cdf(x, df)",
        },
        allow_custom_fields=True,
    )

    with al.AlfarsLab.from_data_spec(spec, cutoff=dates[-1]) as lab:
        cdf_e = lab.factor.eval_raw("norm_cdf(x)")["values"][0]
        pdf_e = lab.factor.eval_raw("norm_pdf(x)")["values"][0]
        inv_d = lab.factor.eval_raw("d_norm_inv")["values"][0]
        inv_e = lab.factor.eval_raw("norm_inv(p)")["values"][0]
        tcdf_d = lab.factor.eval_raw("d_t_cdf")["values"][0]
        tcdf_e = lab.factor.eval_raw("t_cdf(x, df)")["values"][0]

    for i, (x, p, df) in enumerate(zip(xs, ps, dfs, strict=True)):
        assert abs(cdf_e[i] - oracle.norm_cdf(x)) <= oracle.TOL_NORM_CDF
        assert abs(pdf_e[i] - oracle.norm_pdf(x)) <= oracle.TOL_NORM_PDF
        assert abs(inv_d[i] - oracle.norm_inv(p)) <= oracle.TOL_NORM_INV
        assert inv_d[i] == inv_e[i]
        assert abs(tcdf_d[i] - oracle.student_t_cdf(x, df)) <= oracle.TOL_STUDENT_T_CDF
        assert tcdf_d[i] == tcdf_e[i]


def test_finmath_options_fixed_income_cb_and_merton_match_scipy_oracle() -> None:
    dates = _synthetic_dates(3)
    # 2 synthetic instruments exercising normal, negative-forward Bachelier, stepped CB IRR, TF CB, Merton DD
    primary = pl.DataFrame(
        {
            "ts_code": ["SYN1", "SYN2"] * len(dates),
            "trade_date": [d for d in dates for _ in range(2)],
            "open": [96.0, 98.0] * len(dates),
            "high": [96.0, 98.0] * len(dates),
            "low": [96.0, 98.0] * len(dates),
            "close": [96.0, 98.0] * len(dates),
            "volume": [1000.0, 1000.0] * len(dates),
            "rem_y": [2.0, 6.0] * len(dates),
            "redemp": [103.0, 110.0] * len(dates),
            "avg_cpn": [1.35, 1.0] * len(dates),
            "spot": [12.0, 100.0] * len(dates),
            "strike": [10.0, 105.0] * len(dates),
            "tau": [3.0, 0.75] * len(dates),
            "vol": [0.35, 0.24] * len(dates),
            "rf": [0.025, 0.03] * len(dates),
            "cs": [0.02, 0.015] * len(dates),
            "opt_px": [2.5, 1.5] * len(dates),
            "fwd": [12.0, -2.0] * len(dates),
            "k_fwd": [10.0, -3.0] * len(dates),
            "eq": [100.0, 180.0] * len(dates),
            "debt": [60.0, 90.0] * len(dates),
        }
    )

    bs_c_px_0 = oracle.bs_call(12.0, 10.0, 3.0, 0.35, 0.025, 0.0)
    bs_c_px_1 = oracle.bs_call(100.0, 105.0, 0.75, 0.24, 0.03, 0.0)
    primary = primary.with_columns(pl.Series("bs_call_px", [bs_c_px_0, bs_c_px_1] * len(dates)))

    spec = al.DataSpec(
        primary=primary,
        derived={
            "d_bs_call": "bs_call(spot, strike, tau, vol, rf)",
            "d_bs_put": "bs_put(spot, strike, tau, vol, rf)",
            "d_bs_delta": "bs_delta(spot, strike, tau, vol, rf)",
            "d_bs_gamma": "bs_gamma(spot, strike, tau, vol, rf)",
            "d_bs_vega": "bs_vega(spot, strike, tau, vol, rf)",
            "d_bs_theta": "bs_theta(spot, strike, tau, vol, rf)",
            "d_bs_iv": "bs_implied_vol(bs_call_px, spot, strike, rf, tau)",
            "d_b76_iv": "black76_iv(opt_px, fwd, k_fwd, 1.0, rf, 1)",
            "d_bach_iv": "bachelier_iv(opt_px, fwd, k_fwd, 1.0, rf, 1)",
            "d_ytm_incl": "bond_ytm(close, rem_y, redemp, avg_cpn, 0, 1)",
            "d_irr_cb6": "cashflow_irr(close, 0.3, 1.0, 0.5, 2.0, 1.0, 3.0, 1.5, 4.0, 2.0, 5.0, 110.0, 6.0)",
            "d_tf_cb": "tf_binomial_cb(spot, strike, 100.0, 110.0, 3.0, rf, vol, cs, 50, 130.0, 0.0, 103.0, 1.0, 103.0, 0.015, 1.0)",
            "d_merton": "merton_dd(eq, debt, vol, rf)",
        },
        allow_custom_fields=True,
    )

    with al.AlfarsLab.from_data_spec(spec, cutoff=dates[-1]) as lab:
        def raw(expr: str) -> np.ndarray:
            return np.asarray(lab.factor.eval_raw(expr)["values"][0], dtype=np.float64)

        # Black-Scholes pricing, Greeks & IV
        for idx, (s, k, t, v, r) in enumerate(
            [(12.0, 10.0, 3.0, 0.35, 0.025), (100.0, 105.0, 0.75, 0.24, 0.03)]
        ):
            greeks_ref = oracle.bs_greeks(s, k, t, v, r, 0.0, is_call=True)
            c_d, c_e = raw("d_bs_call")[idx], raw("bs_call(spot, strike, tau, vol, rf)")[idx]
            p_d, p_e = raw("d_bs_put")[idx], raw("bs_put(spot, strike, tau, vol, rf)")[idx]
            assert c_d == c_e and abs(c_e - oracle.bs_call(s, k, t, v, r)) <= oracle.TOL_BS_PRICE_GREEKS
            assert p_d == p_e and abs(p_e - oracle.bs_put(s, k, t, v, r)) <= oracle.TOL_BS_PRICE_GREEKS

            for metric in ("delta", "gamma", "vega", "theta"):
                m_d = raw(f"d_bs_{metric}")[idx]
                m_e = raw(f"bs_{metric}(spot, strike, tau, vol, rf)")[idx]
                assert m_d == m_e
                assert abs(m_e - greeks_ref[metric]) <= oracle.TOL_BS_PRICE_GREEKS

            iv_d = raw("d_bs_iv")[idx]
            iv_e = raw("bs_implied_vol(bs_call_px, spot, strike, rf, tau)")[idx]
            iv_ref = oracle.bs_iv(oracle.bs_call(s, k, t, v, r), s, k, r, t)
            assert iv_d == iv_e
            assert abs(iv_e - iv_ref) <= oracle.TOL_IV
            assert abs(iv_e - v) <= oracle.TOL_IV

        # Black-76 IV (valid on SYN1, negative forward -> NaN on SYN2)
        b76_d, b76_e = raw("d_b76_iv"), raw("black76_iv(opt_px, fwd, k_fwd, 1.0, rf, 1)")
        b76_ref = oracle.black76_iv(2.5, 12.0, 10.0, 1.0, 0.025, is_call=True)
        assert b76_d[0] == b76_e[0] and abs(b76_e[0] - b76_ref) <= oracle.TOL_IV
        assert math.isnan(b76_d[1]) and math.isnan(b76_e[1])

        # Bachelier normal IV (including negative forward/strike on SYN2)
        bach_d, bach_e = raw("d_bach_iv"), raw("bachelier_iv(opt_px, fwd, k_fwd, 1.0, rf, 1)")
        bach_ref_0 = oracle.bachelier_iv(2.5, 12.0, 10.0, 1.0, 0.025, is_call=True)
        bach_ref_1 = oracle.bachelier_iv(1.5, -2.0, -3.0, 1.0, 0.03, is_call=True)
        assert bach_d[0] == bach_e[0] and abs(bach_e[0] - bach_ref_0) <= oracle.TOL_IV
        assert bach_d[1] == bach_e[1] and abs(bach_e[1] - bach_ref_1) <= oracle.TOL_IV

        # Bond YTM (coupon-inclusive) & Cashflow IRR
        ytm_d = raw("d_ytm_incl")[0]
        ytm_e = raw("bond_ytm(close, rem_y, redemp, avg_cpn, 0, 1)")[0]
        ytm_ref = oracle.bond_ytm(96.0, 2.0, 103.0, 1.35, continuous=False, redemption_inclusive=True)
        assert ytm_d == ytm_e and abs(ytm_e - ytm_ref) <= oracle.TOL_YIELD_IRR

        irr_d = raw("d_irr_cb6")[1]
        irr_e = raw(
            "cashflow_irr(close, 0.3, 1.0, 0.5, 2.0, 1.0, 3.0, 1.5, 4.0, 2.0, 5.0, 110.0, 6.0)"
        )[1]
        irr_ref = oracle.cashflow_irr(
            98.0, [0.3, 0.5, 1.0, 1.5, 2.0, 110.0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        )
        assert irr_d == irr_e and abs(irr_e - irr_ref) <= oracle.TOL_YIELD_IRR

        # Tsiveriotis-Fernandes CB binomial tree
        tf_d = raw("d_tf_cb")[0]
        tf_e = raw(
            "tf_binomial_cb(spot, strike, 100.0, 110.0, 3.0, rf, vol, cs, 50, 130.0, 0.0, 103.0, 1.0, 103.0, 0.015, 1.0)"
        )[0]
        tf_ref = oracle.tf_binomial_cb(
            spot=12.0,
            conv_price=10.0,
            face=100.0,
            redemp=110.0,
            tau=3.0,
            rf=0.025,
            vol=0.35,
            credit_spread=0.02,
            n_steps=50,
            call_trigger_cv=130.0,
            call_start_time=0.0,
            call_price=103.0,
            put_start_time=1.0,
            put_price=103.0,
            coupon=0.015,
            final_coupon_included=True,
        )
        assert tf_d == tf_e and abs(tf_e - tf_ref) <= oracle.TOL_TF_BINOMIAL_CB

        # Merton Distance-to-Default
        for idx, (eq, debt, vol, rf) in enumerate(
            [(100.0, 60.0, 0.35, 0.025), (180.0, 90.0, 0.24, 0.03)]
        ):
            dd_d = raw("d_merton")[idx]
            dd_e = raw("merton_dd(eq, debt, vol, rf)")[idx]
            dd_ref = oracle.merton_dd(eq, debt, vol, rf, horizon=1.0)
            assert dd_d == dd_e and abs(dd_e - dd_ref) <= oracle.TOL_MERTON_DD
