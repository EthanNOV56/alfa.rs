"""End-to-end Python contract, external oracle, and PIT truncation certification tests
for alfa.rs v0.10.0 (AF-082..AF-090).

Synthetic-data discipline: all market panels, intraday bars, futures contracts,
option chains, and corporate/NAV event fixtures in this module are explicitly
constructed mathematical and regression fixtures (never presented as real market
evidence), verified against analytical oracles and physical future truncation
(`lab.audit_truncation(..., tol=0.0)`).
"""

from __future__ import annotations

import ast
import datetime as dt
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import alfars as al

REPO_ROOT = Path(__file__).resolve().parents[1]


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bs_price(
    spot: float,
    strike: float,
    tau: float,
    vol: float,
    rf: float,
    q: float,
    *,
    is_call: bool,
) -> float:
    sqrt_t = math.sqrt(tau)
    d1 = (math.log(spot / strike) + (rf - q + 0.5 * vol * vol) * tau) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    df_r = math.exp(-rf * tau)
    df_q = math.exp(-q * tau)
    if is_call:
        return spot * df_q * _norm_cdf(d1) - strike * df_r * _norm_cdf(d2)
    return strike * df_r * _norm_cdf(-d2) - spot * df_q * _norm_cdf(-d1)


def _ymd_int(d: dt.date) -> int:
    return d.year * 10_000 + d.month * 100 + d.day


def _epoch_days(d: dt.date) -> int:
    return (d - dt.date(1970, 1, 1)).days


# ---------------------------------------------------------------------------
# AF-082: cal_trading_days_between (untruncated calendar + YYYYMMDD decoding)
# ---------------------------------------------------------------------------


def test_af082_derived_and_expr_cal_trading_days_between(tmp_path: Path):
    """Exact AF-082 repro: post-cutoff maturity returns [7,6,5,4,3,2] in BOTH
    DataSpec.derived and Expr DSL on epoch & YYYYMMDD columns, invalid numeric
    dates emit NaN, and audit_truncation(..., tol=0.0) passes with 0.0 diff."""
    cal_dates = [
        dt.date(2022, 1, 4),
        dt.date(2022, 1, 5),
        dt.date(2022, 1, 6),
        dt.date(2022, 1, 7),
        dt.date(2022, 1, 10),
        dt.date(2022, 1, 11),
        dt.date(2022, 1, 12),
        dt.date(2022, 1, 13),  # idx 7 -> maturity_date (strictly past cutoff 2022-01-11!)
        dt.date(2022, 1, 14),
        dt.date(2022, 1, 17),
        dt.date(2022, 1, 18),
    ]
    cal_path = tmp_path / "trade_cal.parquet"
    pl.DataFrame(
        {
            "cal_date": [d.strftime("%Y%m%d") for d in cal_dates],
            "is_open": [1] * len(cal_dates),
        }
    ).write_parquet(cal_path)

    panel_dates = cal_dates[:6]  # 2022-01-04..2022-01-11 (indices 0..5)
    maturity = cal_dates[7]  # 2022-01-13
    rows: list[dict[str, object]] = []
    for d in panel_dates:
        rows.append(
            {
                "ts_code": "110043.SH",
                "trade_date": d,
                "close": 110.0,
                "volume": 1000.0,
                "maturity_date": maturity,
                "cur_ymd": float(_ymd_int(d)),
                "maturity_ymd": float(_ymd_int(maturity)),
                "cur_epoch": float(_epoch_days(d)),
                "mat_epoch": float(_epoch_days(maturity)),
                "bad_ymd": 20221399.0,  # invalid month 13 / day 99
                "oob_num": 99999999.0,  # out-of-range numeric date
            }
        )
    panel_path = tmp_path / "cb_panel.parquet"
    pl.DataFrame(rows).write_parquet(panel_path)

    spec = al.DataSpec(
        primary=al.TableSource(panel_path),
        calendar=al.TableSource(cal_path, date_col="cal_date"),
        derived={
            "td_rem_date": "cal_trading_days_between(trade_date, maturity_date)",
            "td_rem_ymd": "cal_trading_days_between(cur_ymd, maturity_ymd)",
            "td_rem_epoch": "cal_trading_days_between(cur_epoch, mat_epoch)",
            "td_bad_ymd": "cal_trading_days_between(cur_ymd, bad_ymd)",
            "td_oob_num": "cal_trading_days_between(cur_ymd, oob_num)",
        },
    )

    expected = [7.0, 6.0, 5.0, 4.0, 3.0, 2.0]
    with al.AlfarsLab.from_data_spec(
        spec,
        cutoff="2022-01-11",
        data_range=("2022-01-04", "2022-01-11"),
    ) as lab:
        # 1. Stage-1 DataSpec.derived on Date, YYYYMMDD, and epoch columns
        for col in ("td_rem_date", "td_rem_ymd", "td_rem_epoch"):
            vals = lab.factor.eval_raw(col)["values"][:, 0]
            np.testing.assert_allclose(vals, expected, rtol=0.0, atol=0.0)

        # 2. Stage-2 Expr DSL on BOTH epoch and YYYYMMDD numeric columns
        expr_epoch = lab.factor.eval_raw("cal_trading_days_between(cur_epoch, mat_epoch)")[
            "values"
        ][:, 0]
        expr_ymd = lab.factor.eval_raw("cal_trading_days_between(cur_ymd, maturity_ymd)")[
            "values"
        ][:, 0]
        np.testing.assert_allclose(expr_epoch, expected, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(expr_ymd, expected, rtol=0.0, atol=0.0)

        # 3. Invalid / out-of-range numeric dates emit NaN (never silently clamp)
        for bad_col in ("td_bad_ymd", "td_oob_num"):
            bad_vals = lab.factor.eval_raw(bad_col)["values"][:, 0]
            assert np.all(np.isnan(bad_vals)), f"{bad_col} should be all NaN, got {bad_vals}"
        expr_bad_ymd = lab.factor.eval_raw("cal_trading_days_between(cur_ymd, bad_ymd)")["values"][
            :, 0
        ]
        expr_oob = lab.factor.eval_raw("cal_trading_days_between(cur_ymd, oob_num)")["values"][:, 0]
        assert np.all(np.isnan(expr_bad_ymd))
        assert np.all(np.isnan(expr_oob))

        # 4. Exact truncation invariance at 2022-01-07 (tol=0.0) for both derived and Expr DSL
        audit_derived = lab.audit_truncation(
            lambda sub: sub.factor.eval("td_rem_date"),
            trunc_dates=["2022-01-07"],
            tol=0.0,
        )
        assert audit_derived.passed, audit_derived.per_date
        assert audit_derived.max_abs_diff == 0.0

        audit_expr = lab.audit_truncation(
            lambda sub: sub.factor.eval("cal_trading_days_between(cur_ymd, maturity_ymd)"),
            trunc_dates=["2022-01-07"],
            tol=0.0,
        )
        assert audit_expr.passed, audit_expr.per_date
        assert audit_expr.max_abs_diff == 0.0


# ---------------------------------------------------------------------------
# AF-083: Stub __all__ sync + AlfarsLab.from_config.__doc__ accuracy
# ---------------------------------------------------------------------------


def test_af083_stub_all_and_from_config_doc_sync():
    """Verify runtime alfars.__all__ == __init__.pyi __all__ and that
    AlfarsLab.from_config.__doc__ documents all cross-asset products & frequencies."""
    stub_tree = ast.parse((REPO_ROOT / "alfars" / "__init__.pyi").read_text(encoding="utf-8"))
    pyi_all: list[str] | None = None
    for node in stub_tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "__all__"
        ):
            pyi_all = ast.literal_eval(node.value)
            break

    assert pyi_all is not None, "alfars/__init__.pyi must define __all__"
    assert len(pyi_all) == len(set(pyi_all)), "duplicate entries in __init__.pyi __all__"
    assert set(al.__all__) == set(pyi_all), (
        f"missing in pyi={sorted(set(al.__all__) - set(pyi_all))}, "
        f"extra in pyi={sorted(set(pyi_all) - set(al.__all__))}"
    )

    doc = al.AlfarsLab.from_config.__doc__
    assert doc is not None and doc.strip()
    for token in ("cb", "index", "futures", "option", "macro", "1m", "5m", "1h", "8h"):
        assert token in doc, f"token {token!r} missing from AlfarsLab.from_config.__doc__"


# ---------------------------------------------------------------------------
# AF-084 & AF-085: IntradayRollupJoin & completed-session microstructure ops
# ---------------------------------------------------------------------------


def test_af084_af085_intraday_rollup_and_microstructure_ops(tmp_path: Path):
    """Verify IntradayRollupJoin morning rollup [40.0, 30.0], bar_cutoff_time
    midday lookahead guard, AF-085 microstructure ops (lag_g, group_cumsum,
    group_cummax, vol_topq_mask, intraday_same_slot_agg, lob_ofi [0.0, 55.0] +
    lunch-gap reset), and tol=0.0 truncation audit."""
    cal_path = tmp_path / "cal.parquet"
    pl.DataFrame({"cal_date": ["20240102", "20240103"], "is_open": [1, 1]}).write_parquet(cal_path)

    daily_path = tmp_path / "daily.parquet"
    pl.DataFrame(
        {
            "ts_code": ["000001.SZ", "000001.SZ"],
            "trade_date": [dt.date(2024, 1, 2), dt.date(2024, 1, 3)],
            "close": [10.4, 10.9],
            "volume": [110.0, 95.0],
            "daily_only_col": [100.0, 200.0],
        }
    ).write_parquet(daily_path)

    bars_path = tmp_path / "bars_5m.parquet"
    pl.DataFrame(
        {
            "ts_code": ["000001.SZ"] * 8,
            "trade_date": [dt.date(2024, 1, 2)] * 4 + [dt.date(2024, 1, 3)] * 4,
            "bar_time": [
                "09:35:00",
                "10:00:00",
                "13:05:00",
                "14:00:00",
                "09:35:00",
                "10:00:00",
                "13:05:00",
                "14:00:00",
            ],
            "close": [10.0, 10.2, 10.5, 10.4, 10.6, 10.8, 10.7, 10.9],
            "volume": [10.0, 30.0, 50.0, 20.0, 12.0, 18.0, 40.0, 25.0],
            "bp": [10.0, 10.0, 10.4, 10.4, 10.5, 10.5, 10.6, 10.6],
            "bv": [100.0, 140.0, 200.0, 210.0, 100.0, 130.0, 150.0, 160.0],
            "ap": [10.1, 10.1, 10.5, 10.5, 10.6, 10.6, 10.7, 10.7],
            "av": [80.0, 65.0, 100.0, 90.0, 100.0, 75.0, 120.0, 110.0],
        }
    ).write_parquet(bars_path)

    bar_src = al.TableSource(
        bars_path,
        frequency="5m",
        timestamp_col="bar_time",
        session_clock=al.SessionClock.cn_equity(),
    )
    assert bar_src.frequency == "5m"
    assert bar_src.timestamp_col == "bar_time"
    assert bar_src.session_clock == al.SessionClock("cn_equity")

    # Reject negative lag_g eagerly at construction (no intraday lookahead)
    with pytest.raises(ValueError, match="lag_g"):
        al.IntradayRollupJoin(
            bar_src,
            bar_derived={"bad_lag": "lag_g(close, -1)"},
            aggs={"x": "last(bad_lag)"},
        )

    # Reject primary.* reference when bar_cutoff_time is set
    with pytest.raises(ValueError, match="primary"):
        al.IntradayRollupJoin(
            bar_src,
            bar_cutoff_time="11:30:00",
            aggs={"bad": "sum(primary.close)"},
        )

    # Reject referencing daily-only column when bar_cutoff_time is set (midday lookahead guard)
    bad_spec = al.DataSpec(
        primary=al.TableSource(daily_path),
        calendar=al.TableSource(cal_path, date_col="cal_date"),
        joins=[
            al.IntradayRollupJoin(
                bar_src,
                bar_cutoff_time="11:30:00",
                aggs={"bad_midday": "sum(daily_only_col)"},
            )
        ],
    )
    with pytest.raises(ValueError, match="midday lookahead"):
        al.AlfarsLab.from_data_spec(bad_spec, cutoff="2024-01-03")

    # 1. AM rollup with bar_cutoff_time="11:30:00": am_vol == [40.0, 30.0] and lob_ofi == [0.0, 55.0]
    am_spec = al.DataSpec(
        primary=al.TableSource(daily_path),
        calendar=al.TableSource(cal_path, date_col="cal_date"),
        joins=[
            al.IntradayRollupJoin(
                bar_src,
                bar_cutoff_time="11:30:00",
                bar_derived={"ofi": "lob_ofi(bp, bv, ap, av)"},
                aggs={
                    "am_vol": "sum(volume)",
                    "am_ofi_first": "first(ofi)",
                    "am_ofi_last": "last(ofi)",
                },
            )
        ],
    )
    with al.AlfarsLab.from_data_spec(
        am_spec, cutoff="2024-01-03", data_range=("2024-01-02", "2024-01-03")
    ) as lab:
        np.testing.assert_allclose(
            lab.factor.eval_raw("am_vol")["values"][:, 0], [40.0, 30.0], atol=1e-12
        )
        np.testing.assert_allclose(
            lab.factor.eval_raw("am_ofi_first")["values"][:, 0], [0.0, 0.0], atol=1e-12
        )
        np.testing.assert_allclose(
            lab.factor.eval_raw("am_ofi_last")["values"][:, 0], [55.0, 55.0], atol=1e-12
        )
        audit = lab.audit_truncation(
            lambda sub: sub.factor.eval("am_vol"),
            trunc_dates=["2024-01-02"],
            tol=0.0,
        )
        assert audit.passed, audit.per_date
        assert audit.max_abs_diff == 0.0

    # 2. Full-session AF-085 microstructure operators + lunch-gap reset
    full_spec = al.DataSpec(
        primary=al.TableSource(daily_path),
        calendar=al.TableSource(cal_path, date_col="cal_date"),
        joins=[
            al.IntradayRollupJoin(
                bar_src,
                bar_derived=[
                    ("prev_close", "lag_g(close, 1)"),
                    ("cum_vol", "group_cumsum(volume)"),
                    ("cmax_close", "group_cummax(close)"),
                    ("top_mask", "vol_topq_mask(close, volume, 0.5)"),
                    (
                        "slot_mean_v",
                        "intraday_same_slot_agg(volume, bar_time, 5, 'mean', 1, 1)",
                    ),
                    ("ofi", "lob_ofi(bp, bv, ap, av)"),
                    ("pm_open_ofi_bar", "where(bar_time == '13:05:00', ofi, nan)"),
                ],
                aggs={
                    "day_cum_vol": "last(cum_vol)",
                    "day_cmax_close": "last(cmax_close)",
                    "lag_valid_cnt": "count(prev_close)",
                    "ofi_sum": "sum(ofi)",
                    "pm_open_ofi": "first(pm_open_ofi_bar)",
                    "topq_vol": "sum(where(top_mask > 0.5, volume, 0.0))",
                    "slot_mean_last": "last(slot_mean_v)",
                },
            )
        ],
    )
    with al.AlfarsLab.from_data_spec(
        full_spec, cutoff="2024-01-03", data_range=("2024-01-02", "2024-01-03")
    ) as lab:
        np.testing.assert_allclose(
            lab.factor.eval_raw("day_cum_vol")["values"][:, 0], [110.0, 95.0], atol=1e-12
        )
        np.testing.assert_allclose(
            lab.factor.eval_raw("day_cmax_close")["values"][:, 0], [10.5, 10.9], atol=1e-12
        )
        np.testing.assert_allclose(
            lab.factor.eval_raw("lag_valid_cnt")["values"][:, 0], [3.0, 3.0], atol=1e-12
        )
        # Lunch gap at 13:05:00 strictly resets OFI to 0.0 -> daily sum = 0 + 55 + 0 + 20 = 75.0
        np.testing.assert_allclose(
            lab.factor.eval_raw("pm_open_ofi")["values"][:, 0], [0.0, 0.0], atol=1e-12
        )
        np.testing.assert_allclose(
            lab.factor.eval_raw("ofi_sum")["values"][:, 0], [75.0, 75.0], atol=1e-12
        )
        topq_vol = lab.factor.eval_raw("topq_vol")["values"][:, 0]
        assert np.all(np.isfinite(topq_vol)) and np.all(topq_vol > 0.0)

        # exclude_current=1: Day 1 has no prior session -> NaN; Day 2 14:00 slot sees Day 1's 20.0
        slot_mean_last = lab.factor.eval_raw("slot_mean_last")["values"][:, 0]
        assert math.isnan(slot_mean_last[0])
        assert math.isclose(slot_mean_last[1], 20.0, abs_tol=1e-12)

        audit = lab.audit_truncation(
            lambda sub: sub.factor.eval("ofi_sum"),
            trunc_dates=["2024-01-02"],
            tol=0.0,
        )
        assert audit.passed, audit.per_date
        assert audit.max_abs_diff == 0.0


# ---------------------------------------------------------------------------
# AF-090: Cross-midnight CN futures trading_day Hive partitioning
# ---------------------------------------------------------------------------


def test_af090_futures_cross_midnight_trading_day_partitioning(tmp_path: Path):
    """Hive trading_day=20240103 containing a 2024-01-02 21:05:00 night bar must
    be physically excluded at cutoff='2024-01-02' under cn_futures SessionClock."""
    cal_path = tmp_path / "cal.parquet"
    pl.DataFrame({"cal_date": ["20240102", "20240103"], "is_open": [1, 1]}).write_parquet(cal_path)

    daily_path = tmp_path / "fut_daily.parquet"
    pl.DataFrame(
        {
            "ts_code": ["RB", "RB"],
            "trade_date": [dt.date(2024, 1, 2), dt.date(2024, 1, 3)],
            "close": [3800.0, 3850.0],
            "volume": [300.0, 10049.0],
        }
    ).write_parquet(daily_path)

    hive_root = tmp_path / "fut_5m"
    p1 = hive_root / "trading_day=20240102"
    p2 = hive_root / "trading_day=20240103"
    p1.mkdir(parents=True)
    p2.mkdir(parents=True)

    pl.DataFrame(
        {
            "ts_code": ["RB", "RB"],
            "bar_time": ["2024-01-02 09:05:00", "2024-01-02 10:00:00"],
            "close": [3790.0, 3800.0],
            "volume": [100.0, 200.0],
        }
    ).write_parquet(p1 / "part.parquet")

    # Night session bar at 2024-01-02 21:05:00 belongs to trading_day=20240103!
    pl.DataFrame(
        {
            "ts_code": ["RB", "RB"],
            "bar_time": ["2024-01-02 21:05:00", "2024-01-03 09:05:00"],
            "close": [3820.0, 3850.0],
            "volume": [9999.0, 50.0],
        }
    ).write_parquet(p2 / "part.parquet")

    bar_src = al.TableSource(
        hive_root,
        date_col="trading_day",
        partition_keys=("trading_day",),
        frequency="5m",
        timestamp_col="bar_time",
        session_clock=al.SessionClock.cn_futures(),
    )
    spec = al.DataSpec(
        primary=al.TableSource(daily_path),
        calendar=al.TableSource(cal_path, date_col="cal_date"),
        joins=[
            al.IntradayRollupJoin(
                bar_src,
                aggs={"sess_vol": "sum(volume)", "sess_open_c": "first(close)"},
                session_clock="cn_futures",
            )
        ],
    )

    # At cutoff=2024-01-02, trading_day=20240103 (with 2024-01-02 21:05:00 night bar) is excluded
    with al.AlfarsLab.from_data_spec(
        spec, cutoff="2024-01-02", data_range=("2024-01-02", "2024-01-02")
    ) as lab_cut:
        vol_cut = lab_cut.factor.eval_raw("sess_vol")["values"][:, 0]
        np.testing.assert_allclose(vol_cut, [300.0], atol=0.0)

    # Full run + tol=0.0 truncation audit
    with al.AlfarsLab.from_data_spec(
        spec, cutoff="2024-01-03", data_range=("2024-01-02", "2024-01-03")
    ) as lab_full:
        vol_full = lab_full.factor.eval_raw("sess_vol")["values"][:, 0]
        open_c = lab_full.factor.eval_raw("sess_open_c")["values"][:, 0]
        np.testing.assert_allclose(vol_full, [300.0, 10049.0], atol=0.0)
        # Under cn_futures clock, night bar 21:05 sorts BEFORE day bar 09:05 -> first(close) = 3820.0
        np.testing.assert_allclose(open_c, [3790.0, 3820.0], atol=0.0)

        audit = lab_full.audit_truncation(
            lambda sub: sub.factor.eval("sess_vol"),
            trunc_dates=["2024-01-02"],
            tol=0.0,
        )
        assert audit.passed, audit.per_date
        assert audit.max_abs_diff == 0.0


# ---------------------------------------------------------------------------
# AF-086: FuturesRollJoin (causal t-1 roll, roll_adj_ret, term-structure slots)
# ---------------------------------------------------------------------------


def test_af086_futures_roll_join_and_truncation(tmp_path: Path):
    """Verify FuturesRollJoin rejects decision_lag_td=0, performs causal t-1
    dominant roll (RB2405.SHF -> RB2410.SHF), emits clean same-contract
    roll_adj_ret on roll day, populates near/next/far slots, and passes tol=0.0."""
    cal_dates = [
        dt.date(2024, 3, 1),
        dt.date(2024, 3, 4),
        dt.date(2024, 3, 5),
        dt.date(2024, 3, 6),
        dt.date(2024, 3, 7),
    ]
    cal_path = tmp_path / "cal.parquet"
    pl.DataFrame(
        {"cal_date": [d.strftime("%Y%m%d") for d in cal_dates], "is_open": [1] * len(cal_dates)}
    ).write_parquet(cal_path)

    primary_path = tmp_path / "prod_panel.parquet"
    pl.DataFrame(
        {
            "ts_code": ["RB"] * len(cal_dates),
            "trade_date": cal_dates,
            "close": [3800.0, 3838.0, 3978.39, 4018.17, 4050.0],
            "volume": [1000.0] * len(cal_dates),
        }
    ).write_parquet(primary_path)

    # Contracts: RB2405 (near), RB2410 (next), RB2501 (far)
    # Day 0 (03-01): RB2405 OI=500 > RB2410 OI=200
    # Day 1 (03-04): RB2410 OI=600 overtakes RB2405 OI=400 -> causal lag=1 keeps RB2405 on Day 1!
    # Day 2 (03-05): RB2410 becomes dominant (is_roll_day=1.0), same-contract return = 3978.39/3939 - 1 = +1%
    contracts_rows = [
        # Day 0: 2024-03-01
        ("RB", "RB2405.SHF", cal_dates[0], dt.date(2024, 5, 15), 3800.0, 3800.0, 100.0, 500.0),
        ("RB", "RB2410.SHF", cal_dates[0], dt.date(2024, 10, 15), 3900.0, 3900.0, 50.0, 200.0),
        ("RB", "RB2501.SHF", cal_dates[0], dt.date(2025, 1, 15), 3950.0, 3950.0, 20.0, 50.0),
        # Day 1: 2024-03-04 (RB2410 OI overtakes RB2405, but decision_lag_td=1 defers switch to Day 2)
        ("RB", "RB2405.SHF", cal_dates[1], dt.date(2024, 5, 15), 3838.0, 3838.0, 90.0, 400.0),
        ("RB", "RB2410.SHF", cal_dates[1], dt.date(2024, 10, 15), 3939.0, 3939.0, 120.0, 600.0),
        ("RB", "RB2501.SHF", cal_dates[1], dt.date(2025, 1, 15), 3980.0, 3980.0, 25.0, 60.0),
        # Day 2: 2024-03-05 (Switch day: dominant = RB2410, roll_adj_ret = 3978.39 / 3939.0 - 1.0 = 0.01)
        ("RB", "RB2405.SHF", cal_dates[2], dt.date(2024, 5, 15), 3850.0, 3850.0, 70.0, 300.0),
        ("RB", "RB2410.SHF", cal_dates[2], dt.date(2024, 10, 15), 3978.39, 3978.39, 150.0, 800.0),
        ("RB", "RB2501.SHF", cal_dates[2], dt.date(2025, 1, 15), 4010.0, 4010.0, 30.0, 70.0),
        # Day 3: 2024-03-06 (RB2410 continues)
        ("RB", "RB2405.SHF", cal_dates[3], dt.date(2024, 5, 15), 3860.0, 3860.0, 60.0, 250.0),
        ("RB", "RB2410.SHF", cal_dates[3], dt.date(2024, 10, 15), 4018.1739, 4018.1739, 160.0, 900.0),
        ("RB", "RB2501.SHF", cal_dates[3], dt.date(2025, 1, 15), 4040.0, 4040.0, 35.0, 80.0),
        # Day 4: 2024-03-07
        ("RB", "RB2405.SHF", cal_dates[4], dt.date(2024, 5, 15), 3870.0, 3870.0, 55.0, 200.0),
        ("RB", "RB2410.SHF", cal_dates[4], dt.date(2024, 10, 15), 4058.355639, 4058.355639, 170.0, 950.0),
        ("RB", "RB2501.SHF", cal_dates[4], dt.date(2025, 1, 15), 4070.0, 4070.0, 40.0, 90.0),
    ]
    contracts_path = tmp_path / "fut_contracts.parquet"
    pl.DataFrame(
        contracts_rows,
        schema=[
            "fut_code",
            "ts_code",
            "trade_date",
            "delist_date",
            "close",
            "settle",
            "vol",
            "oi",
        ],
        orient="row",
    ).write_parquet(contracts_path)

    # Zero-lag selection MUST be rejected with ValueError
    with pytest.raises(ValueError, match="decision_lag_td"):
        al.FuturesRollJoin(contracts_path, decision_lag_td=0)
    with pytest.raises(ValueError, match="confirm_days"):
        al.FuturesRollJoin(contracts_path, confirm_days=0)

    spec = al.DataSpec(
        primary=al.TableSource(primary_path),
        calendar=al.TableSource(cal_path, date_col="cal_date"),
        joins=[
            al.FuturesRollJoin(
                contracts_path,
                decision_lag_td=1,
                slots=("dominant", "near", "next", "far"),
                fields=("close", "oi"),
                compute_roll_adjusted_ret=True,
            )
        ],
        derived={
            "is_dom_2405": "where(dominant_contract == 'RB2405.SHF', 1.0, 0.0)",
            "is_dom_2410": "where(dominant_contract == 'RB2410.SHF', 1.0, 0.0)",
        },
    )

    with al.AlfarsLab.from_data_spec(
        spec, cutoff="2024-03-07", data_range=("2024-03-01", "2024-03-07")
    ) as lab:
        is_2405 = lab.factor.eval_raw("is_dom_2405")["values"][:, 0]
        is_2410 = lab.factor.eval_raw("is_dom_2410")["values"][:, 0]
        is_roll = lab.factor.eval_raw("is_roll_day")["values"][:, 0]
        roll_ret = lab.factor.eval_raw("roll_adj_ret")["values"][:, 0]
        near_c = lab.factor.eval_raw("near_close")["values"][:, 0]
        next_c = lab.factor.eval_raw("next_close")["values"][:, 0]
        far_c = lab.factor.eval_raw("far_close")["values"][:, 0]

        # Day 0 & Day 1 stay on RB2405; Day 2..4 switch to RB2410 (strictly causal t-1)
        np.testing.assert_allclose(is_2405, [1.0, 1.0, 0.0, 0.0, 0.0], atol=0.0)
        np.testing.assert_allclose(is_2410, [0.0, 0.0, 1.0, 1.0, 1.0], atol=0.0)
        np.testing.assert_allclose(is_roll, [0.0, 0.0, 1.0, 0.0, 0.0], atol=0.0)

        # Clean same-contract return (+1.0% each day, zero roll price jump on Day 2!)
        assert math.isnan(roll_ret[0])
        np.testing.assert_allclose(roll_ret[1:], [0.01, 0.01, 0.01, 0.01], rtol=0.0, atol=1e-9)

        # Term-structure slots (near=RB2405, next=RB2410, far=RB2501)
        np.testing.assert_allclose(near_c, [3800.0, 3838.0, 3850.0, 3860.0, 3870.0], atol=1e-9)
        np.testing.assert_allclose(
            next_c, [3900.0, 3939.0, 3978.39, 4018.1739, 4058.355639], atol=1e-9
        )
        np.testing.assert_allclose(far_c, [3950.0, 3980.0, 4010.0, 4040.0, 4070.0], atol=1e-9)

        audit = lab.audit_truncation(
            lambda sub: sub.factor.eval("roll_adj_ret"),
            trunc_dates=["2024-03-04", "2024-03-05"],
            tol=0.0,
        )
        assert audit.passed, audit.per_date
        assert audit.max_abs_diff == 0.0


# ---------------------------------------------------------------------------
# AF-087: OptionSurfaceJoin (BS IV, dominant_oi multiplier filter, term interp)
# ---------------------------------------------------------------------------


def test_af087_option_surface_join_and_truncation(tmp_path: Path):
    """Verify OptionSurfaceJoin rejects invalid target_tenors_days, filters out
    low-OI dividend-adjusted 10157 contracts under dominant_oi, recovers exact
    BS ATM IV, rr25/bf25, 30d/60d total-variance interpolation, pc_vol_ratio /
    pc_oi_ratio, and passes tol=0.0 truncation audit."""
    cal_dates = [dt.date(2024, 1, 2), dt.date(2024, 1, 3), dt.date(2024, 1, 4)]
    cal_path = tmp_path / "cal.parquet"
    pl.DataFrame(
        {"cal_date": [d.strftime("%Y%m%d") for d in cal_dates], "is_open": [1] * len(cal_dates)}
    ).write_parquet(cal_path)

    spot = 2.50
    rf = 0.02
    primary_path = tmp_path / "etf_daily.parquet"
    pl.DataFrame(
        {
            "ts_code": ["510050.SH"] * len(cal_dates),
            "trade_date": cal_dates,
            "close": [spot] * len(cal_dates),
            "volume": [1_000_000.0] * len(cal_dates),
            "rf": [rf] * len(cal_dates),
        }
    ).write_parquet(primary_path)

    # Reject non-positive or empty target_tenors_days eagerly
    with pytest.raises(ValueError, match="target_tenors_days"):
        al.OptionSurfaceJoin(primary_path, target_tenors_days=[0])
    with pytest.raises(ValueError, match="target_tenors_days"):
        al.OptionSurfaceJoin(primary_path, target_tenors_days=[-10])
    with pytest.raises(ValueError, match="target_tenors_days"):
        al.OptionSurfaceJoin(primary_path, target_tenors_days=[])

    # Build synthetic BS option chain with 3 expiries (dte=20, 50, 80) and put skew
    # Strike grid around forward (~2.50..2.51): OTM put (2.35), ATM (2.50), OTM call (2.65)
    tenor_specs = [
        (20, 0.20, 0.24, 0.18),  # (dte, atm_iv, put_wing_iv, call_wing_iv)
        (50, 0.25, 0.29, 0.23),
        (80, 0.28, 0.31, 0.26),
    ]
    opt_rows: list[dict[str, object]] = []
    cid = 10000001
    for d in cal_dates:
        for dte, atm_iv, put_iv, call_iv in tenor_specs:
            tau = dte / 365.0
            mat = d + dt.timedelta(days=dte)
            fwd = spot * math.exp(rf * tau)
            # Strikes: OTM put (~25d), ATM (= fwd), OTM call (~25d)
            k_put = round(fwd * math.exp(-0.7 * put_iv * math.sqrt(tau)), 4)
            k_atm = round(fwd, 4)
            k_call = round(fwd * math.exp(0.7 * call_iv * math.sqrt(tau)), 4)
            for strike, iv_for_k in ((k_put, put_iv), (k_atm, atm_iv), (k_call, call_iv)):
                for cp, is_call, vol, oi in (("C", True, 200.0, 1000.0), ("P", False, 300.0, 1500.0)):
                    px = _bs_price(spot, strike, tau, iv_for_k, rf, 0.0, is_call=is_call)
                    opt_rows.append(
                        {
                            "underlying": "510050.SH",
                            "ts_code": f"{cid}.SH",
                            "trade_date": d,
                            "call_put": cp,
                            "exercise_price": strike,
                            "maturity_date": mat,
                            "close": px,
                            "vol": vol,
                            "oi": oi,
                            "per_unit": 10000.0,
                        }
                    )
                    cid += 1

            # Inject low-OI dividend-adjusted 10157 series with wildly distorted 80% IV
            # dominant_oi MUST filter these out completely!
            px_distorted = _bs_price(spot, k_atm, tau, 0.80, rf, 0.0, is_call=True)
            opt_rows.append(
                {
                    "underlying": "510050.SH",
                    "ts_code": f"{cid}.SH",
                    "trade_date": d,
                    "call_put": "C",
                    "exercise_price": k_atm,
                    "maturity_date": mat,
                    "close": px_distorted,
                    "vol": 9999.0,
                    "oi": 50.0,
                    "per_unit": 10157.0,
                }
            )
            cid += 1

    opt_path = tmp_path / "opt_chain.parquet"
    pl.DataFrame(opt_rows).write_parquet(opt_path)

    spec = al.DataSpec(
        primary=al.TableSource(primary_path),
        calendar=al.TableSource(cal_path, date_col="cal_date"),
        joins=[
            al.OptionSurfaceJoin(
                opt_path,
                multiplier_policy="dominant_oi",
                min_dte=7,
                target_tenors_days=(30, 60),
                metrics=("atm_iv", "rr25", "bf25", "term_slope", "pc_vol_ratio", "pc_oi_ratio"),
                rf_field="rf",
            )
        ],
    )

    # Exact total-variance interpolation oracle for 30d (between 20d@0.20 and 50d@0.25)
    # and 60d (between 50d@0.25 and 80d@0.28)
    def expected_tv_iv(d1: int, iv1: float, d2: int, iv2: float, target: int) -> float:
        t1, t2, tt = d1 / 365.0, d2 / 365.0, target / 365.0
        w1, w2 = iv1 * iv1 * t1, iv2 * iv2 * t2
        w_t = w1 + (tt - t1) / (t2 - t1) * (w2 - w1)
        return math.sqrt(w_t / tt)

    exp_iv_30 = expected_tv_iv(20, 0.20, 50, 0.25, 30)
    exp_iv_60 = expected_tv_iv(50, 0.25, 80, 0.28, 60)

    with al.AlfarsLab.from_data_spec(
        spec, cutoff="2024-01-04", data_range=("2024-01-02", "2024-01-04")
    ) as lab:
        iv30 = lab.factor.eval_raw("atm_iv_30d")["values"][:, 0]
        iv60 = lab.factor.eval_raw("atm_iv_60d")["values"][:, 0]
        slope = lab.factor.eval_raw("term_slope")["values"][:, 0]
        rr25 = lab.factor.eval_raw("rr25_30d")["values"][:, 0]
        bf25 = lab.factor.eval_raw("bf25_30d")["values"][:, 0]
        pc_vol = lab.factor.eval_raw("pc_vol_ratio")["values"][:, 0]
        pc_oi = lab.factor.eval_raw("pc_oi_ratio")["values"][:, 0]

        np.testing.assert_allclose(iv30, [exp_iv_30] * 3, rtol=0.0, atol=1e-4)
        np.testing.assert_allclose(iv60, [exp_iv_60] * 3, rtol=0.0, atol=1e-4)
        np.testing.assert_allclose(slope, [exp_iv_60 - exp_iv_30] * 3, rtol=0.0, atol=1e-4)
        # Put skew: call_wing_iv < put_wing_iv => rr25 < 0; butterfly is finite
        assert np.all(rr25 < 0.0)
        assert np.all(np.isfinite(bf25))
        # Dominant-OI 10000 series has put/call vol = 300/200 = 1.5 and oi = 1500/1000 = 1.5
        # (distorted 10157 series with vol=9999 was filtered out!)
        np.testing.assert_allclose(pc_vol, [1.5] * 3, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(pc_oi, [1.5] * 3, rtol=0.0, atol=1e-12)

        audit = lab.audit_truncation(
            lambda sub: sub.factor.eval("atm_iv_30d"),
            trunc_dates=["2024-01-03"],
            tol=0.0,
        )
        assert audit.passed, audit.per_date
        assert audit.max_abs_diff == 0.0


# ---------------------------------------------------------------------------
# AF-088 & AF-089: Cross-asset DataEnv routes, from_config products, PIT tables
# ---------------------------------------------------------------------------


def test_af088_af089_cross_asset_dataenv_and_pit_contracts(tmp_path: Path):
    """Verify DataEnv '1h'/'8h' route resolution, from_config accepting
    futures/option/macro products without unsupported-product error, and
    synthetic PIT opt_contract_adj (10005776.SH 10000 -> 10157) + T+1 fund_nav
    (strict_after=True) passing audit_truncation(..., tol=0.0)."""
    # 1. DataEnv '1h' and '8h' routes
    src_1h = al.DataSource("crypto_1h_src", "parquet", ["1h"], {"root": str(tmp_path)})
    src_8h = al.DataSource("funding_8h_src", "parquet", ["8h"], {"root": str(tmp_path)})
    env = al.DataEnv(
        "research",
        [src_1h, src_8h],
        None,
        None,
        "cal_src",
        "crypto_1h_src",
        routes={"1h": "crypto_1h_ds", "8h": "funding_8h_ds"},
    )
    assert env.resolve("close", "1h") == "crypto_1h_ds"
    assert env.resolve("close", "8h") == "funding_8h_ds"
    with pytest.raises(ValueError, match="unsupported frequency"):
        env.resolve("close", "4h")

    # 2. from_config accepts tushare product = futures / option / macro
    cal_file = tmp_path / "trade_cal.parquet"
    pl.DataFrame({"cal_date": ["20240102", "20240103"], "is_open": [1, 1]}).write_parquet(cal_file)
    for product in ("futures", "option", "macro"):
        prod_root = tmp_path / f"ts_{product}"
        prod_root.mkdir()
        cfg = tmp_path / f"cfg_{product}.toml"
        cfg.write_text(
            f"""
version = 1

[env]
scope = "research"

[instrument]
symbols = ["RB2405.SHF"]

[data]
calendar_source = "cal_src"

[data.routes]
"1d" = "main_ds"

[[data.sources]]
name = "cal_src"
kind = "parquet"
transport = "FileScan"
[data.sources.params]
root = "{cal_file.as_posix()}"
layout = "calendar_file"

[[data.sources]]
name = "ts_src"
kind = "tushare"
transport = "FileScan"
[data.sources.params]
root = "{prod_root.as_posix()}"
product = "{product}"

[[data.datasets]]
name = "main_ds"
source = "ts_src"
frequency = "1d"
partition_keys = ["trade_date"]
""".lstrip(),
            encoding="utf-8",
        )
        try:
            lab = al.AlfarsLab.from_config(cfg)
            lab.close()
        except ValueError as exc:
            assert "unsupported tushare product" not in str(exc), (
                f"from_config rejected product={product!r}: {exc}"
            )

    # 3. Synthetic PIT opt_contract_adj (10005776.SH 10000 -> 10157 on ex-div 2024-01-04)
    #    + T+1 fund_nav (strict_after=True so day-t NAV is visible starting day t+1)
    cal_dates = [
        dt.date(2024, 1, 2),
        dt.date(2024, 1, 3),
        dt.date(2024, 1, 4),
        dt.date(2024, 1, 5),
    ]
    pit_cal = tmp_path / "pit_cal.parquet"
    pl.DataFrame(
        {"cal_date": [d.strftime("%Y%m%d") for d in cal_dates], "is_open": [1] * len(cal_dates)}
    ).write_parquet(pit_cal)

    primary_pit = tmp_path / "opt_primary.parquet"
    pl.DataFrame(
        {
            "ts_code": ["10005776.SH"] * len(cal_dates),
            "trade_date": cal_dates,
            "close": [0.15, 0.16, 0.17, 0.18],
            "volume": [100.0] * len(cal_dates),
        }
    ).write_parquet(primary_pit)

    opt_adj_path = tmp_path / "opt_contract_adj.parquet"
    pl.DataFrame(
        {
            "ts_code": ["10005776.SH", "10005776.SH"],
            "effective_date": [dt.date(2024, 1, 2), dt.date(2024, 1, 4)],
            "per_unit": [10000.0, 10157.0],
        }
    ).write_parquet(opt_adj_path)

    fund_nav_path = tmp_path / "fund_nav.parquet"
    pl.DataFrame(
        {
            "ts_code": ["10005776.SH"] * len(cal_dates),
            "nav_date": cal_dates,
            "unit_nav": [1.10, 1.12, 1.15, 1.18],
        }
    ).write_parquet(fund_nav_path)

    spec = al.DataSpec(
        primary=al.TableSource(primary_pit),
        calendar=al.TableSource(pit_cal, date_col="cal_date"),
        joins=[
            al.AsofJoin(
                opt_adj_path,
                by="ts_code",
                event_date="effective_date",
                fields=["per_unit"],
            ),
            al.AsofJoin(
                fund_nav_path,
                by="ts_code",
                event_date="nav_date",
                fields=["unit_nav"],
                strict_after=True,
            ),
        ],
    )

    with al.AlfarsLab.from_data_spec(
        spec, cutoff="2024-01-05", data_range=("2024-01-02", "2024-01-05")
    ) as lab:
        per_unit = lab.factor.eval_raw("per_unit")["values"][:, 0]
        unit_nav = lab.factor.eval_raw("unit_nav")["values"][:, 0]

        # Pre-ex-div (01-02, 01-03) sees 10000; post-ex-div (01-04, 01-05) sees 10157
        np.testing.assert_allclose(per_unit, [10000.0, 10000.0, 10157.0, 10157.0], atol=0.0)
        # T+1 fund_nav (strict_after=True): Day 0 is NaN, Days 1..3 see lagged NAV [1.10, 1.12, 1.15]
        assert math.isnan(unit_nav[0])
        np.testing.assert_allclose(unit_nav[1:], [1.10, 1.12, 1.15], atol=1e-12)

        audit_adj = lab.audit_truncation(
            lambda sub: sub.factor.eval("per_unit"),
            trunc_dates=["2024-01-03", "2024-01-04"],
            tol=0.0,
        )
        assert audit_adj.passed, audit_adj.per_date
        assert audit_adj.max_abs_diff == 0.0

        audit_nav = lab.audit_truncation(
            lambda sub: sub.factor.eval("unit_nav"),
            trunc_dates=["2024-01-03", "2024-01-04"],
            tol=0.0,
        )
        assert audit_nav.passed, audit_nav.per_date
        assert audit_nav.max_abs_diff == 0.0
