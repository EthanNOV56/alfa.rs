"""Regression & contract tests for AF-031..AF-034 (raw-pit-universe-0.7, v0.7.0).

All fixtures are explicitly labeled synthetic mathematical/PIT verification panels.
"""

from __future__ import annotations

import datetime as dt
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import alfars


def _business_dates(start: dt.date, count: int) -> list[str]:
    out: list[str] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur.strftime("%Y%m%d"))
        cur += dt.timedelta(days=1)
    return out


# ---------------------------------------------------------------------------
# AF-031: Expr DSL conditional, null, ts_median, cs_rank_pct, string, curve ops
# ---------------------------------------------------------------------------


def test_af031_expr_dsl_conditional_null_string_and_curve_ops():
    df = pl.DataFrame(
        {
            "trade_date": ["20240102", "20240103", "20240104"] * 2,
            "ts_code": ["110043.SH"] * 3 + ["123001.SZ"] * 3,
            "cb_type": ["CB"] * 3 + ["EB"] * 3,
            "stk_code": ["600000.SH"] * 3 + ["300001.SZ"] * 3,
            "open": [100.0, 101.0, 102.0, 90.0, 91.0, 92.0],
            "high": [102.0, 103.0, 104.0, 92.0, 93.0, 94.0],
            "low": [99.0, 100.0, 101.0, 89.0, 90.0, 91.0],
            "close": [101.0, -1.0, 103.0, 91.0, 92.0, 93.0],
            "vwap": [100.5, 101.5, 102.5, 90.5, 91.5, 92.5],
            "volume": [1000.0, 0.0, 1200.0, 500.0, 600.0, 700.0],
            "amount": [1e6, 0.0, 1.2e6, 5e5, 6e5, 7e5],
            "y1": [2.0] * 6,
            "y5": [3.0] * 6,
            "tenor": [3.0, 0.5, 8.0, 1.0, 5.0, float("nan")],
        }
    )
    with alfars.AlfarsLab.from_dataframe(df, allow_custom_fields=True) as lab:
        lab.set_cutoff("2024-01-04")
        lab.set_data_range("2024-01-02", "2024-01-04")
        res = lab.factor.eval_many_raw(
            {
                "clean_close": "where(and(is_finite(close), gt(close, 0)), close, nan)",
                "if_else_close": "if_else(gt(close, 0), close, 999.0)",
                "filled": "coalesce(where(gt(close, 0), close, nan), 100.0)",
                "fill_nan_op": "fill_nan(where(gt(close, 0), close, nan), 50.0)",
                "is_nan_op": "is_nan(where(gt(close, 0), close, nan))",
                "med2": "ts_median(vwap, 2)",
                "rpct": "cs_rank_pct(vwap)",
                "is_cb": 'eq_str(cb_type, "CB")',
                "in_cb_eb": "in_str(cb_type, 'CB', 'EB')",
                "is_300": 'startswith(stk_code, "300")',
                "contains_000": 'contains_str(stk_code, "000")',
                "not_sz": 'not(endswith(symbol, ".SZ"))',
                "board_is_300": 'eq_str(str_slice(stk_code, 0, 3), "300")',
                "rf": "interp_curve(tenor, 1.0, y1, 5.0, y5)",
                "rf_fb": "interp_curve(tenor, 1.0, y1, 5.0, y5, 2.75)",
                "variadic_and": "and(gt(open, 0), gt(high, 0), gt(low, 0), gt(volume, 0))",
            }
        )
        assert res["failed"] == 0, res["failures"]
        vals = res["values"]
        codes = res["codes"]
        i_sh = codes.index("110043.SH")
        i_sz = codes.index("123001.SZ")

        # where / if_else / coalesce / fill_nan / is_nan (unselected NaN does not poison)
        assert np.isnan(vals["clean_close"][1, i_sh])
        assert vals["clean_close"][0, i_sh] == pytest.approx(101.0)
        assert vals["if_else_close"][1, i_sh] == pytest.approx(999.0)
        assert vals["filled"][1, i_sh] == pytest.approx(100.0)
        assert vals["fill_nan_op"][1, i_sh] == pytest.approx(50.0)
        assert vals["is_nan_op"][1, i_sh] == 1.0 and vals["is_nan_op"][0, i_sh] == 0.0

        # ts_median
        assert vals["med2"][1, i_sh] == pytest.approx(101.0)
        assert vals["med2"][2, i_sh] == pytest.approx(102.0)

        # cs_rank_pct: rank_avg / N in (0, 1] (distinct from cs_rank (r-1)/(N-1))
        # On day 0: 123001.SZ has 90.5 (rank 1/2 = 0.5), 110043.SH has 100.5 (rank 2/2 = 1.0)
        assert vals["rpct"][0, i_sz] == pytest.approx(0.5)
        assert vals["rpct"][0, i_sh] == pytest.approx(1.0)

        # String predicates & symbol pseudo-field & str_slice
        assert vals["is_cb"][0, i_sh] == 1.0 and vals["is_cb"][0, i_sz] == 0.0
        assert vals["in_cb_eb"][0, i_sh] == 1.0 and vals["in_cb_eb"][0, i_sz] == 1.0
        assert vals["is_300"][0, i_sh] == 0.0 and vals["is_300"][0, i_sz] == 1.0
        assert vals["contains_000"][0, i_sh] == 1.0 and vals["contains_000"][0, i_sz] == 1.0
        assert vals["not_sz"][0, i_sh] == 1.0 and vals["not_sz"][0, i_sz] == 0.0
        assert vals["board_is_300"][0, i_sh] == 0.0 and vals["board_is_300"][0, i_sz] == 1.0

        # interp_curve vs np.interp (clamped + fallback)
        assert vals["rf"][0, i_sh] == pytest.approx(2.5, abs=1e-12)
        assert vals["rf"][1, i_sh] == pytest.approx(2.0, abs=1e-12)  # clamped low
        assert vals["rf"][2, i_sh] == pytest.approx(3.0, abs=1e-12)  # clamped high
        assert np.isnan(vals["rf"][2, i_sz])
        assert vals["rf_fb"][2, i_sz] == pytest.approx(2.75, abs=1e-12)

        # variadic and(...)
        assert vals["variadic_and"][0, i_sh] == 1.0
        assert vals["variadic_and"][1, i_sh] == 0.0

        # Standalone symbol-only expression works without needing another physical field
        sym_only = lab.factor.eval_raw('not(endswith(symbol, ".SZ"))')
        assert sym_only["values"][0, i_sh] == 1.0 and sym_only["values"][0, i_sz] == 0.0


# ---------------------------------------------------------------------------
# AF-032: Load-time physical cutoff + declarative multi-source PIT DataSpec
# ---------------------------------------------------------------------------


def test_af032_load_time_cutoff_prevents_future_symbol_leak():
    df = pl.DataFrame(
        {
            "trade_date": ["20241230", "20241231", "20250102"],
            "ts_code": ["110043.SH", "110043.SH", "119999.SH"],
            "open": [100.0, 101.0, 102.0],
            "high": [102.0, 103.0, 104.0],
            "low": [99.0, 100.0, 101.0],
            "close": [101.0, 102.0, 103.0],
            "vwap": [100.5, 101.5, 102.5],
            "volume": [1e3, 1e3, 1e3],
            "amount": [1e6, 1e6, 1e6],
        }
    )
    with alfars.AlfarsLab.from_dataframe(
        df, cutoff="2024-12-31", data_range=("2024-12-30", "2024-12-31")
    ) as lab:
        f = lab.factor.eval("close")
        assert f.symbols == ["110043.SH"], f"2025 symbol leaked: {f.symbols}"


def test_af032_declarative_multisource_pit_dataspec_and_cache():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        pl.DataFrame(
            {
                "trade_date": ["20241230", "20241231", "20250102"],
                "ts_code": ["110043.SH", "110043.SH", "119999.SH"],
                "open": [100.0, 101.0, 102.0],
                "high": [102.0, 103.0, 104.0],
                "low": [99.0, 100.0, 101.0],
                "close": [101.0, 102.0, 103.0],
                "vol": [100.0, 200.0, 300.0],
                "amount": [100.0, 204.0, 309.0],
                "cb_value": [95.0, 96.0, 97.0],
                "bond_value": [90.0, 90.0, 90.0],
            }
        ).write_parquet(p / "daily.parquet")
        pl.DataFrame(
            {
                "ts_code": ["110043.SH", "119999.SH"],
                "cb_type": ["CB", "CB"],
                "stk_code": ["600000.SH", "300001.SZ"],
                "list_date": ["20200101", "20250102"],
                "maturity_date": ["20260101", "20310101"],
                "issue_size": [1e9, 5e8],
            }
        ).write_parquet(p / "basic.parquet")
        pl.DataFrame(
            {
                "ts_code": ["110043.SH", "110043.SH"],
                "publish_date": ["20241230", "20250102"],
                "remain_size": [8e8, 2e8],
            }
        ).write_parquet(p / "cb_share.parquet")
        pl.DataFrame(
            {
                "ts_code": ["110043.SH", "110043.SH"],
                "ann_date": ["20241231", "20250102"],
                "is_call": ["公告不强赎", "公告实施强赎"],
            }
        ).write_parquet(p / "cb_call.parquet")
        pl.DataFrame(
            {
                "trade_date": ["20241230", "20250102"],
                "curve_name": ["中债国债收益率曲线", "中债国债收益率曲线"],
                "y_1y": [2.0, 5.0],
                "y_5y": [3.0, 6.0],
            }
        ).write_parquet(p / "china_yield.parquet")
        pl.DataFrame(
            {
                "ts_code": ["110043.SH", "110043.SH"],
                "start_date": ["20241231", "20250102"],
                "end_date": ["20250105", None],
                "name": ["*ST测试", "正常"],
            }
        ).write_parquet(p / "namechange.parquet")

        spec = alfars.DataSpec(
            primary=alfars.TableSource(p / "daily.parquet", key="ts_code", date_col="trade_date"),
            joins=[
                alfars.StaticJoin(
                    p / "basic.parquet",
                    on="ts_code",
                    fields=["stk_code", "cb_type", "list_date", "maturity_date", "issue_size"],
                ),
                alfars.AsofJoin(
                    p / "cb_share.parquet",
                    by="ts_code",
                    event_date="publish_date",
                    fields={"remain_size": "cb_remain_size_yuan"},
                ),
                alfars.EventTriggerJoin(
                    p / "cb_call.parquet",
                    by="ts_code",
                    event_date="ann_date",
                    predicate='eq_str(is_call, "公告实施强赎")',
                    alias="is_called",
                    mode="ever_triggered",
                ),
                alfars.DateAsofJoin(
                    p / "china_yield.parquet",
                    event_date="trade_date",
                    filter="contains_str(curve_name, '国债')",
                    fields=["y_1y", "y_5y"],
                ),
                alfars.IntervalJoin(
                    p / "namechange.parquet",
                    by="ts_code",
                    start_date="start_date",
                    end_date="end_date",
                    predicate="contains_str(name, 'ST')",
                    alias="is_st",
                ),
            ],
            row_filter="or(is_nan(list_date), ge(trade_date, list_date), gt(vol, 0))",
            derived={
                "vwap": "where(and(gt(vol, 0), gt(amount, 0)), mul(div(amount, vol), 1000.0), nan)",
                "pit_remain_size": "div(where(gt(cb_remain_size_yuan, 0), cb_remain_size_yuan, issue_size), 1e8)",
                "cb_remain_days": "calendar_days_between(trade_date, maturity_date)",
                "remain_years": "div(cb_remain_days, 365.0)",
                "rf": "div(interp_curve(remain_years, 1.0, y_1y, 5.0, y_5y, 2.5), 100.0)",
                "listed_td_cnt": "bar_index_since_listing()",
                "stk_board": "str_slice(stk_code, 0, 3)",
            },
        )
        cache_dir = p / "cache"
        with alfars.AlfarsLab.from_data_spec(spec, cutoff="2024-12-31", cache_dir=cache_dir) as lab:
            lab.set_data_range("2024-12-30", "2024-12-31")
            f = lab.factor.eval("is_called")
            assert f.symbols == ["110043.SH"], f"2025 symbol leaked: {f.symbols}"
            raw = lab.factor.eval_many_raw(
                {
                    "is_called": "is_called",
                    "is_st": "is_st",
                    "pit_remain_size": "pit_remain_size",
                    "listed_td_cnt": "listed_td_cnt",
                    "is_600": 'eq_str(stk_board, "600")',
                    "rf": "rf",
                }
            )
            assert raw["failed"] == 0, raw["failures"]
            assert float(raw["values"]["is_called"][-1, 0]) == 0.0
            assert float(raw["values"]["is_st"][0, 0]) == 0.0
            assert float(raw["values"]["is_st"][1, 0]) == 1.0
            assert float(raw["values"]["pit_remain_size"][-1, 0]) == pytest.approx(8.0)
            assert list(raw["values"]["listed_td_cnt"][:, 0]) == [1.0, 2.0]
            assert float(raw["values"]["is_600"][0, 0]) == 1.0
            assert 0.02 <= float(raw["values"]["rf"][0, 0]) <= 0.03

        # Verify content-addressed cache materialized and hits cleanly on second load
        cached_files = list(cache_dir.glob("view_*.parquet"))
        assert len(cached_files) == 1
        with alfars.AlfarsLab.from_data_spec(spec, cutoff="2024-12-31", cache_dir=cache_dir) as lab2:
            lab2.set_data_range("2024-12-30", "2024-12-31")
            assert lab2.factor.eval("is_called").symbols == ["110043.SH"]


# ---------------------------------------------------------------------------
# AF-033: Cross-asset ForeignAsset / underlying projection (fields + universes)
# ---------------------------------------------------------------------------


def test_af033_cross_asset_foreign_key_underlying_projection():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        dates = _business_dates(dt.date(2024, 1, 2), 20)
        # Underlying A-share market: 4 stocks with full 20-day history
        stk_rows = []
        for j, s in enumerate(["600000.SH", "600001.SH", "600002.SH", "600003.SH"]):
            for t, d in enumerate(dates):
                stk_rows.append(
                    {
                        "trade_date": d,
                        "ts_code": s,
                        "open": 10.0 + 0.1 * t,
                        "high": 10.5 + 0.1 * t,
                        "low": 9.5 + 0.1 * t,
                        "close": 10.0 + 0.1 * t + j,
                        "vwap": 10.0 + 0.1 * t + j,
                        "volume": 1e5,
                        "amount": (j + 1) * 1e7,
                    }
                )
        pl.DataFrame(stk_rows).write_parquet(p / "stk.parquet")

        # CB lists ONLY on the last 5 days and references 600000.SH (smallest) and 600003.SH (largest)
        cb_rows = []
        for cb_code, stk_code in [("110043.SH", "600000.SH"), ("110044.SH", "600003.SH")]:
            for t, d in enumerate(dates[-5:]):
                cb_rows.append(
                    {
                        "trade_date": d,
                        "ts_code": cb_code,
                        "stk_code": stk_code,
                        "open": 100.0,
                        "high": 101.0,
                        "low": 99.0,
                        "close": 100.0 + t,
                        "vwap": 100.0 + t,
                        "volume": 1e4,
                        "amount": 1e6,
                    }
                )
        pl.DataFrame(cb_rows).write_parquet(p / "cb.parquet")

        u_stk_hard = alfars.UniverseSpec(name="ashare_hard", expr="gt(amount, 0)")
        u_stk_top50 = alfars.UniverseSpec(
            name="ashare_top50", parent="ashare_hard", expr="gt(cs_rank_pct(amount), 0.50)"
        )
        stk_spec = alfars.DataSpec(
            primary=alfars.TableSource(p / "stk.parquet", key="ts_code", date_col="trade_date"),
            universes=[u_stk_hard, u_stk_top50],
        )
        cb_spec = alfars.DataSpec(
            primary=alfars.TableSource(p / "cb.parquet", key="ts_code", date_col="trade_date"),
            foreign_assets={
                "underlying": alfars.ForeignAsset(
                    data=stk_spec,
                    foreign_key="stk_code",
                    target_key="ts_code",
                    project_fields={"stk_ma10": "ts_mean(close, 10)"},
                    project_universes=["ashare_hard", "ashare_top50"],
                ),
            },
        )
        with alfars.AlfarsLab.from_data_spec(cb_spec, cutoff=dates[-1]) as lab:
            lab.set_data_range(dates[-5], dates[-1])
            # Full-history 10-day underlying MA is finite even on CB's very first listing day!
            raw = lab.factor.eval_many_raw(
                {
                    "direct": "stk_ma10",
                    "ns": "underlying.stk_ma10",
                    "in_hard": "underlying.in_universe('ashare_hard')",
                    "in_top50": "underlying.in_universe('ashare_top50')",
                }
            )
            assert raw["failed"] == 0, raw["failures"]
            assert np.all(np.isfinite(raw["values"]["direct"]))
            np.testing.assert_allclose(raw["values"]["direct"], raw["values"]["ns"])
            i_43 = raw["codes"].index("110043.SH")  # underlying 600000.SH (rank_pct = 0.25 <= 0.50)
            i_44 = raw["codes"].index("110044.SH")  # underlying 600003.SH (rank_pct = 1.00 > 0.50)
            assert np.all(raw["values"]["in_hard"][:, i_43] == 1.0)
            assert np.all(raw["values"]["in_top50"][:, i_43] == 0.0)
            assert np.all(raw["values"]["in_top50"][:, i_44] == 1.0)


# ---------------------------------------------------------------------------
# AF-034: Cascading Rust UniverseSpec + Pipeline + physical truncation audit
# ---------------------------------------------------------------------------


def test_af034_declarative_cascading_universe_spec_and_truncation_audit():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        dates = _business_dates(dt.date(2023, 1, 2), 60)
        rng = np.random.default_rng(11)
        syms = [f"1100{i:02d}.SH" for i in range(1, 13)]
        rows = [
            {
                "trade_date": d,
                "ts_code": s,
                "cb_type": "EB" if j == 0 else "CB",
                "stk_code": "300001.SZ" if j == 1 else f"6000{j:02d}.SH",
                "open": 100.0 + j,
                "high": 101.0 + j,
                "low": 99.0 + j,
                "close": 100.0 + j + 0.05 * t + float(rng.normal(0, 0.2)),
                "vwap": 100.0 + j + 0.05 * t,
                "volume": 1e4,
                "amount": (1e6 if j == 2 else 1e7) + 1e5 * j,
            }
            for j, s in enumerate(syms)
            for t, d in enumerate(dates)
        ]
        pl.DataFrame(rows).write_parquet(p / "cb.parquet")

        spec = alfars.DataSpec(
            primary=alfars.TableSource(p / "cb.parquet", key="ts_code", date_col="trade_date")
        )
        u0 = alfars.UniverseSpec(name="U0", expr='and(eq_str(cb_type, "CB"), ge(amount, 5e6))')
        # U0 keeps 10 of 12 bonds (drops j=0 EB and j=2 low amount).
        # cs_rank_pct(amount) > 0.20 evaluated strictly over U0 drops bottom 2 of 10 -> 8 bonds.
        u1 = alfars.UniverseSpec(name="U1_top80", parent="U0", expr="gt(cs_rank_pct(amount), 0.20)")
        # U1_MB drops j=1 (stk_code 300001.SZ if it survived) -> <= 8 bonds.
        u2 = alfars.UniverseSpec(
            name="U1_MB", parent="U1_top80", expr='not(startswith(stk_code, "300"))'
        )

        with alfars.AlfarsLab.from_data_spec(spec, cutoff=dates[-1]) as lab:
            lab.set_data_range(dates[0], dates[-1])
            lab.universe.register(u0, u1, u2, default="U1_MB")

            st_u0 = lab.universe.stats("U0")
            st_u1 = lab.universe.stats("U1_top80")
            st_u2 = lab.universe.stats("U1_MB")
            assert st_u0["max_members"] == 10 and st_u0["min_members"] == 10
            assert st_u1["max_members"] == 8 and st_u1["min_members"] == 8
            assert st_u2["max_members"] <= 8

            pipe = alfars.Pipeline(
                universes=[u0, u1, u2],
                mask="U1_MB",
                factors={"f1": "neg(close)", "f2": "ts_mean(close, 5)"},
                optimizer=alfars.BookSpec(solver="kkt", max_weight=0.3),
            )
            # Round-trip JSON serialization preserves UniverseSpecs
            pipe_rt = alfars.Pipeline.from_json(pipe.to_json())
            assert [u.name for u in pipe_rt.universes] == ["U0", "U1_top80", "U1_MB"]
            assert pipe_rt.mask == "U1_MB"

            audit = lab.audit_truncation(pipe, trunc_dates=[dates[40], dates[50]])
            assert audit.passed, audit.per_date
            assert audit.max_abs_diff == 0.0
            assert audit.universe_mismatch_cells == 0
            assert all(r["universe_mismatch_cells"] == 0 for r in audit.per_date)
