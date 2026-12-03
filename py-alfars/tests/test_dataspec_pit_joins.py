"""Regression, contract, and performance tests for AF-035..AF-037 (dataspec-polish-0.7.1).

All fixtures are explicitly labeled synthetic mathematical/PIT verification panels.
"""

from __future__ import annotations

import datetime as dt
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import alfars
from alfars._core import _resolve_source_files


def _business_dates(start: dt.date, count: int) -> list[str]:
    out: list[str] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur.strftime("%Y%m%d"))
        cur += dt.timedelta(days=1)
    return out


# ---------------------------------------------------------------------------
# AF-035: ForeignAsset cold load warmup_start pruning & vectorized projection
# ---------------------------------------------------------------------------


def test_af035_foreign_asset_cold_load_perf_and_numerical_parity():
    """Synthetic 1000d x 1000 source -> 100d x 100 parent cold load perf + exact parity."""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        dates = _business_dates(dt.date(2020, 1, 2), 1000)
        rng = np.random.default_rng(0)
        stk_syms = [f"{600000 + i:06d}.SH" for i in range(1000)]
        cb_syms = [f"11{i:04d}.SH" for i in range(100)]

        stk_df = pl.DataFrame(
            {
                "trade_date": np.tile(dates, len(stk_syms)),
                "ts_code": np.repeat(stk_syms, len(dates)),
                "open": 10.0,
                "high": 10.5,
                "low": 9.5,
                "close": rng.uniform(5.0, 50.0, size=len(dates) * len(stk_syms)),
                "vwap": 10.0,
                "volume": 1e5,
                "amount": rng.uniform(1e6, 1e8, size=len(dates) * len(stk_syms)),
            }
        )
        stk_df.write_parquet(p / "stk.parquet")

        pl.DataFrame(
            {
                "trade_date": np.tile(dates[-100:], len(cb_syms)),
                "ts_code": np.repeat(cb_syms, 100),
                "stk_code": np.repeat(stk_syms[:100], 100),
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.0,
                "vwap": 100.0,
                "volume": 1e4,
                "amount": 1e7,
            }
        ).write_parquet(p / "cb.parquet")

        u_hard = alfars.UniverseSpec(name="stk_hard", expr="ge(close, 2.0)")
        u_q85 = alfars.UniverseSpec(
            name="stk_q85",
            parent="stk_hard",
            expr="gt(cs_rank_pct(ts_median(amount, 20, 10)), 0.15)",
        )
        stk_spec = alfars.DataSpec(
            primary=alfars.TableSource(p / "stk.parquet", key="ts_code", date_col="trade_date"),
            universes=[u_hard, u_q85],
        )
        cb_spec = alfars.DataSpec(
            primary=alfars.TableSource(p / "cb.parquet", key="ts_code", date_col="trade_date"),
            foreign_assets={
                "underlying": alfars.ForeignAsset(
                    data=stk_spec,
                    foreign_key="stk_code",
                    target_key="ts_code",
                    project_fields={
                        "stock_close": "close",
                        "stock_vol": "ts_std(close, 60, 40)",
                    },
                    project_universes=["stk_hard", "stk_q85"],
                ),
            },
        )

        t0 = time.perf_counter()
        with alfars.AlfarsLab.from_data_spec(
            cb_spec,
            cutoff=dates[-1],
            warmup_start=dates[-100],
            data_range=(dates[-100], dates[-1]),
        ) as lab:
            raw_vol = lab.factor.eval_raw("stock_vol")
            raw_close = lab.factor.eval_raw("stock_close")
            raw_u = lab.factor.eval_raw("underlying.in_universe('stk_q85')")
        ms = (time.perf_counter() - t0) * 1000.0

        assert np.all(np.isfinite(raw_vol["values"]))
        assert np.all(np.isfinite(raw_close["values"]))
        assert np.all(np.isin(raw_u["values"], [0.0, 1.0]))
        assert ms < 2500.0, f"AF-035 cold ForeignAsset too slow: {ms:.1f} ms"

        # Numerical parity against full-history explicit lookback_days=1000
        cb_spec_full = alfars.DataSpec(
            primary=alfars.TableSource(p / "cb.parquet", key="ts_code", date_col="trade_date"),
            foreign_assets={
                "underlying": alfars.ForeignAsset(
                    data=stk_spec,
                    foreign_key="stk_code",
                    target_key="ts_code",
                    project_fields={
                        "stock_close": "close",
                        "stock_vol": "ts_std(close, 60, 40)",
                    },
                    project_universes=["stk_hard", "stk_q85"],
                    lookback_days=1000,
                ),
            },
        )
        with alfars.AlfarsLab.from_data_spec(
            cb_spec_full,
            cutoff=dates[-1],
            warmup_start=dates[-100],
            data_range=(dates[-100], dates[-1]),
        ) as lab_full:
            full_vol = lab_full.factor.eval_raw("stock_vol")["values"]
            full_u = lab_full.factor.eval_raw("underlying.in_universe('stk_q85')")["values"]

        np.testing.assert_allclose(raw_vol["values"], full_vol, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(raw_u["values"], full_u)


def test_af035_hive_min_date_pruning_and_truncation_audit_invariance():
    """Verify Hive year/date min_date pruning, calendar-aware lookback, and audit_truncation == 0."""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        hive_root = p / "stk_hive"
        # Build synthetic multi-year Hive layout across 2020..2024
        dates_2020 = _business_dates(dt.date(2020, 1, 2), 20)
        dates_2024 = _business_dates(dt.date(2024, 1, 2), 45)
        all_dates = dates_2020 + dates_2024
        syms = [f"60000{i}.SH" for i in range(6)]

        for t, d in enumerate(all_dates):
            part_dir = hive_root / f"year={d[:4]}" / f"trade_date={d}"
            part_dir.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(
                {
                    "ts_code": syms,
                    "open": [10.0 + j for j in range(len(syms))],
                    "high": [10.5 + j for j in range(len(syms))],
                    "low": [9.5 + j for j in range(len(syms))],
                    "close": [10.0 + j + 0.05 * t for j in range(len(syms))],
                    "vwap": [10.0 + j + 0.05 * t for j in range(len(syms))],
                    "volume": [1e5] * len(syms),
                    "amount": [(j + 1) * 1e7 for j in range(len(syms))],
                }
            ).write_parquet(part_dir / "part-0.parquet")

        # Verify _resolve_source_files skips year=2020 completely when min_date=2024-01-02
        pruned_files, is_hive = _resolve_source_files(
            hive_root,
            cutoff=dt.date(2024, 3, 1),
            min_date=dt.date(2024, 1, 2),
        )
        assert is_hive
        assert all("year=2020" not in f.as_posix() for f in pruned_files)
        assert len(pruned_files) > 0

        # Calendar & basic for listing-age counter
        pl.DataFrame({"trade_date": all_dates, "is_open": [1] * len(all_dates)}).write_parquet(
            p / "trade_cal.parquet"
        )
        pl.DataFrame(
            {"ts_code": syms, "list_date": ["20200102"] * 4 + [dates_2024[5]] * 2}
        ).write_parquet(p / "stock_basic.parquet")

        # Parent CB panel over last 25 days of 2024
        cb_dates = dates_2024[-25:]
        cb_rows = []
        for idx, (cb_s, stk_s) in enumerate(
            [(f"11000{i}.SH", syms[i]) for i in range(4)]
        ):
            for t, d in enumerate(cb_dates):
                cb_rows.append(
                    {
                        "trade_date": d,
                        "ts_code": cb_s,
                        "stk_code": stk_s,
                        "open": 100.0 + idx,
                        "high": 101.0 + idx,
                        "low": 99.0 + idx,
                        "close": 100.0 + idx + 0.1 * t,
                        "vwap": 100.0 + idx + 0.1 * t,
                        "volume": 1e4,
                        "amount": (idx + 1) * 5e6,
                    }
                )
        pl.DataFrame(cb_rows).write_parquet(p / "cb.parquet")

        u_stk = alfars.UniverseSpec(name="stk_top", expr="gt(cs_rank_pct(amount), 0.30)")
        stk_spec = alfars.DataSpec(
            primary=alfars.TableSource(hive_root, key="ts_code", date_col="trade_date"),
            calendar=p / "trade_cal.parquet",
            joins=[alfars.StaticJoin(p / "stock_basic.parquet", on="ts_code", fields=["list_date"])],
            derived={
                "listed_td_cnt": "bar_index_since_listing()",
                "td_since_list": "trading_days_since(list_date)",
            },
            universes=[u_stk],
        )
        cb_u = alfars.UniverseSpec(name="cb_u", expr="underlying.in_universe('stk_top')")
        cb_spec = alfars.DataSpec(
            primary=alfars.TableSource(p / "cb.parquet", key="ts_code", date_col="trade_date"),
            foreign_assets={
                "underlying": alfars.ForeignAsset(
                    data=stk_spec,
                    foreign_key="stk_code",
                    target_key="ts_code",
                    project_fields={
                        "stk_ma10": "ts_mean(close, 10)",
                        "stk_listed": "listed_td_cnt",
                        "stk_td_since": "td_since_list",
                    },
                    project_universes=["stk_top"],
                    lookback_days=15,
                )
            },
            universes=[cb_u],
        )

        with alfars.AlfarsLab.from_data_spec(
            cb_spec,
            cutoff=cb_dates[-1],
            warmup_start=cb_dates[0],
            data_range=(cb_dates[0], cb_dates[-1]),
        ) as lab:
            raw = lab.factor.eval_many_raw(
                {"stk_ma10": "stk_ma10", "stk_listed": "stk_listed", "stk_td_since": "stk_td_since"}
            )
            assert raw["failed"] == 0, raw["failures"]
            assert np.all(np.isfinite(raw["values"]["stk_ma10"]))
            # Old stocks listed in 2020 keep > 20 trading days of listing age even with 2020 pruned
            assert np.all(raw["values"]["stk_listed"] >= 40.0)
            assert np.all(raw["values"]["stk_td_since"] >= 40.0)

            pipe = alfars.Pipeline(
                universes=[cb_u],
                mask="cb_u",
                factors={"f1": "div(close, stk_ma10)"},
                optimizer=alfars.BookSpec(solver="kkt", max_weight=0.5),
            )
            audit = lab.audit_truncation(pipe, trunc_dates=[cb_dates[15], cb_dates[20]])
            assert audit.passed, audit.per_date
            assert audit.max_abs_diff == 0.0
            assert audit.universe_mismatch_cells == 0


# ---------------------------------------------------------------------------
# AF-036: DataSpec DSL date-column vs literal comparisons
# ---------------------------------------------------------------------------


def test_af036_dataspec_dsl_date_literal_comparison():
    """Verify date-column vs YYYYMMDD / YYYY-MM-DD / int literals in row_filter & derived."""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        base_df = pl.DataFrame(
            {
                "trade_date": ["20210531", "20210601", "20210602"],
                "ts_code": ["110043.SH"] * 3,
                "open": [100.0, 101.0, 102.0],
                "high": [101.0, 102.0, 103.0],
                "low": [99.0, 100.0, 101.0],
                "close": [100.0, 101.0, 102.0],
                "vwap": [100.0, 101.0, 102.0],
                "volume": [1e4] * 3,
                "amount": [1e6] * 3,
            }
        )
        base_df.write_parquet(p / "daily_str.parquet")
        base_df.with_columns(pl.col("trade_date").cast(pl.Int64)).write_parquet(p / "daily_int.parquet")

        for fname in ("daily_str.parquet", "daily_int.parquet"):
            spec = alfars.DataSpec(
                primary=alfars.TableSource(p / fname, key="ts_code", date_col="trade_date"),
                row_filter="ge(trade_date, '20210601')",
                derived={
                    "post_iso": "ge(trade_date, '2021-06-02')",
                    "post_int": "ge(trade_date, 20210602)",
                    "rev_cmp": "lt('2021-06-01', trade_date)",
                    "infix_cmp": "trade_date >= '2021-06-02'",
                    "days_to_ref": "calendar_days_between(trade_date, '2021-06-05')",
                },
            )
            with alfars.AlfarsLab.from_data_spec(spec, cutoff="2021-06-02") as lab:
                lab.set_data_range("2021-06-01", "2021-06-02")
                raw = lab.factor.eval_many_raw(
                    {
                        "post_iso": "post_iso",
                        "post_int": "post_int",
                        "rev_cmp": "rev_cmp",
                        "infix_cmp": "infix_cmp",
                        "days_to_ref": "days_to_ref",
                    }
                )
                assert raw["failed"] == 0, raw["failures"]
                assert raw["dates"] == ["2021-06-01", "2021-06-02"]
                for k in ("post_iso", "post_int", "rev_cmp", "infix_cmp"):
                    assert raw["values"][k][:, 0].tolist() == [0.0, 1.0], (fname, k)
                assert raw["values"]["days_to_ref"][:, 0].tolist() == [4.0, 3.0]

        # Invalid date string compared to a date column must raise a clear ValueError
        bad_spec = alfars.DataSpec(
            primary=alfars.TableSource(p / "daily_str.parquet", key="ts_code", date_col="trade_date"),
            row_filter="ge(trade_date, 'not-a-date')",
        )
        with (
            pytest.raises(ValueError, match="invalid date literal"),
            alfars.AlfarsLab.from_data_spec(bad_spec, cutoff="2021-06-02"),
        ):
            pass

        bad_num_spec = alfars.DataSpec(
            primary=alfars.TableSource(p / "daily_str.parquet", key="ts_code", date_col="trade_date"),
            row_filter="ge(trade_date, 123.45)",
        )
        with (
            pytest.raises(ValueError, match="invalid numeric date literal"),
            alfars.AlfarsLab.from_data_spec(bad_num_spec, cutoff="2021-06-02"),
        ):
            pass


# ---------------------------------------------------------------------------
# AF-037: Post-foreign derived / post_derived & nullable adj_factor handling
# ---------------------------------------------------------------------------


def test_af037_dataspec_post_foreign_derived_and_nullable_adj_factor():
    """Verify auto-deferred derived, explicit post_derived, and causal adj_factor sanitization."""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        pl.DataFrame(
            {
                "trade_date": ["20240102", "20240103", "20240104"] * 2,
                "ts_code": ["600000.SH"] * 3 + ["600001.SH"] * 3,
                "open": [10.0, 10.1, 10.2, 20.0, 20.2, 20.4],
                "high": [10.2, 10.3, 10.4, 20.5, 20.6, 20.8],
                "low": [9.9, 10.0, 10.1, 19.8, 20.0, 20.1],
                "close": [10.0, 10.1, 10.2, 20.0, 20.2, 20.4],
                "vwap": [10.0, 10.1, 10.2, 20.0, 20.2, 20.4],
                "volume": [1e5] * 6,
                "amount": [1e6] * 6,
                # 600000.SH: valid 2.0 on day 0, null on day 1 (should ffill to 2.0), <=0 on day 2 (ffill 2.0)
                # 600001.SH: null on day 0 (fallback 1.0), valid 1.5 on day 1, NaN on day 2 (ffill 1.5)
                "adj_factor": [2.0, None, 0.0, None, 1.5, float("nan")],
            }
        ).write_parquet(p / "stk.parquet")

        pl.DataFrame(
            {
                "trade_date": ["20240102", "20240103", "20240104"] * 2,
                "ts_code": ["110043.SH"] * 3 + ["110044.SH"] * 3,
                "stk_code": ["600000.SH"] * 3 + ["600001.SH"] * 3,
                "open": [100.0, 101.0, 102.0, 110.0, 111.0, 112.0],
                "high": [101.0, 102.0, 103.0, 111.0, 112.0, 113.0],
                "low": [99.0, 100.0, 101.0, 109.0, 110.0, 111.0],
                "close": [100.0, 101.0, 102.0, 110.0, 111.0, 112.0],
                "vwap": [100.0, 101.0, 102.0, 110.0, 111.0, 112.0],
                "volume": [1e4] * 6,
                "amount": [1e6] * 6,
                "conv_val": [95.0, 96.0, 97.0, 105.0, 106.0, 107.0],
            }
        ).write_parquet(p / "cb.parquet")

        # 1) Default sanitize_adj_factor="ffill_or_one" works WITHOUT manual derived["adj_factor"]
        stk_spec_auto = alfars.DataSpec(
            primary=alfars.TableSource(p / "stk.parquet", key="ts_code", date_col="trade_date"),
        )
        cb_spec = alfars.DataSpec(
            primary=alfars.TableSource(p / "cb.parquet", key="ts_code", date_col="trade_date"),
            foreign_assets={
                "underlying": alfars.ForeignAsset(
                    data=stk_spec_auto,
                    foreign_key="stk_code",
                    target_key="ts_code",
                    project_fields={
                        "stk_close_adj": "close",
                        "stk_af": "adj_factor",
                    },
                )
            },
            # Mix pre-foreign causal counter, auto-deferred foreign derived, and chained derived!
            derived={
                "listed_td": "bar_index_since_listing()",
                "conv_price": "div(mul(100.0, stk_close_adj), conv_val)",
                "conv_prem": "sub(div(close, conv_price), 1.0)",
            },
            post_derived={
                "conv_price_ns": "div(mul(100.0, underlying.stk_close_adj), conv_val)",
            },
        )
        with alfars.AlfarsLab.from_data_spec(
            cb_spec, cutoff="2024-01-04", warmup_start="2024-01-03"
        ) as lab:
            lab.set_data_range("2024-01-03", "2024-01-04")
            raw = lab.factor.eval_many_raw(
                {
                    "listed_td": "listed_td",
                    "stk_af": "stk_af",
                    "conv_price": "conv_price",
                    "conv_prem": "conv_prem",
                    "conv_price_ns": "conv_price_ns",
                }
            )
            assert raw["failed"] == 0, raw["failures"]
            i_43 = raw["codes"].index("110043.SH")
            i_44 = raw["codes"].index("110044.SH")

            # Pre-foreign bar_index_since_listing still ran BEFORE warmup_start trim -> [2.0, 3.0]!
            assert raw["values"]["listed_td"][:, i_43].tolist() == [2.0, 3.0]
            # Causal adj_factor sanitization: 600000.SH -> [2.0, 2.0]; 600001.SH -> [1.5, 1.5]
            np.testing.assert_allclose(raw["values"]["stk_af"][:, i_43], [2.0, 2.0])
            np.testing.assert_allclose(raw["values"]["stk_af"][:, i_44], [1.5, 1.5])
            # Auto-deferred derived + chained derived + explicit post_derived exact parity
            assert np.all(np.isfinite(raw["values"]["conv_price"]))
            assert np.all(np.isfinite(raw["values"]["conv_prem"]))
            np.testing.assert_allclose(
                raw["values"]["conv_price"], raw["values"]["conv_price_ns"], rtol=1e-12, atol=1e-12
            )
            # On 2024-01-03, 600000.SH close=10.1, adj_factor=2.0 -> cumulative adj close = 20.2
            assert raw["values"]["conv_price"][0, i_43] == pytest.approx(100.0 * 20.2 / 96.0)

        # 2) Explicit derived={'adj_factor': 'coalesce(ffill(adj_factor), 1.0)'} also works
        stk_spec_explicit = alfars.DataSpec(
            primary=alfars.TableSource(p / "stk.parquet", key="ts_code", date_col="trade_date"),
            derived={"adj_factor": "coalesce(ffill(adj_factor), 1.0)"},
        )
        cb_spec_explicit = alfars.DataSpec(
            primary=alfars.TableSource(p / "cb.parquet", key="ts_code", date_col="trade_date"),
            foreign_assets={
                "underlying": alfars.ForeignAsset(
                    data=stk_spec_explicit,
                    foreign_key="stk_code",
                    target_key="ts_code",
                    project_fields={"stk_close_unadj": "close"},
                )
            },
            derived={"conv_price": "div(mul(100.0, stk_close_unadj), conv_val)"},
        )
        with alfars.AlfarsLab.from_data_spec(cb_spec_explicit, cutoff="2024-01-04") as lab2:
            lab2.set_data_range("2024-01-02", "2024-01-04")
            vals = lab2.factor.eval_raw("conv_price")["values"]
            assert np.all(np.isfinite(vals))

        # 3) sanitize_adj_factor="strict" preserves fail-closed rejection on null adj_factor
        stk_spec_strict = alfars.DataSpec(
            primary=alfars.TableSource(p / "stk.parquet", key="ts_code", date_col="trade_date"),
            sanitize_adj_factor="strict",
        )
        with (
            pytest.raises(RuntimeError, match="invalid adj_factor"),
            alfars.AlfarsLab.from_data_spec(stk_spec_strict, cutoff="2024-01-04") as lab_s,
        ):
            lab_s.set_data_range("2024-01-02", "2024-01-04")
            lab_s.factor.eval_raw("close")


def test_af035_tushare_cal_date_schema_bar_index_small_lookback_and_vectorized_joins():
    """Verify (exchange, cal_date, is_open) calendar parsing, exact bar_index_since_listing under small lookback_days,
    vectorized IntervalJoin/EventCountJoin/interp_curve, and two-tier ForeignAsset exact parity.
    """
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        hive_root = p / "stk_hive"
        all_dates = _business_dates(dt.date(2021, 1, 4), 260)
        syms = [f"60{i:04d}.SH" for i in range(40)]

        # Half listed from day 0 (>= 180d before warmup), half listed mid-way (< 180d)
        list_dates = [all_dates[0] if i % 2 == 0 else all_dates[150] for i in range(len(syms))]
        pl.DataFrame({"ts_code": syms, "list_date": list_dates}).write_parquet(
            p / "stock_basic.parquet"
        )

        # Multi-year Hive layout (odd stocks only start trading from their list_date at t=150)
        for t, d in enumerate(all_dates):
            part_dir = hive_root / f"trade_date={d}"
            part_dir.mkdir(parents=True, exist_ok=True)
            active_idx = [j for j in range(len(syms)) if j % 2 == 0 or t >= 150]
            pl.DataFrame(
                {
                    "ts_code": [syms[j] for j in active_idx],
                    "open": [10.0 + 0.1 * j for j in active_idx],
                    "high": [10.5 + 0.1 * j for j in active_idx],
                    "low": [9.5 + 0.1 * j for j in active_idx],
                    "close": [10.0 + 0.1 * j + 0.02 * t for j in active_idx],
                    "vwap": [10.0 + 0.1 * j + 0.02 * t for j in active_idx],
                    "volume": [1e5] * len(active_idx),
                    "amount": [(j + 1) * 1e6 + 1e3 * t for j in active_idx],
                }
            ).write_parquet(part_dir / "part-0.parquet")

        # Tushare-style trade_cal where column 0 is 'exchange', NOT 'trade_date'!
        pl.DataFrame(
            {
                "exchange": ["SSE"] * len(all_dates),
                "cal_date": [int(d) for d in all_dates],
                "is_open": [1] * len(all_dates),
                "pretrade_date": [int(all_dates[max(0, i - 1)]) for i in range(len(all_dates))],
            }
        ).write_parquet(p / "trade_cal.parquet")

        # ST interval on syms[0] during [all_dates[200], all_dates[230]] and open-ended on syms[2]
        pl.DataFrame(
            {
                "ts_code": [syms[0], syms[2]],
                "name": ["*ST测试", "ST案例"],
                "start_date": [all_dates[200], all_dates[210]],
                "end_date": [all_dates[230], None],
            }
        ).write_parquet(p / "namechange.parquet")

        # Suspension events on syms[1]
        pl.DataFrame(
            {
                "ts_code": [syms[1]] * 6,
                "trade_date": [all_dates[215 + k] for k in range(6)],
                "suspend_type": ["S"] * 6,
            }
        ).write_parquet(p / "suspend_d.parquet")

        # Yield curve for vectorized interp_curve
        pl.DataFrame(
            {
                "trade_date": all_dates[-50:],
                "y_1y": [2.0] * 50,
                "y_3y": [2.5] * 50,
                "y_5y": [3.0] * 50,
            }
        ).write_parquet(p / "yield.parquet")

        cb_dates = all_dates[-40:]
        cb_syms = [f"11{i:04d}.SH" for i in range(6)]
        cb_rows = []
        for idx, cb_s in enumerate(cb_syms):
            for t, d in enumerate(cb_dates):
                cb_rows.append(
                    {
                        "trade_date": d,
                        "ts_code": cb_s,
                        "stk_code": syms[idx],
                        "open": 100.0,
                        "high": 101.0,
                        "low": 99.0,
                        "close": 100.0 + 0.1 * t,
                        "vwap": 100.0,
                        "volume": 1e4,
                        "amount": 1e7,
                        "remain_years": 0.5 + 1.0 * idx,
                    }
                )
        pl.DataFrame(cb_rows).write_parquet(p / "cb.parquet")

        u_hard = alfars.UniverseSpec(
            name="stk_hard",
            expr="and(not(is_st), ge(stk_list_td_days, 180), le(susp_20d, 5), ge(close, 2.0))",
        )
        u_q85 = alfars.UniverseSpec(
            name="stk_q85",
            parent="stk_hard",
            expr="gt(cs_rank_pct(ts_median(amount, 20, 10)), 0.15)",
        )
        stk_spec = alfars.DataSpec(
            primary=alfars.TableSource(hive_root, key="ts_code", date_col="trade_date"),
            calendar=p / "trade_cal.parquet",
            joins=[
                alfars.StaticJoin(p / "stock_basic.parquet", on="ts_code", fields=["list_date"]),
                alfars.IntervalJoin(
                    p / "namechange.parquet",
                    by="ts_code",
                    start_date="start_date",
                    end_date="end_date",
                    predicate="contains_str(name, 'ST')",
                    alias="is_st",
                ),
                alfars.EventCountJoin(
                    p / "suspend_d.parquet",
                    by="ts_code",
                    date_col="trade_date",
                    predicate="eq_str(suspend_type, 'S')",
                    window_td=20,
                    alias="susp_20d",
                ),
            ],
            derived={"stk_list_td_days": "bar_index_since_listing()"},
            universes=[u_hard, u_q85],
        )

        def _make_cb(lb: int):
            return alfars.DataSpec(
                primary=alfars.TableSource(p / "cb.parquet", key="ts_code", date_col="trade_date"),
                calendar=p / "trade_cal.parquet",
                joins=[
                    alfars.DateAsofJoin(
                        p / "yield.parquet",
                        event_date="trade_date",
                        fields=["y_1y", "y_3y", "y_5y"],
                    )
                ],
                derived={
                    "rf": "div(interp_curve(remain_years, 1.0, y_1y, 3.0, y_3y, 5.0, y_5y, 2.5), 100.0)",
                },
                foreign_assets={
                    "underlying": alfars.ForeignAsset(
                        data=stk_spec,
                        foreign_key="stk_code",
                        target_key="ts_code",
                        lookback_days=lb,
                        project_fields={
                            "stk_age": "stk_list_td_days",
                            "stk_st": "is_st",
                            "stk_susp": "susp_20d",
                            "stk_max20": "ts_max(high, 20, 10)",
                            "stk_min20": "ts_min(low, 20, 10)",
                            "stk_med20": "ts_median(amount, 20, 10)",
                            "stk_skew20": "ts_skew(close, 20, 10)",
                        },
                        project_universes=["stk_hard", "stk_q85"],
                    )
                },
            )

        # Compare small lookback_days=25 (< 180!) against full-history lookback_days=260
        with (
            alfars.AlfarsLab.from_data_spec(
                _make_cb(25),
                cutoff=cb_dates[-1],
                warmup_start=cb_dates[0],
                data_range=(cb_dates[0], cb_dates[-1]),
            ) as lab_small,
            alfars.AlfarsLab.from_data_spec(
                _make_cb(260),
                cutoff=cb_dates[-1],
                warmup_start=cb_dates[0],
                data_range=(cb_dates[0], cb_dates[-1]),
            ) as lab_full,
        ):
            fields = {
                "stk_age": "stk_age",
                "stk_st": "stk_st",
                "stk_susp": "stk_susp",
                "stk_max20": "stk_max20",
                "stk_min20": "stk_min20",
                "stk_med20": "stk_med20",
                "stk_skew20": "stk_skew20",
                "u_hard": "underlying.in_universe('stk_hard')",
                "u_q85": "underlying.in_universe('stk_q85')",
                "rf": "rf",
            }
            r_small = lab_small.factor.eval_many_raw(fields)
            r_full = lab_full.factor.eval_many_raw(fields)
            assert r_small["failed"] == 0, r_small["failures"]
            assert r_full["failed"] == 0, r_full["failures"]

            # Pre-warmup listing age must match EXACTLY even with lookback_days=25 < 180!
            np.testing.assert_array_equal(r_small["values"]["stk_age"], r_full["values"]["stk_age"])
            i_even = r_small["codes"].index("110000.SH")
            i_odd = r_small["codes"].index("110001.SH")
            assert float(np.min(r_small["values"]["stk_age"][:, i_even])) == 221.0
            assert float(np.min(r_small["values"]["stk_age"][:, i_odd])) == 71.0
            # IntervalJoin (ST), EventCountJoin (susp_20d), rolling ops, and cascading universes match exactly!
            for k in fields:
                np.testing.assert_allclose(
                    r_small["values"][k],
                    r_full["values"][k],
                    rtol=1e-12,
                    atol=1e-12,
                    equal_nan=True,
                    err_msg=f"mismatch on {k}",
                )
            # Verify vectorized interp_curve exact values: remain_years = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
            # Clamped to [1.0, 5.0] -> [2.0, 2.125, 2.375, 2.625, 2.875, 3.0] / 100
            expected_rf = [0.02, 0.02125, 0.02375, 0.02625, 0.02875, 0.03]
            for idx, exp_val in enumerate(expected_rf):
                col_i = r_small["codes"].index(f"11{idx:04d}.SH")
                assert r_small["values"]["rf"][0, col_i] == pytest.approx(exp_val, abs=1e-15)
