"""Regression & contract tests for AF-026..AF-030 (research ergonomics 0.6 batch).

Uses explicitly labeled synthetic mathematical fixtures to verify API contracts,
truncation invariance, PIT lookahead enforcement, and native Rust SVG rendering.
"""

from __future__ import annotations

import datetime as dt
import sys
from collections.abc import Mapping
from types import MappingProxyType

import numpy as np
import pandas as pd
import polars as pl
import pytest

import alfars


def _make_panel_df(n_days: int = 25, n_syms: int = 4, *, seed: int = 7) -> pl.DataFrame:
    dates: list[str] = []
    cur = dt.date(2024, 1, 2)
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur.strftime("%Y%m%d"))
        cur += dt.timedelta(days=1)
    rng = np.random.default_rng(seed)
    syms = [f"1100{i:02d}.SH" if i % 2 == 0 else f"1230{i:02d}.SZ" for i in range(1, n_syms + 1)]
    boards = ["600", "600", "300", "000"]
    rows = []
    for t, d in enumerate(dates):
        for j, s in enumerate(syms):
            px = 100.0 + j * 2.0 + 0.08 * t + float(rng.normal(0.0, 0.25))
            rows.append(
                {
                    "trade_date": d,
                    "ts_code": s,
                    "cb_open": px - 0.1,
                    "cb_high": px + 0.6,
                    "cb_low": px - 0.6,
                    "cb_close": px,
                    "vwap": px + 0.05,
                    "cb_volume": 1000.0 + 50.0 * j,
                    "cb_amount": 1_000_000.0 + 50_000.0 * j,
                    "is_active": bool(j < n_syms - 1 or t % 3 != 0),
                    "board_str": boards[j % len(boards)],
                }
            )
    return pl.DataFrame(rows)


def test_af026_default_mask_typed_columns_aliases_attach_and_expr_adv(tmp_path):
    df = _make_panel_df(n_days=22, n_syms=4)
    # Add Categorical column to verify row-local string hash (NOT dictionary encounter ID)
    df = df.with_columns(pl.col("board_str").cast(pl.Categorical).alias("board_cat"))
    aliases = {
        "cb_open": "open",
        "cb_high": "high",
        "cb_low": "low",
        "cb_close": "close",
        "cb_volume": "volume",
        "cb_amount": "amount",
    }
    sidecar = df.select(
        "trade_date",
        "ts_code",
        pl.lit(True).alias("extra_flag"),
        (pl.col("cb_close") * 0.01).alias("extra_score"),
    )
    sidecar_pq = tmp_path / "sidecar.parquet"
    sidecar.write_parquet(sidecar_pq)

    with alfars.AlfarsLab.from_dataframe(
        df,
        aliases=aliases,
        allow_custom_fields=True,
    ) as lab:
        dates = sorted(df["trade_date"].unique().to_list())
        lab.set_cutoff(dates[-1])
        lab.set_data_range(dates[0], dates[-1])

        # Boolean column & string/categorical columns work natively
        bool_f = lab.factor.eval("is_active")
        assert np.nanmax(bool_f.values) == 1.0
        assert np.nanmin(bool_f.values) == 0.0

        # Sidecar attach preserves cutoff & data_range
        attached = lab.data.attach(sidecar_pq, on=("ts_code", "trade_date"))
        assert set(attached) == {"extra_flag", "extra_score"}
        ef = lab.factor.eval("extra_score")
        assert np.isfinite(ef.values[1:]).all()

        # Default session mask via universe.from_field(..., set_default=True)
        lab.universe.from_field("is_active", set_default=True)
        assert lab.default_mask == "is_active"
        sig_masked = lab.factor.eval("neg(close)")
        sig_optout = lab.factor.eval("neg(close)", mask=None)
        assert np.isnan(sig_masked.values).sum() > np.isnan(sig_optout.values).sum()

        # String & Categorical group columns in optimizer + Expr DSL adv_field in backtest
        opt_str = lab.opt.optimize(
            sig_masked,
            solver="kkt",
            group="board_str",
            max_group_weight=0.6,
            max_weight=0.5,
        )
        opt_cat = lab.opt.optimize(
            sig_masked,
            solver="kkt",
            group="board_cat",
            max_group_weight=0.6,
            max_weight=0.5,
        )
        np.testing.assert_allclose(opt_str.values, opt_cat.values, atol=0.0, rtol=0.0)

        bt = lab.backtest(
            sig_masked,
            optimizer=alfars.BookSpec(
                solver="kkt",
                group="board_str",
                max_group_weight=0.6,
                max_weight=0.5,
            ),
            sizing="nav",
            booksize=5e5,
            slippage_model="sqrt_impact",
            impact_bps=15.0,
            adv_field="ts_mean(amount, 5)",
        )
        assert len(bt["nav"]) == len(dates)
        assert np.isfinite(bt["nav"]).all()


def test_af026_categorical_hash_is_truncation_invariant():
    """Introducing new categories in future rows must never alter historical group IDs."""
    df_full = _make_panel_df(n_days=20, n_syms=4)
    dates = sorted(df_full["trade_date"].unique().to_list())
    # Inject a new category string only after date[12]
    df_full = df_full.with_columns(
        pl.when(pl.col("trade_date") > dates[12])
        .then(pl.lit("NEW_FUTURE_BOARD"))
        .otherwise(pl.col("board_str"))
        .cast(pl.Categorical)
        .alias("board_cat")
    )
    df_trunc = df_full.filter(pl.col("trade_date") <= dates[12])
    aliases = {
        "cb_open": "open",
        "cb_high": "high",
        "cb_low": "low",
        "cb_close": "close",
        "cb_volume": "volume",
        "cb_amount": "amount",
    }

    with alfars.AlfarsLab.from_dataframe(df_full, aliases=aliases) as lab_f:
        lab_f.set_cutoff(dates[-1])
        lab_f.set_data_range(dates[0], dates[-1])
        f_full = lab_f.factor.eval("board_cat")

    with alfars.AlfarsLab.from_dataframe(df_trunc, aliases=aliases) as lab_t:
        lab_t.set_cutoff(dates[12])
        lab_t.set_data_range(dates[0], dates[12])
        f_trunc = lab_t.factor.eval("board_cat")

    np.testing.assert_array_equal(f_full.values[: len(f_trunc.date_strs)], f_trunc.values)


def test_af027_quantile_report_collection_scoreboard():
    df = _make_panel_df(n_days=25, n_syms=4)
    aliases = {
        "cb_open": "open",
        "cb_high": "high",
        "cb_low": "low",
        "cb_close": "close",
        "cb_volume": "volume",
        "cb_amount": "amount",
    }
    dates = sorted(df["trade_date"].unique().to_list())
    with alfars.AlfarsLab.from_dataframe(df, aliases=aliases) as lab:
        lab.set_cutoff(dates[-1])
        lab.set_data_range(dates[0], dates[-1])
        fs = lab.factor.eval_many({"f1": "neg(close)", "f2": "ts_mean(close, 3)"})["factors"]
        qr = lab.backtest_quantiles_many(
            fs,
            groups=2,
            ic_horizons=[1, 5],
            oos_start=dates[12],
            return_series=True,
        )
        assert isinstance(qr, alfars.QuantileReportCollection)
        assert isinstance(qr, Mapping)
        assert not isinstance(qr, dict)
        tbl = qr.summary_table(sort_by="ann_icir")
        assert isinstance(tbl, pd.DataFrame)
        assert len(tbl) == 2
        assert {
            "factor",
            "mean_ic",
            "ann_icir",
            "hac_t",
            "win_rate",
            "is_ic",
            "oos_ic",
            "ic_h1",
            "ic_h5",
            "ls_ann_ret",
            "ls_sharpe",
            "ls_mdd",
            "mono",
            "rank_autocorr",
        }.issubset(tbl.columns)

        pl_tbl = qr.to_polars(sort_by="ann_icir", by_abs=True)
        assert isinstance(pl_tbl, pl.DataFrame) and pl_tbl.height == 2

        top_rep = qr.top(1)
        assert isinstance(top_rep, alfars.QuantileReport)
        sheet = top_rep.plot(invert="causal")
        assert "<svg" in sheet.svg

        top2 = qr.top(2)
        assert isinstance(top2, alfars.QuantileReportCollection) and len(top2) == 2
        assert "<table" in qr._repr_html_()


def test_af028_execution_spec_window_slice_benchmark_backtest_many_and_plot(tmp_path):
    df = _make_panel_df(n_days=25, n_syms=4)
    aliases = {
        "cb_open": "open",
        "cb_high": "high",
        "cb_low": "low",
        "cb_close": "close",
        "cb_volume": "volume",
        "cb_amount": "amount",
    }
    dates = sorted(df["trade_date"].unique().to_list())
    win = (dates[8], dates[-1])

    with alfars.AlfarsLab.from_dataframe(df, aliases=aliases) as lab:
        lab.set_cutoff(dates[-1])
        lab.set_data_range(dates[0], dates[-1])
        lab.universe.from_field("is_active", set_default=True)

        f1 = lab.factor.eval("neg(close)")
        f2 = lab.factor.eval("ts_mean(close, 3)")
        ex = alfars.ExecutionSpec(
            sizing="nav",
            fee_schedule="cn_cb_pit",
            slippage=9e-4,
            limit_rule="cn_cb_pit",
            allow_cash=True,
        )
        ex2 = ex.replace(booksize=500_000.0, lot_size=10)
        assert ex2.booksize == 500_000.0 and ex2.lot_size == 10
        assert alfars.ExecutionSpec.from_dict(ex2.to_dict()) == ex2

        # Window honored on signal path
        bt = lab.backtest(f1, top_k=2, exec=ex, window=win)
        assert isinstance(bt, alfars.BacktestResult)
        assert bt["dates"][0] >= f"{dates[8][:4]}-{dates[8][4:6]}-{dates[8][6:8]}"
        assert "avg_daily_turnover_1way" in bt["summary"]
        assert "avg_daily_turnover_2way" in bt["summary"]

        # LookaheadError when window end exceeds cutoff
        with pytest.raises(alfars.LookaheadError):
            lab.backtest(f1, top_k=2, exec=ex, window=(dates[8], "2099-12-31"))

        # Slice re-normalizes NAV to 1.0 and recomputes KPIs
        sub = bt.slice(dates[14])
        assert abs(sub["nav"][0] - 1.0) < 1e-12
        assert "sharpe" in sub["summary"]
        assert isinstance(sub.nav_series(), pd.Series)
        assert isinstance(sub.drawdown_series(), pd.Series)
        assert isinstance(sub.to_polars(), pl.DataFrame)

        # Window honored on OptResult path
        opt = lab.opt.optimize(f1, solver="kkt", max_weight=0.5)
        bt_opt = lab.backtest(opt, exec=ex, window=win)
        assert bt_opt["dates"][0] >= f"{dates[8][:4]}-{dates[8][4:6]}-{dates[8][6:8]}"

        # Benchmark + backtest_many + native Rust SVG/HTML comparison plot
        bm = lab.benchmark(window=win)
        cmp = lab.backtest_many(
            {
                "f1": f1,
                "f2": f2,
                "opt_kkt": opt,
                "closed": (f1, alfars.BookSpec(solver="kkt", max_weight=0.5)),
            },
            top_k=2,
            exec=ex,
            window=win,
            benchmark=bm,
        )
        assert isinstance(cmp, alfars.BacktestComparison)
        tbl = cmp.summary_table()
        assert len(tbl) == 5  # 4 strategies + Benchmark
        assert {"strategy", "sharpe", "excess_ann_return", "info_ratio"}.issubset(tbl.columns)

        svg_path = tmp_path / "cmp.svg"
        sheet = cmp.plot(title="AF-028 Comparison", interactive=True, save=svg_path)
        assert "<svg" in sheet.svg
        assert sheet.html is not None and "<script>" in sheet.html
        assert svg_path.read_text(encoding="utf-8").startswith("<svg")


def test_af029_symbol_keyed_initial_weights_and_opt_result_helpers():
    df = _make_panel_df(n_days=22, n_syms=4)
    aliases = {
        "cb_open": "open",
        "cb_high": "high",
        "cb_low": "low",
        "cb_close": "close",
        "cb_volume": "volume",
        "cb_amount": "amount",
    }
    dates = sorted(df["trade_date"].unique().to_list())
    with alfars.AlfarsLab.from_dataframe(df, aliases=aliases) as lab:
        lab.set_cutoff(dates[-1])
        lab.set_data_range(dates[0], dates[-1])
        f = lab.factor.eval("neg(close)")
        opt = lab.opt.optimize(f, solver="kkt", max_weight=0.5, turnover_l1=0.2)

        prev_map = opt.weights_at(dates[-2])
        assert isinstance(prev_map, dict) and len(prev_map) > 0
        # Symbol-keyed dict initial_weights matches positional array bit-for-bit
        live_map = lab.opt.optimize(
            f,
            at=dates[-1],
            initial_weights=prev_map,
            solver="kkt",
            max_weight=0.5,
            turnover_l1=0.2,
        )
        live_arr = lab.opt.optimize(
            f,
            at=dates[-1],
            initial_weights=opt.values[-2],
            solver="kkt",
            max_weight=0.5,
            turnover_l1=0.2,
        )
        np.testing.assert_allclose(live_map.values, live_arr.values, atol=1e-12)

        # pandas.Series initial_weights supported too
        live_ser = lab.opt.optimize(
            f,
            at=dates[-1],
            initial_weights=pd.Series(prev_map),
            solver="kkt",
            max_weight=0.5,
            turnover_l1=0.2,
        )
        np.testing.assert_allclose(live_ser.values, live_arr.values, atol=1e-12)

        # Unknown non-zero symbol raises ValueError by default, ignored under policy="ignore"
        bad_init = {**prev_map, "999999.SH": 0.15}
        with pytest.raises(ValueError, match="999999.SH"):
            lab.opt.optimize(f, at=dates[-1], initial_weights=bad_init, solver="kkt", max_weight=0.5)
        ignored = lab.opt.optimize(
            f,
            at=dates[-1],
            initial_weights=bad_init,
            unknown_initial_policy="ignore",
            solver="kkt",
            max_weight=0.5,
            turnover_l1=0.2,
        )
        np.testing.assert_allclose(ignored.values, live_map.values, atol=1e-12)

        # top_holdings() and trades_from()
        top = live_map.top_holdings(2)
        assert isinstance(top, pl.DataFrame) and top.height <= 2
        assert {"date", "symbol", "weight"}.issubset(top.columns)

        trades = live_map.trades_from(prev_map, min_delta=0.0)
        assert isinstance(trades, pl.DataFrame)
        assert {"date", "symbol", "prev_weight", "target_weight", "delta_weight", "side"}.issubset(
            trades.columns
        )
        trades_from_opt = live_map.trades_from(opt, min_delta=0.0)
        assert trades_from_opt.height == trades.height


def test_af030_declarative_pipeline_and_physical_truncation_audit():
    dates: list[str] = []
    cur = dt.date(2023, 1, 2)
    while len(dates) < 90:
        if cur.weekday() < 5:
            dates.append(cur.strftime("%Y%m%d"))
        cur += dt.timedelta(days=1)
    rng = np.random.default_rng(7)
    syms = [f"1100{i:02d}.SH" for i in range(1, 16)]
    rows = []
    for j, s in enumerate(syms):
        for t, d in enumerate(dates):
            # Last 2 symbols list only after date[70] -> tests future-listed symbol invariance!
            if j >= 13 and t <= 70:
                continue
            rows.append(
                {
                    "trade_date": d,
                    "ts_code": s,
                    "open": 100.0 + j,
                    "high": 101.0 + j,
                    "low": 99.0 + j,
                    "close": 100.0 + j + 0.05 * t + float(rng.normal(0.0, 0.3)),
                    "vwap": 100.0 + j + 0.05 * t,
                    "volume": 1e4,
                    "amount": 1e6,
                    "u_mask": True,
                }
            )

    with alfars.AlfarsLab.from_dataframe(pl.DataFrame(rows), allow_custom_fields=True) as lab:
        lab.set_cutoff(dates[-1])
        lab.set_data_range(dates[0], dates[-1])
        pipe = alfars.Pipeline(
            mask="u_mask",
            factors={
                "f1": "neg(close)",
                "f2": "ts_mean(close, 5)",
                "f3": "ts_std(close, 10)",
            },
            models={
                "ridge": alfars.LinearSpec(
                    model="ridge_cv",
                    label="cs_rank_gauss(fwd_ret(vwap, 5))",
                    cadence_days=15,
                    feature_transform="cs_rank",
                    post_zscore=True,
                ),
                "ols": alfars.LinearSpec(
                    model="ols",
                    label="cs_rank_gauss(fwd_ret(vwap, 5))",
                    cadence_days=15,
                    feature_transform="cs_rank",
                    post_zscore=True,
                ),
            },
            blend=alfars.BlendSpec(method="zscore_average", weights={"ridge": 0.6, "ols": 0.4}),
            optimizer=alfars.BookSpec(
                solver="kkt",
                mask="u_mask",
                gamma=10.0,
                turnover_l1=0.3,
                max_weight=0.2,
            ),
            execution=alfars.ExecutionSpec(sizing="nav", allow_cash=True, fee=0.0005),
        )
        # Canonical JSON round-trip
        json_text = pipe.to_json()
        pipe2 = alfars.Pipeline.from_json(json_text)
        assert pipe2.to_json() == json_text
        assert pipe2.fingerprint == pipe.fingerprint

        run = lab.run_pipeline(
            pipe,
            fit_window=(dates[0], dates[45]),
            inference_window=(dates[46], dates[-1]),
        )
        assert isinstance(run, alfars.PipelineRun)
        assert len(run.factors) == 3 and "ridge" in run.models
        assert run.opt is not None and run.backtest is not None

        audit = lab.audit_truncation(
            pipe,
            trunc_dates=[dates[65], dates[78]],
            fit_window=(dates[0], dates[45]),
            inference_window=(dates[46], dates[-1]),
            tol=0.0,
        )
        assert isinstance(audit, alfars.TruncationAuditReport)
        assert audit.passed
        assert audit.max_abs_diff == 0.0
        assert len(audit.per_date) == 2
        assert audit.per_date[0]["n_symbols"] == 13  # Future symbols absent at dates[65]
        assert audit.per_date[1]["n_symbols"] == 15
        assert audit.to_polars().height == 2
        assert "PASSED" in audit._repr_html_()


def _assert_readonly_mapping_contract(obj: Mapping, *, expected_nonempty: bool = True) -> None:
    """Verify full read-only `collections.abc.Mapping` protocol on a native report object."""
    assert isinstance(obj, Mapping)
    assert not isinstance(obj, dict)

    as_dict = obj.to_dict()
    assert type(as_dict) is dict
    assert dict(obj) == as_dict
    assert {**obj} == as_dict
    assert len(obj) == len(as_dict)
    assert bool(obj) is (len(as_dict) > 0)
    if expected_nonempty:
        assert len(obj) > 0
        assert bool(obj) is True

    assert list(obj) == list(as_dict.keys())
    assert list(obj.keys()) == list(as_dict.keys())
    assert list(obj.values()) == list(as_dict.values())
    assert list(obj.items()) == list(as_dict.items())

    # View set-operations on dict_keys view
    assert (obj.keys() & set(as_dict.keys())) == set(as_dict.keys())

    # Lookup, containment, get(k), get(missing, sentinel), KeyError, unhashable TypeError
    sentinel = object()
    for k, v in as_dict.items():
        assert k in obj
        got = obj[k]
        assert got is v or got == v
        got_def = obj.get(k, sentinel)
        assert got_def is v or got_def == v
    assert "__missing_adr023_key__" not in obj
    assert obj.get("__missing_adr023_key__") is None
    assert obj.get("__missing_adr023_key__", sentinel) is sentinel
    with pytest.raises(KeyError) as exc_info:
        _ = obj["__missing_adr023_key__"]
    assert exc_info.value.args == ("__missing_adr023_key__",)
    with pytest.raises(TypeError):
        _ = [] in obj
    with pytest.raises(TypeError):
        _ = obj[[]]  # type: ignore[index]

    # Equality / inequality with self, plain dict, MappingProxyType, different dict, non-Mapping
    same = obj
    assert (obj == same) is True
    assert (obj != same) is False
    assert (obj == as_dict) is True
    assert (as_dict == obj) is True
    assert (obj == MappingProxyType(as_dict)) is True
    assert (MappingProxyType(as_dict) == obj) is True
    assert (obj != as_dict) is False
    assert (obj != {"__different_key__": 123}) is True
    assert (obj != 42) is True
    assert (obj == 42) is False
    with pytest.raises(TypeError):
        _ = obj < as_dict  # type: ignore[operator]

    # Read-only enforcement & shallow copy isolation
    with pytest.raises(TypeError):
        obj["__mut__"] = 1  # type: ignore[index]
    with pytest.raises(TypeError):
        del obj[next(iter(as_dict))]  # type: ignore[attr-defined]
    as_dict["__copy_only__"] = 999
    assert "__copy_only__" not in obj


def test_adr023_abi3_extension_and_six_readonly_mapping_reports(tmp_path):
    """ADR-023 Stage 1: verify `abi3-py311` binary extension & read-only Mapping contract on all 6 report classes."""
    import alfars._core as core

    ext_file = core.__file__
    assert ext_file is not None
    if sys.platform == "win32":
        assert ext_file.endswith(".pyd"), f"unexpected Windows extension path: {ext_file}"
    else:
        assert ext_file.endswith(".abi3.so"), f"expected abi3-py311 .abi3.so, got: {ext_file}"

    # Direct constructor round-trips for the 4 constructible report classes
    empty_qr = alfars.QuantileReport()
    assert isinstance(empty_qr, Mapping) and not isinstance(empty_qr, dict)
    assert len(empty_qr) == 0 and not bool(empty_qr) and empty_qr == {}
    qr_direct = alfars.QuantileReport({"execution": "vwap", "alpha": 1.5}, oos_start="2024-01-15")
    assert alfars.QuantileReport(qr_direct) == qr_direct
    _assert_readonly_mapping_contract(qr_direct)

    empty_qrc = alfars.QuantileReportCollection()
    assert isinstance(empty_qrc, Mapping) and len(empty_qrc) == 0 and not bool(empty_qrc)
    qrc_direct = alfars.QuantileReportCollection({"f1": qr_direct})
    assert alfars.QuantileReportCollection(qrc_direct) == qrc_direct
    _assert_readonly_mapping_contract(qrc_direct)

    empty_bt = alfars.BacktestResult()
    assert isinstance(empty_bt, Mapping) and len(empty_bt) == 0 and not bool(empty_bt)
    bt_direct = alfars.BacktestResult({"dates": ["2024-01-02"], "nav": [1.0]}, name="demo")
    assert alfars.BacktestResult(bt_direct) == bt_direct
    _assert_readonly_mapping_contract(bt_direct)

    empty_cmp = alfars.BacktestComparison()
    assert isinstance(empty_cmp, Mapping) and len(empty_cmp) == 0 and not bool(empty_cmp)
    cmp_direct = alfars.BacktestComparison({"s1": bt_direct})
    _assert_readonly_mapping_contract(cmp_direct)

    # End-to-end live synthetic fixture covering all 6 report types (including both ledger reports)
    df = _make_panel_df(n_days=22, n_syms=4)
    aliases = {
        "cb_open": "open",
        "cb_high": "high",
        "cb_low": "low",
        "cb_close": "close",
        "cb_volume": "volume",
        "cb_amount": "amount",
    }
    dates = sorted(df["trade_date"].unique().to_list())
    with alfars.AlfarsLab.from_dataframe(df, aliases=aliases) as lab:
        lab.set_cutoff(dates[-1])
        lab.set_data_range(dates[0], dates[-1])
        lab.configure_trial_ledger(
            alfars.TrialLedgerConfig(tmp_path / "ledger", mode="record", asset_class="test_adr023")
        )

        fs = lab.factor.eval_many({"f1": "neg(close)", "f2": "ts_mean(close, 3)"})["factors"]
        qrc = lab.backtest_quantiles_many(fs, groups=2, return_series=True)
        qr = qrc["f1"]
        bt = lab.backtest(fs["f1"], top_k=2)
        cmp = lab.backtest_many({"f1": fs["f1"], "f2": fs["f2"]}, top_k=2)
        fl = lab.query_factor_ledger()
        sl = lab.query_strategy_ledger()

        assert isinstance(qr, alfars.QuantileReport)
        assert isinstance(qrc, alfars.QuantileReportCollection)
        assert isinstance(bt, alfars.BacktestResult)
        assert isinstance(cmp, alfars.BacktestComparison)
        assert isinstance(fl, alfars.FactorLedgerReport)
        assert isinstance(sl, alfars.StrategyLedgerReport)

        for report in (qr, qrc, bt, cmp, fl, sl):
            _assert_readonly_mapping_contract(report)

