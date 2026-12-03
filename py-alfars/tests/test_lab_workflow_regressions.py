"""Regression & contract tests for AF-009..AF-014 (single-factor eval v1 batch)."""

from __future__ import annotations

import math
import tempfile
import uuid
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import alfars


def _write_panel_toml(
    tmp: Path,
    rows: list[dict[str, object]],
    dates: list[str],
    symbols: list[str],
    ds_name: str,
    cols: list[str],
    *,
    include_market_inputs: bool = True,
) -> Path:
    pq = tmp / f"{ds_name}.parquet"
    cal = tmp / f"{ds_name}_cal.parquet"
    pl.DataFrame(rows).write_parquet(pq)
    pl.DataFrame({"trade_date": dates}).write_parquet(cal)
    ren = "\n".join(
        f'"{k}" = "{v}"'
        for k, v in [("ts_code", "symbol"), ("trade_date", "trade_date")] + [(c, c) for c in cols]
    )
    syms = ", ".join(f'"{s}"' for s in symbols)
    mi = (
        f'[[data.market_inputs]]\nmarket = "CN"\nfrequency = "1d"\ndataset = "{ds_name}"\n'
        if include_market_inputs
        else ""
    )
    cfg = tmp / f"{ds_name}.toml"
    cfg.write_text(
        f'version = 1\n'
        f'[env]\nscope = "research"\n'
        f'[instrument]\nsymbols = [{syms}]\n'
        f'[data]\ncalendar_source = "cal"\n'
        f'[data.routes]\n"1d" = "{ds_name}"\n'
        f'{mi}'
        f'[[data.sources]]\nname = "cal"\nkind = "parquet"\ntransport = "FileScan"\n'
        f'[data.sources.params]\nroot = "{cal.as_posix()}"\nlayout = "calendar_file"\n'
        f'[[data.sources]]\nname = "src"\nkind = "parquet"\ntransport = "FileScan"\n'
        f'[data.sources.params]\nroot = "{pq.as_posix()}"\nlayout = "1d_panel"\nallow_custom_fields = "true"\n'
        f'[data.sources.rename]\n{ren}\n'
        f'[[data.datasets]]\nname = "{ds_name}"\nsource = "src"\nfrequency = "1d"\npartition_keys = []\n',
        encoding="utf-8",
    )
    return cfg


def test_af009_backtest_stale_disk_cache_poisoning() -> None:
    dates = ["20240102", "20240103", "20240104", "20240105"]
    ds = f"verify_af009_{uuid.uuid4().hex[:8]}"
    cols = ["open", "high", "low", "close", "volume", "amount", "vwap", "adj_factor", "sig"]
    syms = ["110001.SH", "110002.SH"]

    r1 = [
        {
            "ts_code": "110001.SH",
            "trade_date": d,
            "open": 100.0,
            "high": c,
            "low": 99.0,
            "close": c,
            "volume": 1000.0,
            "amount": v * 1000.0,
            "vwap": v,
            "adj_factor": 1.0,
            "sig": 2.0,
        }
        for d, c, v in zip(dates, [100.0, 105.0, 105.0, 110.0], [100.0, 102.0, 105.0, 108.0], strict=True)
    ] + [
        {
            "ts_code": "110002.SH",
            "trade_date": d,
            "open": 50.0,
            "high": 50.0,
            "low": 50.0,
            "close": 50.0,
            "volume": 1000.0,
            "amount": 50000.0,
            "vwap": 50.0,
            "adj_factor": 1.0,
            "sig": 1.0,
        }
        for d in dates
    ]
    r2 = [
        {
            "ts_code": "110001.SH",
            "trade_date": d,
            "open": 98.0,
            "high": 100.0,
            "low": 97.0,
            "close": 100.0,
            "volume": 1000.0,
            "amount": 98000.0,
            "vwap": 98.0,
            "adj_factor": 1.0,
            "sig": 2.0,
        }
        for d in dates
    ] + [
        {
            "ts_code": "110002.SH",
            "trade_date": d,
            "open": 50.0,
            "high": 50.0,
            "low": 50.0,
            "close": 50.0,
            "volume": 1000.0,
            "amount": 50000.0,
            "vwap": 50.0,
            "adj_factor": 1.0,
            "sig": 1.0,
        }
        for d in dates
    ]

    with tempfile.TemporaryDirectory() as shared_cache:
        # 1) Distinct directories with same dataset name, BOTH default cache_dir=None and explicit shared cache_dir
        for cache_arg in (None, shared_cache):
            with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
                cfg1 = _write_panel_toml(Path(t1), r1, dates, syms, ds, cols)
                cfg2 = _write_panel_toml(Path(t2), r2, dates, syms, ds, cols)
                with alfars.AlfarsLab.from_config(cfg1) as lab1:
                    lab1.set_data_range("2024-01-02", "2024-01-05")
                    lab1.set_cutoff("2024-01-05")
                    bt1 = lab1.backtest(
                        lab1.factor.eval("sig"),
                        top_k=1,
                        execution="vwap",
                        fee=0.0,
                        tradable=False,
                        cache_dir=cache_arg,
                    )
                with alfars.AlfarsLab.from_config(cfg2) as lab2:
                    lab2.set_data_range("2024-01-02", "2024-01-05")
                    lab2.set_cutoff("2024-01-05")
                    bt2 = lab2.backtest(
                        lab2.factor.eval("sig"),
                        top_k=1,
                        execution="vwap",
                        fee=0.0,
                        tradable=False,
                        cache_dir=cache_arg,
                    )
                assert not bt2["cache_hit"]
                np.testing.assert_allclose(bt2["returns"], [0.0, 100.0 / 98.0 - 1.0, 0.0, 0.0], atol=1e-12)
                assert not np.allclose(bt1["returns"], bt2["returns"])

        # 2) In-place Parquet modification at identical path invalidates explicit shared cache_dir
        with tempfile.TemporaryDirectory() as t_inplace:
            p = Path(t_inplace)
            cfg = _write_panel_toml(p, r1, dates, syms, ds, cols)
            with alfars.AlfarsLab.from_config(cfg) as lab:
                lab.set_data_range("2024-01-02", "2024-01-05")
                lab.set_cutoff("2024-01-05")
                bt_before = lab.backtest(
                    lab.factor.eval("sig"),
                    top_k=1,
                    execution="vwap",
                    fee=0.0,
                    tradable=False,
                    cache_dir=shared_cache,
                )
            # Overwrite parquet file in place with modified vwap/close
            pl.DataFrame(r2).write_parquet(p / f"{ds}.parquet")
            with alfars.AlfarsLab.from_config(cfg) as lab:
                lab.set_data_range("2024-01-02", "2024-01-05")
                lab.set_cutoff("2024-01-05")
                bt_after = lab.backtest(
                    lab.factor.eval("sig"),
                    top_k=1,
                    execution="vwap",
                    fee=0.0,
                    tradable=False,
                    cache_dir=shared_cache,
                )
            assert not bt_after["cache_hit"]
            assert not np.allclose(bt_before["returns"], bt_after["returns"])
            np.testing.assert_allclose(bt_after["returns"], [0.0, 100.0 / 98.0 - 1.0, 0.0, 0.0], atol=1e-12)


def test_af010_quantile_ann_icir_horizon_scaling_and_hac() -> None:
    rng = np.random.default_rng(42)
    dates = [f"2024{(i // 20) + 1:02d}{(i % 20) + 1:02d}" for i in range(60)]
    sig = np.linspace(-1.0, 1.0, 15)
    px = np.full(15, 100.0)
    rows = []
    for d in dates:
        px = px * np.exp(0.001 * sig + rng.normal(0, 0.02, 15))
        for i in range(15):
            rows.append(
                {
                    "ts_code": f"1100{i:02d}.SH",
                    "trade_date": d,
                    "open": float(px[i]),
                    "high": float(px[i] * 1.01),
                    "low": float(px[i] * 0.99),
                    "close": float(px[i]),
                    "volume": 1000.0,
                    "amount": float(px[i] * 1000.0),
                    "vwap": float(px[i]),
                    "sig": float(sig[i]),
                }
            )
    with alfars.AlfarsLab.from_dataframe(pl.DataFrame(rows)) as lab:
        lab.set_data_range(dates[0], dates[-1])
        lab.set_cutoff(dates[-1])
        f = lab.factor.eval("sig")
        for h in (1, 5, 10):
            rep = lab.backtest_quantiles(
                f,
                groups=5,
                rebalance_every=h,
                ic_horizon=h,
                execution="vwap",
                fee=0.0,
                tradable=False,
                oos_start=dates[30],
                include_reverse_ls=True,
                return_series=True,
            )
            ic = rep["rank_ic_vwap"]
            assert ic["scored_days"] > 10
            expected = (ic["mean_rank_ic"] / ic["std_rank_ic"]) * math.sqrt(252.0 / h)
            assert abs(ic["ann_icir"] - expected) < 1e-12
            expected_t = ic["mean_rank_ic"] / (ic["std_rank_ic"] / math.sqrt(ic["scored_days"]))
            assert abs(ic["t_stat"] - expected_t) < 1e-12
            if h == 1:
                assert abs(ic["t_stat_hac"] - ic["t_stat"]) < 1e-12
            else:
                assert math.isfinite(ic["t_stat_hac"])
                # Causal daily_icir_vwap is horizon-normalized via ann_icir / sqrt(252)
                cs = rep["causal_summary"]
                assert abs(cs["is_daily_icir_vwap"] - cs["is_ann_icir_vwap"] / math.sqrt(252.0)) < 1e-12


def test_af011_quantile_ls_honors_sparse_rebalance() -> None:
    rng = np.random.default_rng(7)
    dts = [f"202401{d:02d}" for d in range(2, 22)]
    rows = []
    px = np.full(10, 100.0)
    for d in dts:
        px = px * np.exp(rng.normal(0.0, 0.03, size=10))
        for i in range(10):
            rows.append(
                {
                    "ts_code": f"1100{i:02d}.SH",
                    "trade_date": d,
                    "open": float(px[i]),
                    "high": float(px[i] * 1.01),
                    "low": float(px[i] * 0.99),
                    "close": float(px[i]),
                    "volume": 1000.0,
                    "amount": float(px[i] * 1000.0),
                    "vwap": float(px[i]),
                    "sig": float(i + 0.1 * rng.normal()),
                }
            )
    with alfars.AlfarsLab.from_dataframe(pl.DataFrame(rows)) as lab:
        lab.set_data_range(dts[0], dts[-1])
        lab.set_cutoff(dts[-1])
        f = lab.factor.eval("sig")
        r_d = lab.backtest_quantiles(
            f,
            groups=5,
            rebalance_every=1,
            execution="close",
            fee=0.001,
            tradable=False,
            include_reverse_ls=True,
        )
        r_s = lab.backtest_quantiles(
            f,
            groups=5,
            rebalance_every=5,
            execution="close",
            fee=0.001,
            tradable=False,
            include_reverse_ls=True,
        )
        assert r_s["deciles"]["Q5"]["avg_daily_turnover"] < r_d["deciles"]["Q5"]["avg_daily_turnover"]
        assert (
            r_s["top_minus_bottom_net"]["avg_daily_turnover"]
            < r_d["top_minus_bottom_net"]["avg_daily_turnover"]
        )
        assert (
            r_s["bottom_minus_top_net"]["avg_daily_turnover"]
            < r_d["bottom_minus_top_net"]["avg_daily_turnover"]
        )
        assert r_s["top_minus_bottom_net"]["total_return"] != r_d["top_minus_bottom_net"]["total_return"]


def test_af012_parquet_dataframe_lab_backtest_and_tradable() -> None:
    dates = ["20240102", "20240103", "20240104", "20240105", "20240108"]
    # No adj_factor column, and omit vwap in second test to verify amount/volume fallback & close exec
    rows = [
        {
            "ts_code": f"1100{i:02d}.SH",
            "trade_date": d,
            "open": 100.0 + i + t,
            "high": 101.0 + i + t,
            "low": 99.0 + i + t,
            "close": 100.0 + i + t,
            "volume": 1000.0,
            "amount": (100.0 + i + t) * 1000.0,
            "vwap": 100.0 + i + t,
            "sig": float(i),
        }
        for i in range(6)
        for t, d in enumerate(dates)
    ]
    with alfars.AlfarsLab.from_dataframe(pl.DataFrame(rows)) as lab:
        lab.set_data_range("2024-01-02", "2024-01-08")
        lab.set_cutoff("2024-01-08")
        f = lab.factor.eval("sig")
        rep = lab.backtest_quantiles(f, groups=3, execution="vwap", tradable=True)
        bt = lab.backtest(f, top_k=2, execution="vwap", tradable=True)
        assert "deciles" in rep and "nav" in bt
        assert rep["turnover_convention"] == "two_sided"
        assert bt["turnover_convention"] == "two_sided"

    # Without vwap and without adj_factor: derives vwap from amount/volume and runs execution="close"
    rows_no_vwap = [{k: v for k, v in r.items() if k != "vwap"} for r in rows]
    with alfars.AlfarsLab.from_dataframe(pl.DataFrame(rows_no_vwap)) as lab:
        lab.set_data_range("2024-01-02", "2024-01-08")
        lab.set_cutoff("2024-01-08")
        f = lab.factor.eval("sig")
        rep_c = lab.backtest_quantiles(f, groups=3, execution="close", tradable=True)
        rep_v = lab.backtest_quantiles(f, groups=3, execution="vwap", tradable=True)
        assert rep_c["deciles"]["Q3"]["active_days"] > 0
        assert rep_v["deciles"]["Q3"]["active_days"] > 0


def test_af013_backtest_inactive_symbols_warmup_and_suspended() -> None:
    dates = [f"202401{d:02d}" for d in range(2, 16)]
    ds = f"verify_af013_{uuid.uuid4().hex[:8]}"
    rows = []
    for i in range(6):
        for t, d in enumerate(dates):
            px = 100.0 + i + 0.5 * t
            susp = i == 5 and t < 3
            rows.append(
                {
                    "ts_code": f"11000{i}.SH",
                    "trade_date": d,
                    "open": None if susp else px,
                    "high": None if susp else px + 1.0,
                    "low": None if susp else px - 1.0,
                    "close": px,
                    "volume": 0.0 if susp else 1000.0,
                    "amount": 0.0 if susp else px * 1000.0,
                    "vwap": None if susp else px,
                    "adj_factor": 1.0,
                    "u_mask": 0.0 if susp else 1.0,
                }
            )
    cols = ["open", "high", "low", "close", "volume", "amount", "vwap", "adj_factor", "u_mask"]
    syms = [f"11000{i}.SH" for i in range(6)] + ["110099.SH"]
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _write_panel_toml(Path(tmp), rows, dates, syms, ds, cols)
        with alfars.AlfarsLab.from_config(cfg) as lab:
            lab.set_data_range(dates[0], dates[-1])
            lab.set_cutoff(dates[-1])
            # 1) Window-inactive symbol 110099.SH
            r1 = lab.backtest_quantiles(lab.factor.eval("neg(close)", mask="u_mask"), groups=3, tradable=False)
            # 2) Rolling 5-day factor with leading NaN warmup rows (auto-warmup default)
            r2 = lab.backtest_quantiles(
                lab.factor.eval("sub(div(close, delay(close, 5)), 1)", mask="u_mask"),
                groups=3,
                tradable=False,
            )
            assert r2["effective_warmup"] >= 6
            # 3) Unmasked factor with suspended instrument 110005.SH missing vwap on t=0..2
            r3 = lab.backtest_quantiles(lab.factor.eval("neg(close)"), groups=3, execution="vwap", tradable=False)
            assert all("deciles" in r and len(r["deciles"]) == 3 for r in (r1, r2, r3))
            # 4) Explicit integer warmup=1 still fails closed on leading all-NaN rolling rows
            with pytest.raises(RuntimeError, match="valid instruments"):
                lab.backtest_quantiles(
                    lab.factor.eval("sub(div(close, delay(close, 5)), 1)", mask="u_mask"),
                    groups=3,
                    warmup=1,
                    tradable=False,
                )


def test_af014_single_factor_eval_batch_buffer_and_cb_ergonomics() -> None:
    rng = np.random.default_rng(123)
    dates = [f"202401{d:02d}" for d in range(2, 22)]
    rows = []
    scores_s1 = np.arange(10, dtype=float)
    for t, d in enumerate(dates):
        # Slightly perturb s1 each rebalance so top_hold buffer reduces turnover vs no buffer
        noisy = scores_s1 + rng.normal(0.0, 0.8, size=10)
        for i in range(10):
            px = 100.0 + i + t * 0.2
            rows.append(
                {
                    "ts_code": f"1100{i:02d}.SH",
                    "trade_date": d,
                    "open": px,
                    "high": px + 1.0,
                    "low": px - 1.0,
                    "close": px,
                    "volume": 1000.0,
                    "amount": px * 1000.0,
                    "vwap": px,
                    "s1": float(noisy[i]),
                    "s2": float(-i),
                }
            )
    with alfars.AlfarsLab.from_dataframe(pl.DataFrame(rows)) as lab:
        lab.set_data_range(dates[0], dates[-1])
        lab.set_cutoff(dates[-1])
        facs = lab.factor.eval_many({"s1": "s1", "s2": "s2"})["factors"]

        # 1) Batch quantile eval + multi-horizon IC decay + rank_autocorr + cn_cb_pit
        reps = lab.backtest_quantiles_many(
            facs,
            groups=5,
            rebalance_every=5,
            ic_horizon=5,
            ic_horizons=[1, 5],
            fee_schedule="cn_cb_pit",
            oos_start=dates[10],
        )
        assert set(reps.keys()) == {"s1", "s2"}
        r_s1 = reps["s1"]
        assert "rank_autocorr" in r_s1
        assert r_s1["rank_autocorr"]["lag"] == 5
        assert r_s1["rank_autocorr"]["is_mean"] is not None
        assert r_s1["rank_autocorr"]["oos_mean"] is not None
        assert set(r_s1["ic_decay"].keys()) == {1, 5}
        assert r_s1["ic_decay"][5]["vwap"]["ann_icir"] == r_s1["rank_ic_vwap"]["ann_icir"]

        # Parity: backtest_quantiles_many matches single backtest_quantiles bit-for-bit
        r_single = lab.backtest_quantiles(
            facs["s1"],
            groups=5,
            rebalance_every=5,
            ic_horizon=5,
            ic_horizons=[1, 5],
            fee_schedule="cn_cb_pit",
            oos_start=dates[10],
        )
        assert r_s1["deciles"]["Q5"]["total_return"] == r_single["deciles"]["Q5"]["total_return"]
        assert r_s1["rank_ic_vwap"]["ann_icir"] == r_single["rank_ic_vwap"]["ann_icir"]

        # 2) Fast ic_only screening mode
        ic_reps = lab.backtest_quantiles_many(
            [("s1", facs["s1"]), ("s2", facs["s2"])],
            groups=5,
            rebalance_every=5,
            ic_horizon=5,
            ic_horizons=[1, 5],
            ic_only=True,
        )
        assert ic_reps["s1"]["ic_only"] is True
        assert ic_reps["s1"]["deciles"] == {}
        assert ic_reps["s1"]["rank_ic_vwap"]["ann_icir"] == r_s1["rank_ic_vwap"]["ann_icir"]

        # 3) top_hold buffer-hold hysteresis reduces turnover and rejects top_hold < top_k
        bt_no_buf = lab.backtest(
            facs["s1"],
            top_k=3,
            rebalance_every=1,
            fee_schedule="cn_cb_pit",
        )
        bt_buf = lab.backtest(
            facs["s1"],
            top_k=3,
            top_hold=6,
            rebalance_every=1,
            fee_schedule="cn_cb_pit",
        )
        assert bt_buf["summary"]["avg_daily_turnover"] < bt_no_buf["summary"]["avg_daily_turnover"]
        with pytest.raises(ValueError, match="top_hold"):
            lab.backtest(facs["s1"], top_k=5, top_hold=3)
        with pytest.raises(ValueError, match="top_hold"):
            lab.backtest(facs["s1"], top_hold=5)
