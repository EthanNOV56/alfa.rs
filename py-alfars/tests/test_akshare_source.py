"""Offline deterministic tests for pure-Rust `SourceKind::AkShare` and `alfars.akshare.AkShareLake`.

All fixtures are explicitly labeled synthetic mathematical/PIT verification panels
written to a temporary `.data/akshare` Hive layout (zero network access).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import alfars as al
from alfars.akshare import AkShareLake, _normalize_cn_ts_code

_OBS_TS = "20260401T080000000000000Z"


def _business_dates(start: dt.date, count: int) -> list[str]:
    out: list[str] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur.strftime("%Y%m%d"))
        cur += dt.timedelta(days=1)
    return out


def _build_synthetic_akshare_lake(root: Path, n_days: int = 35) -> tuple[list[str], list[str]]:
    """Build a synthetic `.data/akshare` Hive lake with stock, etf, index, trade_cal,
    stock_basic, and dated industry_snapshot tables (zero network)."""
    dates = _business_dates(dt.date(2024, 1, 2), n_days)
    stocks = ["600519.SH", "000001.SZ", "688981.SH", "300750.SZ"]
    etfs = ["510300.SH", "159915.SZ"]
    indices = ["000300.SH", "000905.SH"]

    hive = root / "hive"
    (hive / "trade_cal").mkdir(parents=True, exist_ok=True)
    # Include a non-trading holiday before the first open day to exercise is_open filtering
    cal_dates = ["20240101", *dates]
    cal_flags = [0, *([1] * len(dates))]
    pl.DataFrame({"cal_date": cal_dates, "is_open": cal_flags}).write_parquet(
        hive / "trade_cal" / "trade_cal.parquet"
    )

    (hive / "stock_basic").mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "ts_code": stocks,
            "name": ["SynthA", "SynthB", "SynthC", "SynthD"],
            "exchange": ["SH", "SZ", "SH", "SZ"],
            "industry": ["Consumer", "Bank", "Tech", "Energy"],
            "total_mv": [1.8e12, 2.2e11, 4.5e11, 9.0e11],
            "circ_mv": [1.8e12, 2.2e11, 2.0e11, 8.0e11],
            "snapshot_date": [dates[0]] * len(stocks),
        }
    ).write_parquet(hive / "stock_basic" / "stock_basic.parquet")

    base_px = {"600519.SH": 1500.0, "000001.SZ": 10.5, "688981.SH": 45.0, "300750.SZ": 180.0}
    prev_close_map = dict(base_px)
    split_day_idx = 18

    for t, day in enumerate(dates):
        # 1. stock_daily partition (with a strictly causal split/dividend on split_day_idx)
        s_rows = []
        for j, code in enumerate(stocks):
            # Apply causal 10% adjustment jump for 600519.SH on split_day_idx
            adj = 1.10 if (code == "600519.SH" and t >= split_day_idx) else 1.0
            drift = 1.0 + 0.002 * ((t + j) % 5 - 2)
            raw_open = round(prev_close_map[code] * (1.0 + 0.001 * (j - 1)), 4)
            raw_close = round(raw_open * drift, 4)
            if code == "600519.SH" and t == split_day_idx:
                raw_open = round(raw_open / 1.10, 4)
                raw_close = round(raw_close / 1.10, 4)
            raw_high = round(max(raw_open, raw_close) * 1.01, 4)
            raw_low = round(min(raw_open, raw_close) * 0.99, 4)
            vol = float((j + 1) * 100_000.0 + t * 1_000.0)
            vwap_true = 0.5 * (raw_open + raw_close)
            amt = float(vol * vwap_true)
            turnover = float("nan") if (j == 2 and t == 0) else float(0.01 + 0.002 * j)
            s_rows.append(
                {
                    "ts_code": code,
                    "trade_date": day,
                    "open": raw_open,
                    "high": raw_high,
                    "low": raw_low,
                    "close": raw_close,
                    "prev_close": prev_close_map[code],
                    "volume": vol,
                    "amount": amt,
                    "adj_factor": adj,
                    "turnover_rate": turnover,
                }
            )
            prev_close_map[code] = raw_close

        s_dir = hive / "stock_daily" / f"trade_date={day}"
        s_dir.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(s_rows).write_parquet(s_dir / f"{day}.parquet")

        # 2. etf_daily partition
        e_rows = []
        for j, code in enumerate(etfs):
            px = round(3.5 + 0.5 * j + 0.01 * t, 4)
            vol = 1_000_000.0
            e_rows.append(
                {
                    "ts_code": code,
                    "trade_date": day,
                    "open": px,
                    "high": round(px * 1.01, 4),
                    "low": round(px * 0.99, 4),
                    "close": round(px * 1.002, 4),
                    "prev_close": px,
                    "volume": vol,
                    "amount": float(vol * px),
                    "adj_factor": 1.0,
                    "turnover_rate": 0.025,
                }
            )
        e_dir = hive / "etf_daily" / f"trade_date={day}"
        e_dir.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(e_rows).write_parquet(e_dir / f"{day}.parquet")

        # 3. index_daily partition (two distinct indices to verify filter isolation)
        i_rows = []
        for j, code in enumerate(indices):
            base_idx = 3500.0 if code == "000300.SH" else 5200.0
            open_i = round(base_idx + 5.0 * t + j * 10.0, 4)
            close_i = round(open_i + 12.0, 4)
            vol = 5_000_000.0
            i_rows.append(
                {
                    "ts_code": code,
                    "trade_date": day,
                    "open": open_i,
                    "high": close_i + 5.0,
                    "low": open_i - 5.0,
                    "close": close_i,
                    "prev_close": open_i,
                    "volume": vol,
                    "amount": float(vol * close_i),
                    "adj_factor": 1.0,
                    "turnover_rate": float("nan"),
                }
            )
        i_dir = hive / "index_daily" / f"trade_date={day}"
        i_dir.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(i_rows).write_parquet(i_dir / f"{day}.parquet")

    # 4. Dated industry_snapshot on dates[0] and dates[20] (PIT regime change)
    snap_dates = [dates[0], dates[20]]
    for snap_idx, snap_day in enumerate(snap_dates):
        snap_rows = []
        for j, code in enumerate(stocks):
            snap_rows.append(
                {
                    "ts_code": code,
                    "trade_date": snap_day,
                    "industry": f"Sector_{j}_{snap_idx}",
                    "pe_ttm": float(15.0 + 5.0 * j + 10.0 * snap_idx),
                    "pb": float(1.5 + 0.5 * j + 1.0 * snap_idx),
                    "total_mv": float((j + 1) * 1.0e11 * (1.0 + 0.2 * snap_idx)),
                    "circ_mv": float((j + 1) * 0.8e11 * (1.0 + 0.2 * snap_idx)),
                }
            )
        snap_dir = hive / "industry_snapshot" / f"trade_date={snap_day}"
        snap_dir.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(snap_rows).write_parquet(snap_dir / f"{snap_day}.parquet")

    state = {
        "version": 1,
        "tables": {
            "trade_cal": {
                "last_observed_at": _OBS_TS,
                "min_date": cal_dates[0],
                "max_date": cal_dates[-1],
            },
            "stock_daily": {
                "last_observed_at": _OBS_TS,
                "min_date": dates[0],
                "max_date": dates[-1],
            },
            "etf_daily": {
                "last_observed_at": _OBS_TS,
                "min_date": dates[0],
                "max_date": dates[-1],
            },
            "index_daily": {
                "last_observed_at": _OBS_TS,
                "min_date": dates[0],
                "max_date": dates[-1],
            },
            "industry_snapshot": {
                "last_observed_at": _OBS_TS,
                "min_date": snap_dates[0],
                "max_date": snap_dates[-1],
            },
        },
    }
    (root / "_akshare_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    return dates, stocks


def test_akshare_dataspec_and_from_config_bit_for_bit_parity_and_pit_audit(tmp_path: Path) -> None:
    """`AkShareLake.data_spec` and `AlfarsLab.from_config` (`kind = "akshare"`) agree bit-for-bit
    across all OHLCV/adj/vwap fields and both pass `audit_truncation(..., tol=0.0)`."""
    dates, stocks = _build_synthetic_akshare_lake(tmp_path)
    lake = AkShareLake(tmp_path)

    spec = lake.data_spec("stock", symbols=stocks)
    cfg_path = lake.write_config_toml(tmp_path / "akshare_stock.toml", "stock", symbols=stocks)

    check_fields = [
        "open",
        "high",
        "low",
        "close",
        "prev_close",
        "volume",
        "amount",
        "adj_factor",
        "turnover_rate",
        "vwap",
    ]
    window = (dates[0], dates[-1])

    with (
        al.AlfarsLab.from_data_spec(
            spec,
            cutoff=dates[-1],
            warmup_start=dates[0],
            data_range=window,
        ) as lab_spec,
        al.AlfarsLab.from_config(cfg_path) as lab_cfg,
    ):
        lab_cfg.set_cutoff(dates[-1])
        lab_cfg.set_data_range(dates[0], dates[-1])

        for adjusted in (False, True):
            p_spec = lab_spec.data.panel(
                codes=stocks, fields=check_fields, window=window, adjusted=adjusted
            )
            p_cfg = lab_cfg.data.panel(
                codes=stocks, fields=check_fields, window=window, adjusted=adjusted
            )
            assert p_spec["dates"] == p_cfg["dates"]
            assert p_spec["codes"] == p_cfg["codes"]
            for field in check_fields:
                np.testing.assert_array_equal(
                    p_spec[field],
                    p_cfg[field],
                    err_msg=f"Mismatch on field={field} adjusted={adjusted}",
                )

        # Verify causal truncation invariance (tol=0.0) on DataSpec path
        pipe = al.Pipeline(
            factors={"mom5": "ts_delta(close, 5)", "vwap_ratio": "div(close, vwap)"},
            optimizer=al.BookSpec(solver="kkt", max_weight=0.5),
        )
        trunc_dates = [dates[14], dates[24]]
        audit_spec = lab_spec.audit_truncation(pipe, trunc_dates=trunc_dates, tol=0.0)
        assert audit_spec.passed, audit_spec.per_date
        assert audit_spec.max_abs_diff == 0.0

        # Verify bit-for-bit factor parity & cutoff truncation invariance on from_config path
        exprs = {"mom5": "ts_delta(close, 5)", "vwap_ratio": "div(close, vwap)"}
        f_spec = lab_spec.factor.eval_many_raw(exprs)
        f_cfg_full = lab_cfg.factor.eval_many_raw(exprs)
        assert f_spec["failed"] == 0 and f_cfg_full["failed"] == 0
        for name in exprs:
            np.testing.assert_array_equal(f_spec["values"][name], f_cfg_full["values"][name])

    for trunc_day in trunc_dates:
        cutoff_idx = dates.index(trunc_day) + 1
        with al.AlfarsLab.from_config(cfg_path) as lab_trunc:
            lab_trunc.set_cutoff(trunc_day)
            lab_trunc.set_data_range(dates[0], trunc_day)
            f_trunc = lab_trunc.factor.eval_many_raw(exprs)
            assert f_trunc["failed"] == 0
            for name in exprs:
                np.testing.assert_array_equal(
                    f_trunc["values"][name],
                    f_cfg_full["values"][name][:cutoff_idx, :],
                )


def test_akshare_benchmark_index_and_industry_asof_causal_joins(tmp_path: Path) -> None:
    """`benchmark_index` DateAsofJoin and `include_industry_asof` AsofJoin are strictly causal."""
    dates, stocks = _build_synthetic_akshare_lake(tmp_path)
    lake = AkShareLake(tmp_path)

    spec = lake.data_spec(
        "stock",
        benchmark_index="000300.SH",
        include_industry_asof=True,
        include_static_meta=True,
        symbols=stocks,
    )
    with al.AlfarsLab.from_data_spec(
        spec,
        cutoff=dates[-1],
        warmup_start=dates[0],
        data_range=(dates[0], dates[-1]),
    ) as lab:
        raw = lab.factor.eval_many_raw(
            {
                "bench_open": "benchmark_open",
                "bench_close": "benchmark_close",
                "rel_px": "div(close, benchmark_close)",
                "pe": "pe_ttm",
                "pb": "pb",
            }
        )
        assert raw["failed"] == 0, raw["failures"]

        bench_open = raw["values"]["bench_open"]
        bench_close = raw["values"]["bench_close"]
        # Synthetic 000300.SH has open(t) = 3500 + 5*t, close(t) = open(t) + 12 (NOT 000905.SH 5200!)
        for t in range(len(dates)):
            expected_open = 3500.0 + 5.0 * t
            expected_close = expected_open + 12.0
            np.testing.assert_allclose(bench_open[t, :], expected_open, rtol=0.0, atol=1e-9)
            np.testing.assert_allclose(bench_close[t, :], expected_close, rtol=0.0, atol=1e-9)

        # Causal industry_snapshot AsofJoin: dates[0..19] see snap_idx=0 (pe=15+5*j),
        # dates[20..] see snap_idx=1 (pe=25+5*j) — zero look-ahead across dates[20]!
        pe = raw["values"]["pe"]
        stock_rank = {code: idx for idx, code in enumerate(stocks)}
        for col_idx, code in enumerate(raw["codes"]):
            j = stock_rank[code]
            np.testing.assert_allclose(pe[:20, col_idx], 15.0 + 5.0 * j, rtol=0.0, atol=1e-9)
            np.testing.assert_allclose(pe[20:, col_idx], 25.0 + 5.0 * j, rtol=0.0, atol=1e-9)

        pipe = al.Pipeline(
            factors={
                "rel_strength": "div(close, benchmark_close)",
                "ep": "div(1.0, pe_ttm)",
            },
            optimizer=al.BookSpec(solver="kkt", max_weight=0.5),
        )
        audit = lab.audit_truncation(pipe, trunc_dates=[dates[15], dates[25]], tol=0.0)
        assert audit.passed, audit.per_date
        assert audit.max_abs_diff == 0.0

    # Verify explicit `benchmark_lag=1` shifts benchmark alignment causally by 1 calendar day
    spec_lag = lake.data_spec(
        "stock",
        benchmark_index="000300.SH",
        benchmark_lag=1,
        symbols=stocks,
    )
    with al.AlfarsLab.from_data_spec(
        spec_lag,
        cutoff=dates[-1],
        warmup_start=dates[0],
        data_range=(dates[0], dates[-1]),
    ) as lab_lag:
        raw_lag = lab_lag.factor.eval_many_raw(
            {"bench_open": "benchmark_open", "bench_close": "benchmark_close"}
        )
        assert raw_lag["failed"] == 0, raw_lag["failures"]
        bo_lag = raw_lag["values"]["bench_open"]
        bc_lag = raw_lag["values"]["bench_close"]
        # Day 0 has no prior trading day <= dates[0] - 1d -> NaN
        assert np.all(np.isnan(bo_lag[0, :]))
        assert np.all(np.isnan(bc_lag[0, :]))
        # Day t >= 1 sees the prior trading day's 000300.SH bar
        for t in range(1, len(dates)):
            expected_open = 3500.0 + 5.0 * (t - 1)
            expected_close = expected_open + 12.0
            np.testing.assert_allclose(bo_lag[t, :], expected_open, rtol=0.0, atol=1e-9)
            np.testing.assert_allclose(bc_lag[t, :], expected_close, rtol=0.0, atol=1e-9)

        pipe_lag = al.Pipeline(
            factors={"rel_strength_lag": "div(close, benchmark_close)"},
            optimizer=al.BookSpec(solver="kkt", max_weight=0.5),
        )
        audit_lag = lab_lag.audit_truncation(pipe_lag, trunc_dates=[dates[15], dates[25]], tol=0.0)
        assert audit_lag.passed, audit_lag.per_date
        assert audit_lag.max_abs_diff == 0.0


def test_akshare_from_config_valuations_same_date_only_and_etf_index_products(
    tmp_path: Path,
) -> None:
    """L1 `SourceKind::AkShare` joins `industry_snapshot` strictly on matching trade_date
    (never backfilling) and supports `etf` and `index` products natively."""
    dates, stocks = _build_synthetic_akshare_lake(tmp_path)
    lake = AkShareLake(tmp_path)

    stock_cfg = lake.write_config_toml(
        tmp_path / "stock_val.toml",
        "stock",
        symbols=stocks,
        include_valuations=True,
    )
    with al.AlfarsLab.from_config(stock_cfg) as lab:
        lab.set_cutoff(dates[-1])
        lab.set_data_range(dates[0], dates[-1])
        panel = lab.data.panel(
            codes=stocks,
            fields=["close", "pe_ttm", "pb", "total_mv", "circ_mv"],
            window=(dates[0], dates[-1]),
            adjusted=False,
        )
        pe = panel["pe_ttm"]
        # Snapshot exists ONLY on dates[0] and dates[20]; all intermediate dates MUST remain NaN!
        assert np.all(np.isfinite(pe[0, :]))
        assert np.all(np.isnan(pe[1:20, :]))
        assert np.all(np.isfinite(pe[20, :]))
        assert np.all(np.isnan(pe[21:, :]))

    etf_cfg = lake.write_config_toml(
        tmp_path / "etf.toml", "etf", symbols=["510300.SH", "159915.SZ"]
    )
    with al.AlfarsLab.from_config(etf_cfg) as lab_etf:
        lab_etf.set_cutoff(dates[-1])
        lab_etf.set_data_range(dates[0], dates[-1])
        p_etf = lab_etf.data.panel(
            codes=["510300.SH", "159915.SZ"],
            fields=["close", "vwap"],
            window=(dates[0], dates[-1]),
        )
        assert p_etf["close"].shape == (len(dates), 2)
        assert np.all(np.isfinite(p_etf["vwap"]))

    idx_cfg = lake.write_config_toml(tmp_path / "idx.toml", "index", symbols=["000300.SH"])
    with al.AlfarsLab.from_config(idx_cfg) as lab_idx:
        lab_idx.set_cutoff(dates[-1])
        lab_idx.set_data_range(dates[0], dates[-1])
        p_idx = lab_idx.data.panel(
            codes=["000300.SH"],
            fields=["open", "close"],
            window=(dates[0], dates[-1]),
        )
        assert p_idx["close"].shape == (len(dates), 1)
        np.testing.assert_allclose(p_idx["open"][0, 0], 3500.0, rtol=0.0, atol=1e-9)


def test_akshare_lake_validation_and_code_normalization(tmp_path: Path) -> None:
    """Fail-closed validation on invalid product, unsafe benchmark_index, and code normalization."""
    lake = AkShareLake(tmp_path)
    with pytest.raises(ValueError, match="Unsupported AkShareLake product"):
        lake.table_source("futures")
    with pytest.raises(ValueError, match="daily bar product"):
        lake.data_spec("calendar")
    with pytest.raises(ValueError, match="Invalid benchmark_index"):
        lake.data_spec("stock", benchmark_index="000300.SH' or '1'=='1")
    with pytest.raises(ValueError, match="benchmark_lag"):
        lake.data_spec("stock", benchmark_index="000300.SH", benchmark_lag=-1)
    with pytest.raises(ValueError, match="benchmark_lag"):
        lake.data_spec("stock", benchmark_index="000300.SH", benchmark_lag=True)
    with pytest.raises(ValueError, match="include_valuations"):
        lake.render_config_toml("etf", include_valuations=True)

    assert _normalize_cn_ts_code("600519", "上海证券交易所") == "600519.SH"
    assert _normalize_cn_ts_code("000001", "深圳证券交易所") == "000001.SZ"
    assert _normalize_cn_ts_code("830799", "北京证券交易所") == "830799.BJ"
    assert _normalize_cn_ts_code("688981") == "688981.SH"
    assert _normalize_cn_ts_code("300750") == "300750.SZ"
    assert _normalize_cn_ts_code("510300.sh") == "510300.SH"
    with pytest.raises(ValueError):
        _normalize_cn_ts_code("INVALID")
