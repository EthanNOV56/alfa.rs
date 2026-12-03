"""Mathematical/fixture tests for CR-204 universe exclusions (`bse`, `prev_close_lt:<P>`),
streaming `lab.factor.eval_many` with `backtest_quantiles` re-entrancy, bidirectional L/S,
standalone IS/OOS period slices, and sided buy/sell PIT fee schedules.

NOTE: Uses constructed mathematical fixtures (not real market evidence) for unit regression.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import alfars as al


def _write_universe_fixture(root: Path, n_days: int = 30, n_assets: int = 32) -> Path:
    hive = root / "hive"
    start = date(2024, 1, 2)
    open_dates: list[date] = []
    cur = start
    while len(open_dates) < n_days:
        if cur.weekday() < 5:
            open_dates.append(cur)
        cur += timedelta(days=1)

    cal_rows = [d.strftime("%Y%m%d") for d in open_dates]
    (hive / "trade_cal").mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"cal_date": [int(x) for x in cal_rows], "is_open": [1] * len(cal_rows)}),
        hive / "trade_cal" / "trade_cal.parquet",
    )

    # Last 2 symbols are BSE (.BJ); first 4 have pre_close < 4.0 CNY.
    codes = [f"{i + 1:06d}.SZ" for i in range(n_assets - 2)] + ["830001.BJ", "830002.BJ"]
    (hive / "stock_basic").mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "ts_code": codes,
                "name": [f"Stock{i}" for i in range(n_assets)],
                "list_date": [20100101] * n_assets,
                "list_status": ["L"] * n_assets,
            }
        ),
        hive / "stock_basic" / "stock_basic.parquet",
    )

    rng = np.random.default_rng(7)
    base_prices = np.array(
        [2.5 if i < 4 else (4.0 if i == 4 else 10.0 + i * 0.5) for i in range(n_assets)],
        dtype=np.float64,
    )
    prices = np.tile(base_prices, (n_days, 1))
    for t in range(1, n_days):
        drift = 1.0 + 0.001 * np.sin(np.arange(n_assets) + t * 0.4) + rng.normal(0.0, 0.005, n_assets)
        prices[t] = np.where(base_prices < 4.0, base_prices, np.maximum(4.0, prices[t - 1] * drift))

    for t, ymd in enumerate(cal_rows):
        raw_c = [float(prices[t, i]) for i in range(n_assets)]
        raw_o = [float(prices[max(0, t - 1), i]) for i in range(n_assets)]
        # Exact boundary on symbol index 4: pre_close == 4.0 (must be retained).
        raw_o[4] = 4.0
        raw_c[4] = 4.05
        vols = [1000.0 + 100.0 * i for i in range(n_assets)]
        amts = [raw_c[i] * vols[i] / 10.0 for i in range(n_assets)]

        d_dir = hive / "daily" / f"trade_date={ymd}"
        a_dir = hive / "adj_factor" / f"trade_date={ymd}"
        b_dir = hive / "daily_basic" / f"trade_date={ymd}"
        s_dir = hive / "suspend_d" / f"trade_date={ymd}"
        for d in (d_dir, a_dir, b_dir, s_dir):
            d.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table(
                {
                    "ts_code": codes,
                    "open": raw_o,
                    "high": [max(o, c) for o, c in zip(raw_o, raw_c)],
                    "low": [min(o, c) for o, c in zip(raw_o, raw_c)],
                    "close": raw_c,
                    "pre_close": raw_o,
                    "vol": vols,
                    "amount": amts,
                }
            ),
            d_dir / f"{ymd}.parquet",
        )
        pq.write_table(
            pa.table({"ts_code": codes, "adj_factor": [1.0] * n_assets}),
            a_dir / f"{ymd}.parquet",
        )
        pq.write_table(
            pa.table(
                {
                    "ts_code": codes,
                    "close": raw_c,
                    "total_mv": [10_000.0 + i * 500.0 for i in range(n_assets)],
                    "circ_mv": [8_000.0 + i * 400.0 for i in range(n_assets)],
                    "free_share": [100.0 + i * 5.0 for i in range(n_assets)],
                }
            ),
            b_dir / f"{ymd}.parquet",
        )
        pq.write_table(
            pa.table({"ts_code": pa.array([], type=pa.string()), "suspend_type": pa.array([], type=pa.string())}),
            s_dir / f"{ymd}.parquet",
        )

    observed = "20260101T000000000000000Z"
    state = {
        "tables": {
            t: {"last_observed_at": observed}
            for t in ("trade_cal", "stock_basic", "daily", "adj_factor", "daily_basic", "suspend_d")
        }
    }
    (root / "_fetch_state.json").write_text(json.dumps(state), encoding="utf-8")

    cfg_path = root / "universe_test.toml"
    cfg_path.write_text(
        f"""version = 1

[env]
scope = "research"

[data]
calendar_source = "tushare_daily"

[data.routes]
"1d" = "stock_daily"

[[data.sources]]
name = "tushare_daily"
kind = "tushare"
transport = "FileScan"
params = {{ root = "{root.as_posix()}" }}
derive = ["vwap"]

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
adj_factor = "adj_factor"
total_mv = "total_mv"
circ_mv = "circ_mv"
free_share = "free_share"

[[data.datasets]]
name = "stock_daily"
source = "tushare_daily"
frequency = "1d"

[[data.market_inputs]]
market = "CN"
frequency = "1d"
dataset = "stock_daily"
""",
        encoding="utf-8",
    )
    return cfg_path


def test_cr204_eval_many_reentrancy_reverse_ls_and_sided_fees(tmp_path: Path) -> None:
    cfg_path = _write_universe_fixture(tmp_path / "lake")
    cache_dir = tmp_path / "t2_cache"

    with al.AlfarsLab.from_config(cfg_path) as lab:
        lab.set_budget(max_bytes=2 * 1024**3, max_threads=2)
        lab.set_cutoff("2025-01-01")
        lab.set_data_range("2024-01-02", "2024-02-12")

        # Invalid & conflicting CR-204 excludes fail closed.
        with pytest.raises((ValueError, RuntimeError)):
            lab.universe.define(name="bad_zero", base="free_cap_top(20)", exclude=["prev_close_lt:0"])
        with pytest.raises((ValueError, RuntimeError)):
            lab.universe.define(
                name="bad_conflict",
                base="free_cap_top(20)",
                exclude=["prev_close_lt:4", "prev_close_lt:5"],
            )

        lab.universe.define(
            name="u_cr204",
            base="free_cap_top(28)",
            exclude=["bse", "prev_close_lt:4"],
        )
        members = lab.universe.members("u_cr204", "2024-01-10")
        assert all(not m.endswith(".BJ") for m in members)
        # First 4 symbols had pre_close=2.5 (<4) -> excluded; index 4 had pre_close==4.0 -> retained.
        for low_sym in ("000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ"):
            assert low_sym not in members
        assert "000005.SZ" in members

        # Streaming eval_many with re-entrant backtest_quantiles inside callback + fail-isolation.
        exprs = [
            ("rev5", "-ts_delta(1d:close, 5) / ts_delay(1d:close, 5)"),
            ("mom3", "ts_delta(1d:close, 3) / ts_delay(1d:close, 3)"),
            ("hl", "(1d:high - 1d:low) / 1d:close"),
            ("bad_syntax", "unknown_op_xyz(1d:close)"),
        ]
        reports: dict[str, dict] = {}
        errors: dict[str, str] = {}

        def _on_res(key: str, fac, err: str | None) -> None:
            if err is not None:
                errors[key] = err
                return
            reports[key] = lab.backtest_quantiles(
                fac,
                groups=3,
                warmup=6,
                oos_start="2024-01-25",
                include_reverse_ls=True,
                execution="vwap",
                fee_schedule="cn_ashare_pit",
                buy_fee=0.0001,
                sell_fee=0.0003,
                buy_slippage=0.0005,
                sell_slippage=0.0010,
                tradable=False,
                cache_dir=cache_dir,
            )

        summary = lab.factor.eval_many(exprs, universe="u_cr204", on_result=_on_res, batch_size=2)
        assert summary["succeeded"] == 3
        assert summary["failed"] == 1
        assert "bad_syntax" in errors
        assert set(reports.keys()) == {"rev5", "mom3", "hl"}

        for rep in reports.values():
            assert "bottom_minus_top_net" in rep
            assert "bottom_minus_top_gross" in rep
            assert rep["top_minus_bottom_net"]["is_summary"]["active_days"] > 0
            assert rep["top_minus_bottom_net"]["oos_summary"]["active_days"] > 0
            assert rep["bottom_minus_top_net"]["oos_summary"]["active_days"] > 0
            # Net L/S must be strictly worse than Gross L/S under nonzero PIT fees/slippage.
            assert rep["top_minus_bottom_net"]["total_return"] <= rep["top_minus_bottom_gross"]["total_return"]
            assert rep["bottom_minus_top_net"]["total_return"] <= rep["bottom_minus_top_gross"]["total_return"]

            # CR-205 #7: additive fixed-booksize L/S uses arithmetic annualization
            # (ann_return == mean_daily_return * 252, never geometric CAGR).
            for ls_key in ("top_minus_bottom_net", "top_minus_bottom_gross", "bottom_minus_top_net"):
                ls = rep[ls_key]
                assert ls["active_days"] > 0
                expected_ann = (ls["total_return"] / ls["active_days"]) * 252.0
                assert abs(ls["ann_return"] - expected_ann) < 1e-12
                for slice_key in ("is_summary", "oos_summary"):
                    sl = ls[slice_key]
                    assert abs(sl["ann_return"] - (sl["total_return"] / sl["active_days"]) * 252.0) < 1e-12

            # CR-205 #11: Rust-owned causal_summary and settlement-date IS/OOS RankIC summaries.
            cs = rep["causal_summary"]
            assert cs is not None
            assert cs["direction"] in ("Q3-Q1", "Q1-Q3")
            for ic_key in ("rank_ic_vwap", "rank_ic_close"):
                ic = rep[ic_key]
                assert ic["is_summary"] is not None
                assert ic["oos_summary"] is not None
                assert ic["is_summary"]["days"] + ic["oos_summary"]["days"] == ic["scored_days"]
                assert ic["is_summary"]["days"] > 0 and ic["oos_summary"]["days"] > 0

        # Subsequent calls in the same session hit the in-memory market cache (0.0s load).
        assert reports["hl"]["timings"]["market_cache_hit"] is True
