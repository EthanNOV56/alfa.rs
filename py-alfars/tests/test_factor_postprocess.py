"""Mathematical/fixture tests for pure-Rust composable factor post-processing:
winsorization (MAD / sigma / quantile), PIT Shenwan L1/L2 + size FWL neutralization
(OLS & sqrt_mv WLS, linear & nonlinear size, drop & other_bucket), standardization
(zscore / rank / rank_gauss), strict t-1 causality, and seamless backtest chaining.

NOTE: Uses constructed mathematical fixtures (not real market evidence) to test
exact numerical orthogonality and anti-lookahead invariants.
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


def _write_postprocess_fixture(root: Path, n_days: int = 30, n_assets: int = 24) -> Path:
    hive = root / "hive"
    pit = root / "pit"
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
        pa.table({"cal_date": cal_rows, "is_open": [1] * len(cal_rows)}),
        hive / "trade_cal" / "trade_cal.parquet",
    )

    codes = [f"{i + 1:06d}.SZ" for i in range(n_assets)]
    (hive / "stock_basic").mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "ts_code": codes,
                "name": [f"Stock{i}" for i in range(n_assets)],
                "list_date": ["20100101"] * n_assets,
            }
        ),
        hive / "stock_basic" / "stock_basic.parquet",
    )

    rng = np.random.default_rng(123)
    prices = np.ones((n_days, n_assets), dtype=np.float64) * 10.0
    circ_mv = np.zeros((n_days, n_assets), dtype=np.float64)
    total_mv = np.zeros((n_days, n_assets), dtype=np.float64)
    for t in range(n_days):
        if t > 0:
            prices[t] = np.maximum(2.0, prices[t - 1] * (1.0 + rng.normal(0.001, 0.015, n_assets)))
        for i in range(n_assets):
            base = 500.0 * (1.25 ** (i % 8)) * (1.0 + 0.03 * np.sin(t * 0.4 + i))
            circ_mv[t, i] = base
            total_mv[t, i] = base * (1.1 + 0.05 * (i % 3))

    for t, ymd in enumerate(cal_rows):
        raw_c = [float(prices[t, i]) for i in range(n_assets)]
        raw_o = [float(prices[max(0, t - 1), i]) for i in range(n_assets)]
        vols = [1000.0 + 100.0 * i for i in range(n_assets)]
        amts = [raw_c[i] * vols[i] / 10.0 for i in range(n_assets)]

        for sub in ("daily", "adj_factor", "daily_basic"):
            (hive / sub / f"trade_date={ymd}").mkdir(parents=True, exist_ok=True)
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
            hive / "daily" / f"trade_date={ymd}" / f"{ymd}.parquet",
        )
        pq.write_table(
            pa.table({"ts_code": codes, "adj_factor": [1.0] * n_assets}),
            hive / "adj_factor" / f"trade_date={ymd}" / f"{ymd}.parquet",
        )
        pq.write_table(
            pa.table(
                {
                    "ts_code": codes,
                    "circ_mv": [float(circ_mv[t, i]) for i in range(n_assets)],
                    "total_mv": [float(total_mv[t, i]) for i in range(n_assets)],
                }
            ),
            hive / "daily_basic" / f"trade_date={ymd}" / f"{ymd}.parquet",
        )

    # PIT SW2021 taxonomy: 2 L1 industries (801010.SI, 801030.SI), 4 L2 industries
    obs = "20240101T000000000000000Z"
    cls_dir = pit / "index_classify" / "_file=index_classify.parquet" / f"observed_at={obs}"
    cls_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "index_code": [
                    "801010.SI",
                    "801030.SI",
                    "801011.SI",
                    "801012.SI",
                    "801032.SI",
                    "801033.SI",
                ],
                "industry_name": ["L1_A", "L1_B", "L2_A1", "L2_A2", "L2_B1", "L2_B2"],
                "level": ["L1", "L1", "L2", "L2", "L2", "L2"],
                "industry_code": [110000, 220000, 110100, 110200, 220100, 220200],
                "parent_code": [0, 0, 110000, 110000, 220000, 220000],
                "is_pub": [1, 1, 1, 1, 1, 1],
                "src": ["SW2021"] * 6,
                "observed_at": [obs] * 6,
            }
        ),
        cls_dir / "data.parquet",
    )

    # PIT index_member_all checkpoints:
    # Assets 0..5 -> 801011.SI (L1_A), 6..11 -> 801012.SI (L1_A),
    # 12..17 -> 801032.SI (L1_B), 18..20 -> 801033.SI (L1_B),
    # Asset 21 -> singleton real L2/L1_C (801041.SI -> 801040.SI, must drop even under OtherBucket!),
    # Assets 22..23 -> missing industry (2 stocks so OTHER bucket has >= 2 members under OtherBucket).
    # Asset 0 switches from 801011.SI (L1_A) to 801032.SI (L1_B) on cal_rows[15] (strict PIT switch).
    switch_ymd = int(cal_rows[15])
    ckpt = pit / "index_member_all" / "checkpoint"
    ckpt.mkdir(parents=True, exist_ok=True)

    # Include singleton L1_C (801040.SI) / L2_C1 (801041.SI) in taxonomy
    pq.write_table(
        pa.table(
            {
                "index_code": [
                    "801010.SI",
                    "801030.SI",
                    "801040.SI",
                    "801011.SI",
                    "801012.SI",
                    "801032.SI",
                    "801033.SI",
                    "801041.SI",
                ],
                "industry_name": [
                    "L1_A",
                    "L1_B",
                    "L1_C",
                    "L2_A1",
                    "L2_A2",
                    "L2_B1",
                    "L2_B2",
                    "L2_C1",
                ],
                "level": ["L1", "L1", "L1", "L2", "L2", "L2", "L2", "L2"],
                "industry_code": [110000, 220000, 330000, 110100, 110200, 220100, 220200, 330100],
                "parent_code": [0, 0, 0, 110000, 110000, 220000, 220000, 330000],
                "is_pub": [1] * 8,
                "src": ["SW2021"] * 8,
                "observed_at": [obs] * 8,
            }
        ),
        cls_dir / "data.parquet",
    )

    def _write_unit(l2: str, is_new: str, rows: list[tuple[str, str, int, int | None]]) -> None:
        unit_dir = ckpt / f"_file=l2_{l2}_{is_new}.parquet" / f"observed_at={obs}"
        unit_dir.mkdir(parents=True, exist_ok=True)
        tbl = pa.table(
            {
                "l1_code": pa.array([r[0] for r in rows], type=pa.string()),
                "l2_code": pa.array([l2] * len(rows), type=pa.string()),
                "ts_code": pa.array([r[1] for r in rows], type=pa.string()),
                "in_date": pa.array([r[2] for r in rows], type=pa.int64()),
                "out_date": pa.array([r[3] for r in rows], type=pa.int64()),
                "is_new": pa.array([is_new] * len(rows), type=pa.string()),
                "observed_at": pa.array([obs] * len(rows), type=pa.string()),
            }
        )
        pq.write_table(tbl, unit_dir / "data.parquet")

    _write_unit("801011.SI", "N", [("801010.SI", codes[0], 20100101, switch_ymd)])
    _write_unit("801011.SI", "Y", [("801010.SI", codes[i], 20100101, None) for i in range(1, 6)])
    _write_unit("801012.SI", "N", [])
    _write_unit("801012.SI", "Y", [("801010.SI", codes[i], 20100101, None) for i in range(6, 12)])
    _write_unit("801032.SI", "N", [])
    _write_unit(
        "801032.SI",
        "Y",
        [("801030.SI", codes[0], switch_ymd, None)]
        + [("801030.SI", codes[i], 20100101, None) for i in range(12, 18)],
    )
    _write_unit("801033.SI", "N", [])
    _write_unit("801033.SI", "Y", [("801030.SI", codes[i], 20100101, None) for i in range(18, 21)])
    _write_unit("801041.SI", "N", [])
    _write_unit("801041.SI", "Y", [("801040.SI", codes[21], 20100101, None)])

    state = {
        "tables": {
            t: {"last_observed_at": obs}
            for t in (
                "trade_cal",
                "stock_basic",
                "daily",
                "adj_factor",
                "daily_basic",
                "index_classify",
                "index_member_all",
            )
        }
    }
    (root / "_fetch_state.json").write_text(json.dumps(state), encoding="utf-8")

    cfg_path = root / "postprocess_test.toml"
    symbols_block = "\n".join(
        f'[[instrument.symbols]]\nsymbol = "{c}"\nasset_class = "equity"\n' for c in codes
    )
    cfg_path.write_text(
        f"""version = 1

[env]
scope = "research"

{symbols_block}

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
circ_mv = "circ_mv"
total_mv = "total_mv"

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


def test_factor_postprocess_orthogonality_causality_and_backtest_chain(tmp_path: Path) -> None:
    cfg = _write_postprocess_fixture(tmp_path / "lake")
    cache_dir = tmp_path / "cache"

    with al.AlfarsLab.from_config(cfg) as lab:
        lab.set_budget(max_bytes=2 * 1024**3, max_threads=2)
        lab.set_cutoff("2024-03-31")
        lab.set_data_range("2024-01-02", "2024-02-12")

        # 1) Pure log(circ_mv) factor neutralized against size="log_circ_mv" must vanish to 0.
        size_f = lab.factor.eval("log(1d:circ_mv)")
        size_neu = lab.factor.postprocess(
            size_f,
            winsorize=None,
            industry="sw_l1",
            size="log_circ_mv",
            standardize=None,
        )
        panel = lab.data.panel(fields=("circ_mv",))
        mv_panel = np.asarray(panel["circ_mv"], dtype=np.float64)
        # Map Factor's InstrumentId-sorted columns back to fixture asset index 0..23
        # using unique day-0 log(circ_mv) values (row 1 of size_f is lagged day 0).
        raw_sz = np.asarray(size_f.values, dtype=np.float64)
        col_for_asset: list[int] = []
        for i in range(24):
            target_lmv = np.log(mv_panel[0, i])
            diffs = np.abs(raw_sz[1] - target_lmv)
            col_for_asset.append(int(np.argmin(diffs)))
        assert len(set(col_for_asset)) == 24

        arr_sz = np.asarray(size_neu.values, dtype=np.float64)
        singleton_col = col_for_asset[21]
        missing_cols = [col_for_asset[22], col_for_asset[23]]
        valid_cols = [col_for_asset[i] for i in range(21)]
        # Row 0 stays NaN (lag_sessions=1); active rows (0..20) collapse to ~0; singleton (21) & missing (22..23) dropped
        assert np.isnan(arr_sz[0]).all()
        assert np.isnan(arr_sz[1:, singleton_col]).all()
        assert np.isnan(arr_sz[1:, missing_cols]).all()
        assert np.nanmax(np.abs(arr_sz[1:, valid_cols])) < 1e-12

        # F2: Collinear size factor under Rank and RankGauss must collapse to exact 0.0 (not stretch 1e-16 noise).
        collinear_f = lab.factor.eval("1.7 * log(1d:circ_mv) + 0.3")
        for std_mode in ("zscore", "rank", "rank_gauss"):
            c_neu = lab.factor.postprocess(
                collinear_f,
                winsorize=None,
                industry="sw_l1",
                size="log_circ_mv",
                standardize=std_mode,
            )
            c_arr = np.asarray(c_neu.values, dtype=np.float64)
            assert np.nanmax(np.abs(c_arr[1:, valid_cols])) == 0.0, f"{std_mode} amplified noise"

        # 2) General factor with default MAD + SW_L1 + log_circ_mv + ZScore:
        #    verify exact industry mean == 0 and exact log(circ_mv) correlation == 0 on lagged t-1!
        raw_f = lab.factor.eval(
            "ts_delta(1d:close, 3) / ts_delay(1d:close, 3) + 0.1 * log(1d:circ_mv)"
        )
        neu_l1 = lab.factor.postprocess(raw_f)
        arr = np.asarray(neu_l1.values, dtype=np.float64)

        # Row t uses t-1 industry & t-1 circ_mv:
        # At t=15, t-1=14 is BEFORE switch_ymd (cal_rows[15]) -> asset 0 is still in L1_A (0..11)!
        # At t=16, t-1=15 is ON switch_ymd -> asset 0 is now in L1_B (0, 12..20)!
        for t, (grp_a_assets, grp_b_assets) in [
            (15, (list(range(12)), list(range(12, 21)))),
            (16, (list(range(1, 12)), [0] + list(range(12, 21)))),
        ]:
            grp_a = [col_for_asset[i] for i in grp_a_assets]
            grp_b = [col_for_asset[i] for i in grp_b_assets]
            row = arr[t, valid_cols]
            assert np.isfinite(row).all()
            assert abs(np.mean(arr[t, grp_a])) < 1e-11, f"t={t} L1_A mean != 0"
            assert abs(np.mean(arr[t, grp_b])) < 1e-11, f"t={t} L1_B mean != 0"
            log_mv_prev = np.array([np.log(mv_panel[t - 1, i]) for i in range(21)])
            corr = np.corrcoef(row, log_mv_prev)[0, 1]
            assert abs(corr) < 1e-11, f"t={t} corr with t-1 log_mv = {corr}"
            assert abs(np.std(row, ddof=1) - 1.0) < 1e-11

        # 3) F3: sigma(3.0) + sw_l2 + other_bucket (keeps 2-stock OTHER bucket 22..23,
        #    while STILL dropping singleton real industry asset 21 to NaN!) + rank_gauss + WLS.
        neu_l2 = lab.factor.postprocess(
            raw_f,
            winsorize=("sigma", 3.0),
            industry="sw_l2",
            size="log_circ_mv_nl",
            weights="sqrt_mv",
            missing_industry="other",
            standardize="rank_gauss",
        )
        arr2 = np.asarray(neu_l2.values, dtype=np.float64)
        assert np.isnan(arr2[10, singleton_col]), (
            "singleton real industry must drop under OtherBucket"
        )
        assert np.isfinite(arr2[10, missing_cols]).all(), "2-stock OTHER bucket must survive"
        assert np.isfinite(arr2[10, valid_cols]).all()

        # 4) F4: Impossible max_bytes must fail closed with MemoryError (both cold and warm/single-worker).
        with pytest.raises(MemoryError):
            lab.factor.postprocess(raw_f, industry=None, size=None, max_bytes=1)
        with pytest.raises(MemoryError):
            lab.factor.postprocess(raw_f, max_bytes=1)

        # 5) F6.1: Strict winsorize tuple arity validation.
        with pytest.raises(ValueError, match="quantile"):
            lab.factor.postprocess(raw_f, winsorize=("quantile", 0.20))
        with pytest.raises(ValueError, match="3-tuple"):
            lab.factor.postprocess(raw_f, winsorize=("mad", 5.0, 99.0))
        with pytest.raises(ValueError, match="3-tuple"):
            lab.factor.postprocess(raw_f, winsorize=("sigma", 3.0, 99.0))

        # 6) F5: Chained postprocess preserves full normalization lineage.
        neu_chain = lab.factor.postprocess(
            neu_l1, winsorize=None, industry=None, size=None, standardize="rank"
        )
        assert "->" in neu_chain.normalization

        # 7) Seamless chaining into backtest_quantiles + pure-Rust Tearsheet plot
        rep = lab.backtest_quantiles(
            neu_l1,
            groups=4,
            warmup=5,
            ic_horizon=3,
            return_series=True,
            execution="vwap",
            tradable=False,
            cache_dir=cache_dir,
        )
        sheet = rep.plot(title="Neutralized Factor Test")
        assert sheet._repr_svg_().startswith("<svg ")
        assert "Neutralized Factor Test" in sheet.svg
