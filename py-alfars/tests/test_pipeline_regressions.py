"""Regression tests for the 2026-11-28 alfars feedback batch.

Covers all three feedback documents using explicitly labeled synthetic/fixture
Parquet datasets (no claim of real-market validation):
1. Parquet FileScan subset field projection + positional YYYYMMDD.parquet Polars ingest.
2. Convertible Bond (CB) blockers: decoupled calendar_source, 23 CB canonical fields +
   opt-in custom_fields, optional adj_factor, and flat 1d_panel layout.
3. Data-layer DX: from_parquet, from_dataframe, Factor.date_strs/symbols/to_polars/to_pandas,
   eval_raw, UnsupportedLayout hints, strict [tushare]/[paths] TOML, no RESEARCH_POOL stderr,
   and no hardcoded developer path leak.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

import alfars

CB_23_FIELDS = (
    "cb_open",
    "cb_high",
    "cb_low",
    "cb_close",
    "cb_ret",
    "cb_volume",
    "cb_amount",
    "conv_val",
    "pure_bond_val",
    "conv_prem",
    "pure_prem",
    "issue_size",
    "pit_remain_size",
    "remain_years",
    "conv_price",
    "rf",
    "stock_close",
    "stock_high",
    "stock_low",
    "stock_ret",
    "stock_amount",
    "stock_turnover",
    "stock_vol",
)


def _write_cal_parquet(path: Path, dates: list[str]) -> Path:
    pl.DataFrame({"cal_date": dates, "is_open": [1] * len(dates)}).write_parquet(path)
    return path


_JAN_2024_CAL = [f"202401{day:02d}" for day in range(2, 32)]


def test_parquet_hive_subset_field_projection_and_panel(tmp_path: Path) -> None:
    """Doc 1: Hive FileScan projects subset fields cleanly for factor.eval and data.panel."""
    sroot = tmp_path / "hive_pq"
    days = ["20240102", "20240103", "20240104"]
    for i, d in enumerate(days):
        (sroot / f"trade_date={d}").mkdir(parents=True)
        pl.DataFrame(
            {
                "ts_code": ["000001.SZ"],
                "open": [10.0 + i],
                "high": [10.5 + i],
                "low": [9.5 + i],
                "close": [10.2 + i],
                "adj_factor": [1.0],
                "unmapped_extra": [999.0],
            }
        ).write_parquet(sroot / f"trade_date={d}" / "part.parquet")

    cal = _write_cal_parquet(tmp_path / "trade_cal.parquet", _JAN_2024_CAL)
    cfg = tmp_path / "lab.toml"
    cfg.write_text(
        f"""
version = 1
[env]
scope = "research"
[instrument]
symbols = ["000001.SZ"]
[data]
calendar_source = "cal_src"
[data.routes]
"1d" = "pq_ds"
[[data.sources]]
name = "cal_src"
kind = "parquet"
transport = "FileScan"
[data.sources.params]
root = "{cal.as_posix()}"
layout = "calendar_file"
[[data.sources]]
name = "pq_src"
kind = "parquet"
transport = "FileScan"
[data.sources.params]
root = "{sroot.as_posix()}"
[data.sources.rename]
ts_code = "symbol"
open = "open"
high = "high"
low = "low"
close = "close"
adj_factor = "adj_factor"
[[data.datasets]]
name = "pq_ds"
source = "pq_src"
frequency = "1d"
partition_keys = ["trade_date"]
""",
        encoding="utf-8",
    )

    with alfars.AlfarsLab.from_config(cfg) as lab:
        lab.set_cutoff("2024-01-31")
        lab.set_data_range("2024-01-01", "2024-01-10")

        # Proper subset query (previously crashed with "field high not in contract")
        f_close = lab.factor.eval("close")
        assert math.isnan(float(f_close.values[0, 0]))
        assert abs(float(f_close.values[1, 0]) - 10.2) < 1e-12
        assert abs(float(f_close.values[2, 0]) - 11.2) < 1e-12

        # lab.data.panel subset query (also falls back from market_inputs to routes["1d"])
        panel = lab.data.panel(["000001.SZ"], ["close"])
        assert panel["dates"][:3] == ["2024-01-02", "2024-01-03", "2024-01-04"]
        assert panel["codes"] == ["000001.SZ"]
        assert np.allclose(panel["close"][:3, 0], [10.2, 11.2, 12.2])

        # Full renamed fields query still works
        f_all = lab.factor.eval("open + high + low + close")
        assert abs(float(f_all.values[1, 0]) - 40.2) < 1e-12


def test_parquet_positional_yyyymmdd_polars_ingest(tmp_path: Path) -> None:
    """Doc 1: Flat daily YYYYMMDD.parquet with partition_keys=[] ingests Polars strings."""
    sroot = tmp_path / "flat_daily"
    sroot.mkdir()
    days = ["20240102", "20240103", "20240104"]
    for i, d in enumerate(days):
        pl.DataFrame(
            {
                "ts_code": ["000001.SZ"],
                "trade_date": [d],
                "open": [10.0 + i],
                "close": [10.2 + i],
                "extra_col": [42.0],
            }
        ).write_parquet(sroot / f"{d}.parquet")

    cal = _write_cal_parquet(tmp_path / "trade_cal.parquet", _JAN_2024_CAL)
    cfg = tmp_path / "lab.toml"
    cfg.write_text(
        f"""
version = 1
[env]
scope = "research"
[instrument]
symbols = ["000001.SZ"]
[data]
calendar_source = "cal_src"
[data.routes]
"1d" = "pq_ds"
[[data.sources]]
name = "cal_src"
kind = "parquet"
transport = "FileScan"
[data.sources.params]
root = "{cal.as_posix()}"
layout = "calendar_file"
[[data.sources]]
name = "pq_src"
kind = "parquet"
transport = "FileScan"
[data.sources.params]
root = "{sroot.as_posix()}"
[data.sources.rename]
ts_code = "symbol"
trade_date = "trade_date"
open = "open"
close = "close"
[[data.datasets]]
name = "pq_ds"
source = "pq_src"
frequency = "1d"
partition_keys = []
""",
        encoding="utf-8",
    )

    with alfars.AlfarsLab.from_config(cfg) as lab:
        lab.set_cutoff("2024-01-31")
        lab.set_data_range("2024-01-01", "2024-01-10")
        f = lab.factor.eval("close")
        assert abs(float(f.values[1, 0]) - 10.2) < 1e-12
        assert abs(float(f.values[2, 0]) - 11.2) < 1e-12


def test_cb_23_canonical_fields_optional_adj_factor_and_1d_panel(tmp_path: Path) -> None:
    """Doc 2: CB 23 canonical fields, no adj_factor required, 1d_panel flat file, cutoff guard."""
    days = ["20240102", "20240103", "20240104", "20240105"]
    rows: dict[str, list[object]] = {
        "ts_code": ["110043.SH"] * len(days) + ["123001.SZ"] * len(days),
        "trade_date": days + days,
    }
    for idx, field in enumerate(CB_23_FIELDS):
        if field == "cb_close":
            rows[field] = [110.0, 111.0, 112.0, 113.0, 120.0, 121.0, 122.0, 123.0]
        elif field == "conv_prem":
            rows[field] = [10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0]
        else:
            rows[field] = [float(idx + 1)] * (2 * len(days))

    panel_path = tmp_path / "cb_panel.parquet"
    pl.DataFrame(rows).write_parquet(panel_path)
    cal = _write_cal_parquet(tmp_path / "trade_cal.parquet", _JAN_2024_CAL)

    rename_lines = "\n".join(
        ['ts_code = "symbol"', 'trade_date = "trade_date"'] + [f'{f} = "{f}"' for f in CB_23_FIELDS]
    )
    cfg = tmp_path / "cb.toml"
    cfg.write_text(
        f"""
version = 1
[env]
scope = "research"
[instrument]
symbols = ["110043.SH", "123001.SZ"]
[data]
calendar_source = "cal_src"
[data.routes]
"1d" = "cb_ds"
[[data.sources]]
name = "cal_src"
kind = "parquet"
transport = "FileScan"
[data.sources.params]
root = "{cal.as_posix()}"
layout = "calendar_file"
[[data.sources]]
name = "cb_src"
kind = "parquet"
transport = "FileScan"
[data.sources.params]
root = "{panel_path.as_posix()}"
layout = "1d_panel"
[data.sources.rename]
{rename_lines}
[[data.datasets]]
name = "cb_ds"
source = "cb_src"
frequency = "1d"
partition_keys = []
""",
        encoding="utf-8",
    )

    with alfars.AlfarsLab.from_config(cfg) as lab:
        # Cutoff at 2024-01-04 must exclude 2024-01-05
        lab.set_cutoff("2024-01-04")
        lab.set_data_range("2024-01-02", "2024-01-04")

        # CB-001 double_low = cb_close + conv_prem without adj_factor
        f = lab.factor.eval("cb_close + conv_prem")
        assert f.date_strs == ["2024-01-02", "2024-01-03", "2024-01-04"]
        assert set(f.symbols) == {"110043.SH", "123001.SZ"}
        df_pl = f.to_polars()
        assert df_pl.columns == ["date", *f.symbols]
        assert df_pl["date"].to_list() == ["2024-01-02", "2024-01-03", "2024-01-04"]
        assert math.isnan(df_pl["110043.SH"][0])
        assert abs(df_pl["110043.SH"][1] - 120.0) < 1e-12
        assert abs(df_pl["123001.SZ"][1] - 140.0) < 1e-12

        # Raw-aligned conversion shifts values to evaluation dates
        df_raw_pl = f.to_polars(align="raw")
        assert abs(df_raw_pl["110043.SH"][0] - 120.0) < 1e-12
        assert abs(df_raw_pl["110043.SH"][1] - 122.0) < 1e-12
        assert math.isnan(df_raw_pl["110043.SH"][2])

        df_pd = f.to_pandas()
        assert list(df_pd.index) == ["2024-01-02", "2024-01-03", "2024-01-04"]
        assert abs(df_pd.loc["2024-01-03", "110043.SH"] - 120.0) < 1e-12

        # eval_raw gives complete t-aligned parity including the final date 2024-01-04
        raw = lab.factor.eval_raw("cb_close + conv_prem")
        assert raw["lag_sessions"] == 0
        assert raw["dates"] == ["2024-01-02", "2024-01-03", "2024-01-04"]
        idx_110043 = raw["codes"].index("110043.SH")
        assert np.allclose(raw["values"][:, idx_110043], [120.0, 122.0, 124.0])

        # lab.data.panel also works cleanly without adj_factor
        panel = lab.data.panel(["110043.SH", "123001.SZ"], ["cb_close", "conv_prem"])
        assert np.allclose(panel["cb_close"][:, 0], [110.0, 111.0, 112.0])
        assert np.allclose(panel["conv_prem"][:, 1], [20.0, 21.0, 22.0])


def test_tushare_calendar_source_decoupled_from_cb_symbols(tmp_path: Path) -> None:
    """Doc 2 Blocker 1: Tushare calendar_source does not reject CB symbols against stock_basic."""
    ts_root = tmp_path / "ts_lake"
    (ts_root / "hive" / "trade_cal").mkdir(parents=True)
    (ts_root / "hive" / "stock_basic").mkdir(parents=True)
    (ts_root / "hive" / "daily").mkdir(parents=True)
    (ts_root / "hive" / "adj_factor").mkdir(parents=True)
    _write_cal_parquet(
        ts_root / "hive" / "trade_cal" / "trade_cal.parquet", ["20240102", "20240103"]
    )
    pl.DataFrame({"ts_code": ["000001.SZ"]}).write_parquet(
        ts_root / "hive" / "stock_basic" / "stock_basic.parquet"
    )
    (ts_root / "_fetch_state.json").write_text(
        '{"tables":{"trade_cal":{"last_observed_at":"20240110T000000000Z"},'
        '"stock_basic":{"last_observed_at":"20240110T000000000Z"},'
        '"daily":{"last_observed_at":"20240110T000000000Z"},'
        '"adj_factor":{"last_observed_at":"20240110T000000000Z"}}}',
        encoding="utf-8",
    )

    cb_pq = tmp_path / "cb.parquet"
    pl.DataFrame(
        {
            "ts_code": ["110043.SH", "110043.SH"],
            "trade_date": ["20240102", "20240103"],
            "cb_close": [115.0, 116.0],
        }
    ).write_parquet(cb_pq)

    # Both product="stock" (zero datasets bound) and product="calendar" must succeed on CB symbol.
    for product in ("stock", "calendar"):
        cfg = tmp_path / f"cb_{product}.toml"
        cfg.write_text(
            f"""
version = 1
[env]
scope = "research"
[instrument]
symbols = ["110043.SH"]
[data]
calendar_source = "ts_cal"
[data.routes]
"1d" = "cb_ds"
[[data.sources]]
name = "ts_cal"
kind = "tushare"
transport = "FileScan"
[data.sources.params]
root = "{ts_root.as_posix()}"
product = "{product}"
[[data.sources]]
name = "cb_src"
kind = "parquet"
transport = "FileScan"
[data.sources.params]
root = "{cb_pq.as_posix()}"
layout = "1d_panel"
[data.sources.rename]
ts_code = "symbol"
trade_date = "trade_date"
cb_close = "cb_close"
[[data.datasets]]
name = "cb_ds"
source = "cb_src"
frequency = "1d"
partition_keys = []
""",
            encoding="utf-8",
        )
        with alfars.AlfarsLab.from_config(cfg) as lab:
            lab.set_cutoff("2024-01-31")
            lab.set_data_range("2024-01-02", "2024-01-03")
            f = lab.factor.eval("cb_close")
            assert abs(float(f.values[1, 0]) - 115.0) < 1e-12


def test_dx_from_parquet_from_dataframe_strict_toml_and_no_stderr_noise(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """Doc 3: from_parquet, from_dataframe (Polars/Arrow/Pandas), custom fields, TOML & stderr."""
    df_pl = pl.DataFrame(
        {
            "ts_code": ["110043.SH", "110043.SH", "123001.SZ", "123001.SZ"],
            "trade_date": ["20240102", "20240103", "20240102", "20240103"],
            "cb_close": [110.0, 112.0, 120.0, 125.0],
            "conv_prem": [10.0, 12.0, 15.0, 18.0],
            "my_custom_alpha": [0.5, 0.7, -0.3, -0.1],
        }
    )

    # Polars DataFrame constructor
    with alfars.AlfarsLab.from_dataframe(df_pl) as lab:
        lab.set_cutoff("2024-01-31")
        lab.set_data_range("2024-01-02", "2024-01-03")
        f = lab.factor.eval("cb_close + my_custom_alpha")
        out_pl = f.to_polars()
        assert abs(out_pl["110043.SH"][1] - 110.5) < 1e-12

    # PyArrow Table constructor
    tbl_pa = pa.table(
        {
            "ts_code": ["110043.SH", "110043.SH"],
            "trade_date": ["20240102", "20240103"],
            "cb_close": [101.0, 102.0],
        }
    )
    with alfars.AlfarsLab.from_dataframe(tbl_pa) as lab:
        lab.set_cutoff("2024-01-31")
        lab.set_data_range("2024-01-02", "2024-01-03")
        raw = lab.factor.eval_raw("cb_close")
        assert np.allclose(raw["values"][:, 0], [101.0, 102.0])

    # Pandas DataFrame constructor
    df_pd = pd.DataFrame(
        {
            "ts_code": ["110043.SH", "110043.SH"],
            "trade_date": ["20240102", "20240103"],
            "cb_close": [99.0, 100.0],
        }
    )
    with alfars.AlfarsLab.from_dataframe(df_pd) as lab:
        lab.set_cutoff("2024-01-31")
        lab.set_data_range("2024-01-02", "2024-01-03")
        raw = lab.factor.eval_raw("cb_close")
        assert np.allclose(raw["values"][:, 0], [99.0, 100.0])

    # Direct from_parquet constructor on single file
    pq_file = tmp_path / "direct.parquet"
    df_pl.write_parquet(pq_file)
    with alfars.AlfarsLab.from_parquet(pq_file, allow_custom_fields=True) as lab:
        lab.set_cutoff("2024-01-31")
        lab.set_data_range("2024-01-02", "2024-01-03")
        f = lab.factor.eval("cb_close + conv_prem")
        assert abs(f.to_polars()["110043.SH"][1] - 120.0) < 1e-12

    # Ensure zero unconditional RESEARCH_POOL stderr prints
    captured = capfd.readouterr()
    assert "RESEARCH_POOL" not in captured.err

    # Strict fail-closed TOML on unknown keys in [tushare] and [paths]
    for section in ("[tushare]\n__probe = 1\n", "[paths]\n__probe = 1\n"):
        bad_cfg = tmp_path / "bad.toml"
        bad_cfg.write_text(f'version = 1\n[env]\nscope = "research"\n[data]\n{section}')
        with pytest.raises(ValueError, match="unknown field"):
            alfars.AlfarsLab.from_config(bad_cfg)

    # UnsupportedLayout hints accepted layouts
    bad_dir = tmp_path / "bad_layout"
    bad_dir.mkdir()
    (bad_dir / "000001.SZ.parquet").write_bytes(b"")
    bad_layout_cfg = tmp_path / "bad_layout.toml"
    bad_layout_cfg.write_text(
        f"""
version = 1
[env]
scope = "research"
[data]
[[data.sources]]
name = "bad_src"
kind = "parquet"
transport = "FileScan"
[data.sources.params]
root = "{bad_dir.as_posix()}"
[[data.datasets]]
name = "bad_ds"
source = "bad_src"
frequency = "1d"
partition_keys = []
"""
    )
    with pytest.raises(ValueError, match="accepted parquet layouts"):
        alfars.AlfarsLab.from_config(bad_layout_cfg)

    # from_config.__doc__ documents schema
    doc = alfars.AlfarsLab.from_config.__doc__ or ""
    assert "1d_panel" in doc and "calendar_source" in doc and "[[data.sources]]" in doc

    # from_env() universe.define with unknown base does not leak developer paths
    env_lab = alfars.AlfarsLab.from_env()
    with pytest.raises(ValueError) as exc_info:
        env_lab.universe.define("u_cb", base="cb")
    assert "~/" not in str(exc_info.value)
