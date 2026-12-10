"""End-to-end contract, external oracle (SciPy/Polars), and PIT truncation tests for v0.8.0 (AF-038..AF-061).

Synthetic-data discipline: all market panels, event tables, and option/bond inputs in this module
are explicitly constructed mathematical/regression fixtures (never presented as real market evidence),
cross-checked against independent external oracles (SciPy, Polars, NumPy) and physical truncation
invariance (`lab.audit_truncation(..., tol=0.0)`).
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from pathlib import Path
from statistics import NormalDist

import numpy as np
import polars as pl
import pytest

import alfars as al

try:
    from scipy.optimize import brentq as _scipy_brentq
    from scipy.stats import kurtosis as _scipy_kurtosis
    from scipy.stats import norm as _scipy_norm
    from scipy.stats import skew as _scipy_skew
except ImportError:  # CI `uv sync --extra dev --extra interop` omits optional scipy
    _scipy_brentq = None
    _scipy_kurtosis = None
    _scipy_norm = None
    _scipy_skew = None

_STD_NORM = NormalDist()


def _norm_cdf(x: float) -> float:
    return float(_scipy_norm.cdf(x)) if _scipy_norm is not None else _STD_NORM.cdf(x)


def _norm_sf(x: float) -> float:
    return float(_scipy_norm.sf(x)) if _scipy_norm is not None else (1.0 - _STD_NORM.cdf(x))


def _norm_ppf(p: float) -> float:
    return float(_scipy_norm.ppf(p)) if _scipy_norm is not None else _STD_NORM.inv_cdf(p)


def _pop_skew(x: np.ndarray) -> float:
    if _scipy_skew is not None:
        return float(_scipy_skew(x, bias=True))
    d = x - float(np.mean(x))
    m2 = float(np.mean(d * d))
    return float(np.mean(d**3) / (m2**1.5))


def _pop_kurtosis_raw(x: np.ndarray) -> float:
    if _scipy_kurtosis is not None:
        return float(_scipy_kurtosis(x, fisher=False, bias=True))
    d = x - float(np.mean(x))
    m2 = float(np.mean(d * d))
    return float(np.mean(d**4) / (m2 * m2))


def _solve_root(f, lo: float, hi: float, xtol: float = 1e-13) -> float:
    if _scipy_brentq is not None:
        return float(_scipy_brentq(f, lo, hi, xtol=xtol))
    flo = float(f(lo))
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        fmid = float(f(mid))
        if abs(fmid) <= 1e-15 or (hi - lo) <= xtol:
            return mid
        if (flo > 0.0) == (fmid > 0.0):
            lo, flo = mid, fmid
        else:
            hi = mid
    return 0.5 * (lo + hi)

# ---------------------------------------------------------------------------
# Fixture helpers (explicitly synthetic mathematical panels)
# ---------------------------------------------------------------------------


def _trading_dates(start: date, count: int) -> list[date]:
    out: list[date] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def _make_panel_df(
    n_days: int = 80,
    symbols: list[str] | None = None,
    seed: int = 42,
    start: date = date(2024, 1, 2),
) -> tuple[pl.DataFrame, list[date], list[str]]:
    """Build a synthetic multi-symbol OHLCV + auxiliary panel with unsorted input symbols."""
    rng = np.random.default_rng(seed)
    syms = symbols if symbols is not None else ["Z003.SH", "A001.SZ", "M002.SH", "B004.SZ", "C005.SH", "D006.SZ"]
    dates = _trading_dates(start, n_days)
    rows: list[dict[str, object]] = []
    prices = {s: 100.0 + 5.0 * idx for idx, s in enumerate(syms)}
    for t, d in enumerate(dates):
        for idx, s in enumerate(syms):
            # Mild deterministic drift + reproducible noise so factors have signal
            drift = 0.0004 * (idx - len(syms) / 2.0) / max(len(syms), 1)
            ret = drift + float(rng.normal(0.0, 0.015))
            c = max(10.0, prices[s] * (1.0 + ret))
            o = max(10.0, prices[s] * (1.0 + 0.3 * ret))
            v = 0.5 * (o + c)
            h = max(o, c) * 1.01
            lo = min(o, c) * 0.99
            vol = float(1e6 * (1.0 + 0.1 * idx))
            amt = v * vol
            prices[s] = c
            rows.append(
                {
                    "ts_code": s,
                    "trade_date": d,
                    "open": o,
                    "high": h,
                    "low": lo,
                    "close": c,
                    "vwap": v,
                    "volume": vol,
                    "amount": amt,
                    "adj_factor": 1.0,
                    "tradable": True,
                    "is_entry": True,
                    "is_hold": True,
                    "score_raw": float((idx + 1) * 0.5 + 0.1 * math.sin(0.2 * t + idx)),
                }
            )
    return pl.DataFrame(rows), dates, syms


# ---------------------------------------------------------------------------
# AF-038, AF-040, AF-041, AF-055: DataSpec ingestion, glob/file list, YYYY pruning,
# date clamping, and dense multi-shard schema edge cases
# ---------------------------------------------------------------------------


def test_af038_af041_table_source_glob_file_list_yyyy_pruning_and_date_clamping(tmp_path: Path):
    """AF-038 + AF-041: glob pattern, explicit file list, YYYY pruning, weekend data_range clamping & omitted range."""
    df_2023, dates_2023, _ = _make_panel_df(n_days=20, symbols=["A001.SZ", "B002.SH"], seed=1, start=date(2023, 12, 1))
    df_2024, dates_2024, _ = _make_panel_df(n_days=25, symbols=["A001.SZ", "B002.SH"], seed=2, start=date(2024, 1, 2))
    df_2025, _, _ = _make_panel_df(n_days=10, symbols=["A001.SZ", "B002.SH"], seed=3, start=date(2025, 1, 2))

    root = tmp_path / "daily"
    root.mkdir()
    f23 = root / "cb_2023.parquet"
    f24 = root / "cb_2024.parquet"
    f25 = root / "cb_2025.parquet"
    other = root / "ignore_me.parquet"
    df_2023.write_parquet(f23)
    df_2024.write_parquet(f24)
    df_2025.write_parquet(f25)
    # Write a non-matching parquet that would fail schema if scanned
    pl.DataFrame({"bad_col": [1, 2, 3]}).write_parquet(other)

    # 1. Glob matching + YYYY pruning via cutoff=2024-02-05 (f25 must be pruned, other ignored)
    spec_glob = al.DataSpec(primary=al.TableSource(root, glob="cb_*.parquet"))
    assert spec_glob.primary.glob == "cb_*.parquet"
    # AF-041: weekend end date (Saturday 2024-01-20) must clamp to last trading day <= 2024-01-20
    lab_glob = al.AlfarsLab.from_data_spec(
        spec_glob,
        cutoff="2024-02-05",
        data_range=("2023-12-01", "2024-01-20"),
    )
    panel = lab_glob.data.panel(fields=["close"])
    assert panel["dates"][-1] <= "2024-01-20"
    assert panel["dates"][-1] == "2024-01-19"
    lab_glob.close()

    # 2. Explicit file list + omitted data_range (AF-041 default covers full available calendar)
    spec_list = al.DataSpec(primary=al.TableSource([f23, f24]))
    lab_list = al.AlfarsLab.from_data_spec(spec_list, cutoff=dates_2024[-1].isoformat())
    panel_all = lab_list.data.panel(fields=["close"])
    assert panel_all["dates"][0] == dates_2023[0].isoformat()
    assert panel_all["dates"][-1] == dates_2024[-1].isoformat()
    lab_list.close()


def test_af040_af046_custom_key_rename_and_non_price_foreign_asset(tmp_path: Path):
    """AF-040 + AF-046: custom TableSource key/date_col, Stage-2 rename semantics, non-price ForeignAsset, executor coord errors."""
    dates = _trading_dates(date(2024, 1, 2), 25)
    # Primary uses non-default key/date_col and custom raw column `amt_k`
    prim_rows = []
    for t, d in enumerate(dates):
        for idx, code in enumerate(["B002.SH", "A001.SZ"]):
            px = 100.0 + t * (0.2 + 0.1 * idx)
            prim_rows.append(
                {
                    "bond_code": code,
                    "dt": d,
                    "stk_code": f"STK{idx}",
                    "open": px,
                    "high": px * 1.01,
                    "low": px * 0.99,
                    "close": px,
                    "vwap": px,
                    "volume": 1000.0,
                    "amt_k": 50.0 + t,
                    "adj_factor": 1.0,
                }
            )
    prim_path = tmp_path / "prim.parquet"
    pl.DataFrame(prim_rows).write_parquet(prim_path)

    # Non-price ForeignAsset table (NO open/high/low/close/vwap/volume columns!)
    fa_rows = [
        {"stk_code": f"STK{idx}", "trade_date": d, "credit_spread": 0.02 + 0.001 * idx + 0.0001 * t}
        for t, d in enumerate(dates)
        for idx in range(2)
    ]
    fa_path = tmp_path / "fa_non_price.parquet"
    pl.DataFrame(fa_rows).write_parquet(fa_path)

    spec = al.DataSpec(
        primary=al.TableSource(prim_path, key="bond_code", date_col="dt"),
        derived={"amount_yuan": "amt_k * 1000.0"},
        foreign_assets={
            "issuer": al.ForeignAsset(
                data=al.DataSpec(primary=al.TableSource(fa_path, key="stk_code", date_col="trade_date")),
                foreign_key="stk_code",
                target_key="stk_code",
                project_fields={"spread": "credit_spread"},
            )
        },
        aliases={"amount_yuan": "amount"},
    )
    lab = al.AlfarsLab.from_data_spec(spec, cutoff=dates[-1].isoformat())
    panel = lab.data.panel(fields=["amount", "spread"])
    assert panel["codes"] == ["A001.SZ", "B002.SH"]
    # Verify unit conversion in derived survived Stage-2 alias
    assert np.isclose(panel["amount"][0, 0], 50_000.0)
    # Verify non-price ForeignAsset projected cleanly (both bare alias and ns.field Expr syntax)
    assert np.isfinite(panel["spread"]).all()
    f_ns = lab.factor.eval_raw("issuer.spread")
    assert np.allclose(f_ns["values"], panel["spread"])
    lab.close()

    # AF-046: executor error enriches (t, i) with [date=YYYY-MM-DD, symbol=<code>, field=<exec>]
    bad_rows = []
    for t, d in enumerate(dates):
        for idx, code in enumerate(["A001.SZ", "B002.SH"]):
            px = 100.0 + t + 10.0 * idx
            is_bad = t == 10 and code == "B002.SH"
            bad_rows.append(
                {
                    "ts_code": code,
                    "trade_date": d,
                    "open": px,
                    "high": px,
                    "low": px,
                    "close": px,
                    "vwap": 0.0 if is_bad else px,
                    "volume": 1000.0,
                    "amount": 0.0 if is_bad else 1000.0 * px,
                    "adj_factor": 1.0,
                }
            )
    lab_bad = al.AlfarsLab.from_dataframe(
        pl.DataFrame(bad_rows),
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )
    W_bad = np.full((len(dates), 2), 0.5)
    W_bad[0, :] = 0.0
    with pytest.raises((ValueError, RuntimeError, al.AlfarsError)) as exc_info:
        lab_bad.backtest(
            W_bad,
            dates=[d.isoformat() for d in dates],
            codes=["A001.SZ", "B002.SH"],
            mode="long_only",
            execution="vwap",
            tradable=False,
        )
    err_msg = str(exc_info.value)
    assert dates[10].isoformat() in err_msg, err_msg
    assert "B002.SH" in err_msg, err_msg
    assert "vwap" in err_msg, err_msg
    lab_bad.close()


def test_af055_dense_table_join_multi_shard_and_empty_shard(tmp_path: Path):
    """AF-055: TableJoin(fields=None) scans all shards (not only shard 0) and tolerates 0-col/Null shards."""
    dates = _trading_dates(date(2024, 1, 2), 10)
    prim_rows = [
        {
            "ts_code": code,
            "trade_date": d,
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "vwap": 100.0,
            "volume": 1000.0,
            "amount": 100_000.0,
            "adj_factor": 1.0,
        }
        for d in dates
        for code in ["A001.SZ", "B002.SH"]
    ]
    prim_path = tmp_path / "prim.parquet"
    pl.DataFrame(prim_rows).write_parquet(prim_path)

    side_dir = tmp_path / "side_shards"
    side_dir.mkdir()
    # Shard 0: empty 0-column parquet!
    pl.DataFrame().write_parquet(side_dir / "part_00.parquet")
    # Shard 1: first 5 days with Null dtype column `extra_col`
    pl.DataFrame(
        {
            "ts_code": ["A001.SZ"] * 5,
            "trade_date": dates[:5],
            "side_metric": [1.0, 2.0, 3.0, 4.0, 5.0],
            "extra_col": [None] * 5,
        }
    ).write_parquet(side_dir / "part_01.parquet")
    # Shard 2: next 5 days with Float64 `extra_col`
    pl.DataFrame(
        {
            "ts_code": ["A001.SZ"] * 5,
            "trade_date": dates[5:],
            "side_metric": [6.0, 7.0, 8.0, 9.0, 10.0],
            "extra_col": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    ).write_parquet(side_dir / "part_02.parquet")

    spec = al.DataSpec(
        primary=prim_path,
        joins=[al.TableJoin(side_dir, on=("ts_code", "trade_date"), fields=None)],
    )
    lab = al.AlfarsLab.from_data_spec(spec, cutoff=dates[-1].isoformat())
    panel = lab.data.panel(fields=["side_metric", "extra_col"])
    a_idx = panel["codes"].index("A001.SZ")
    assert np.allclose(panel["side_metric"][:, a_idx], np.arange(1.0, 11.0))
    assert np.isnan(panel["extra_col"][:5, a_idx]).all()
    assert np.allclose(panel["extra_col"][5:, a_idx], [10.0, 20.0, 30.0, 40.0, 50.0])
    lab.close()


# ---------------------------------------------------------------------------
# AF-044, AF-052, AF-053, AF-054: PIT joins (order_by, weekend leak fix sparse+dense,
# EventAggJoin, left_on/right_on) + Polars oracle + truncation invariance tol=0.0
# ---------------------------------------------------------------------------


def test_af044_af052_af053_af054_pit_joins_oracle_and_truncation(tmp_path: Path):
    """AF-044 + AF-052 + AF-053 + AF-054: Polars parity (atol=0) + physical truncation invariance (tol=0.0)."""
    # 30 trading days starting Monday 2024-01-08
    dates = _trading_dates(date(2024, 1, 8), 30)
    syms = ["A001.SZ", "B002.SH", "C003.SZ"]
    prim_rows = []
    for t, d in enumerate(dates):
        for idx, s in enumerate(syms):
            px = 100.0 + 0.5 * t + idx
            prim_rows.append(
                {
                    "ts_code": s,
                    "issuer_id": f"ISS_{idx}",
                    "trade_date": d,
                    "open": px,
                    "high": px,
                    "low": px,
                    "close": px,
                    "vwap": px,
                    "volume": 1000.0,
                    "amount": 1000.0 * px,
                    "adj_factor": 1.0,
                }
            )
    prim_path = tmp_path / "prim.parquet"
    pl.DataFrame(prim_rows).write_parquet(prim_path)

    # AF-044 + AF-052: Weekend announcement (Saturday 2024-01-13) + same-day tie-breaking via order_by
    # 2024-01-12 is Friday, 2024-01-13 is Saturday, 2024-01-15 is Monday!
    asof_df = pl.DataFrame(
        {
            "issuer_key": ["ISS_0", "ISS_0", "ISS_0", "ISS_1"],
            "ann_date": [date(2024, 1, 9), date(2024, 1, 9), date(2024, 1, 13), date(2024, 1, 14)],
            "end_date": [date(2023, 12, 31), date(2023, 9, 30), date(2024, 3, 31), date(2024, 3, 31)],
            "eps": [2.5, 1.0, 9.9, 7.7],
        }
    )
    asof_path = tmp_path / "asof.parquet"
    asof_df.write_parquet(asof_path)

    # AF-044 DateAsofJoin order_by
    macro_df = pl.DataFrame(
        {
            "ann_date": [date(2024, 1, 10), date(2024, 1, 10), date(2024, 1, 13)],
            "rev_seq": [2, 1, 1],
            "macro_idx": [102.0, 101.0, 105.0],
        }
    )
    macro_path = tmp_path / "macro.parquet"
    macro_df.write_parquet(macro_path)

    # AF-053 + AF-054: EventAggJoin with asymmetric keys by=("issuer_id", "issuer_key")
    ev_df = pl.DataFrame(
        {
            "issuer_key": ["ISS_0", "ISS_0", "ISS_0", "ISS_0", "ISS_1"],
            "ann_date": [
                date(2024, 1, 8),
                date(2024, 1, 10),
                date(2024, 1, 13),  # Saturday -> must not appear on Friday 2024-01-12!
                date(2024, 1, 25),
                date(2024, 1, 11),
            ],
            "amount_ev": [10.0, 20.0, 30.0, 40.0, 5.0],
            "cat_ev": ["X", "Y", "X", "Z", "X"],
        }
    )
    ev_path = tmp_path / "events.parquet"
    ev_df.write_parquet(ev_path)

    spec = al.DataSpec(
        primary=prim_path,
        joins=[
            al.AsofJoin(
                asof_path,
                left_on="issuer_id",
                right_on="issuer_key",
                event_date="ann_date",
                order_by="end_date",
                fields=["eps"],
            ),
            al.DateAsofJoin(
                macro_path,
                event_date="ann_date",
                order_by="rev_seq",
                fields=["macro_idx"],
            ),
            al.EventAggJoin(
                ev_path,
                by=("issuer_id", "issuer_key"),
                event_date="ann_date",
                window_days=10,
                aggs={
                    "ev_cnt": "count",
                    "ev_sum": ("amount_ev", "sum"),
                    "ev_mean": ("amount_ev", "mean"),
                    "ev_med": ("amount_ev", "median"),
                    "ev_min": ("amount_ev", "min"),
                    "ev_max": ("amount_ev", "max"),
                    "ev_last": ("amount_ev", "last"),
                    "ev_nuniq": ("cat_ev", "n_unique"),
                },
            ),
            al.EventAggJoin(
                ev_path,
                left_on="issuer_id",
                right_on="issuer_key",
                event_date="ann_date",
                window_days=None,
                aggs={"ev_cum_sum": ("amount_ev", "sum")},
            ),
        ],
    )
    lab = al.AlfarsLab.from_data_spec(spec, cutoff=dates[-1].isoformat())
    panel = lab.data.panel(
        fields=["eps", "macro_idx", "ev_cnt", "ev_sum", "ev_mean", "ev_med", "ev_min", "ev_max", "ev_last", "ev_nuniq", "ev_cum_sum"]
    )
    date_to_t = {d: i for i, d in enumerate(panel["dates"])}
    a0 = panel["codes"].index("A001.SZ")
    b1 = panel["codes"].index("B002.SH")

    # AF-044: On 2024-01-09 tie, order_by="end_date" selects 2023-12-31 (eps=2.5, not 1.0)
    assert panel["eps"][date_to_t["2024-01-09"], a0] == 2.5
    # AF-044 DateAsofJoin: On 2024-01-10 tie, order_by="rev_seq" selects rev_seq=2 (102.0)
    assert panel["macro_idx"][date_to_t["2024-01-10"], a0] == 102.0

    # AF-052: Weekend 2024-01-13 MUST NOT leak back to Friday 2024-01-12!
    assert panel["eps"][date_to_t["2024-01-12"], a0] == 2.5
    assert np.isnan(panel["eps"][date_to_t["2024-01-12"], b1])
    assert panel["macro_idx"][date_to_t["2024-01-12"], a0] == 102.0
    # Appears on Monday 2024-01-15
    assert panel["eps"][date_to_t["2024-01-15"], a0] == 9.9
    assert panel["eps"][date_to_t["2024-01-15"], b1] == 7.7
    assert panel["macro_idx"][date_to_t["2024-01-15"], a0] == 105.0

    # AF-053: Verify rolling 10-day and cumulative aggregations against exact Polars/Python oracle
    # On Friday 2024-01-12: events <= 2024-01-12 in [2024-01-02, 2024-01-12] are [10, 20] (NOT Saturday 30!)
    t_fri = date_to_t["2024-01-12"]
    assert panel["ev_cnt"][t_fri, a0] == 2.0
    assert panel["ev_sum"][t_fri, a0] == 30.0
    assert panel["ev_mean"][t_fri, a0] == 15.0
    assert panel["ev_med"][t_fri, a0] == 15.0
    assert panel["ev_min"][t_fri, a0] == 10.0
    assert panel["ev_max"][t_fri, a0] == 20.0
    assert panel["ev_last"][t_fri, a0] == 20.0
    assert panel["ev_nuniq"][t_fri, a0] == 2.0
    assert panel["ev_cum_sum"][t_fri, a0] == 30.0

    # On Monday 2024-01-15: Saturday 30 enters -> [10, 20, 30]
    t_mon = date_to_t["2024-01-15"]
    assert panel["ev_cnt"][t_mon, a0] == 3.0
    assert panel["ev_sum"][t_mon, a0] == 60.0
    assert panel["ev_med"][t_mon, a0] == 20.0
    assert panel["ev_nuniq"][t_mon, a0] == 2.0  # {"X", "Y"}

    # On 2024-01-25: window_days=10 keeps [2024-01-15..2024-01-25] -> only 40 (since 2024-01-13 is 12 days ago!)
    t_25 = date_to_t["2024-01-25"]
    assert panel["ev_cnt"][t_25, a0] == 1.0
    assert panel["ev_sum"][t_25, a0] == 40.0
    # Cumulative keeps all 4 events: 10+20+30+40 = 100
    assert panel["ev_cum_sum"][t_25, a0] == 100.0

    # Physical future-truncation invariance audit (tol=0.0) across Friday 2024-01-12!
    pipe = al.Pipeline(factors={"eps_f": "eps", "ev_sum_f": "ev_sum", "ev_cum_f": "ev_cum_sum"})
    audit = lab.audit_truncation(pipe, trunc_dates=["2024-01-12", "2024-01-19"], tol=0.0)
    assert audit.passed, audit.per_date
    assert audit.max_abs_diff == 0.0
    lab.close()


def test_af052_dense_path_weekend_no_backward_leak(tmp_path: Path):
    """AF-052 dense threshold (>= 50_000 rows): weekend event MUST NOT leak back to Friday."""
    dates = _trading_dates(date(2024, 1, 8), 25)  # 25 * 2100 = 52_500 rows (> 50k dense trigger)
    n_syms = 2100
    syms = [f"S{i:04d}.SZ" for i in range(n_syms)]
    # Build primary quickly via Polars cross-join
    prim = (
        pl.DataFrame({"trade_date": dates})
        .join(pl.DataFrame({"ts_code": syms}), how="cross")
        .with_columns(
            pl.lit(100.0).alias("open"),
            pl.lit(101.0).alias("high"),
            pl.lit(99.0).alias("low"),
            pl.lit(100.0).alias("close"),
            pl.lit(100.0).alias("vwap"),
            pl.lit(1000.0).alias("volume"),
            pl.lit(100_000.0).alias("amount"),
            pl.lit(1.0).alias("adj_factor"),
        )
    )
    prim_path = tmp_path / "dense_prim.parquet"
    prim.write_parquet(prim_path)

    asof_df = pl.DataFrame(
        {
            "ts_code": ["S0000.SZ", "S0000.SZ"],
            "ann_date": [date(2024, 1, 9), date(2024, 1, 13)],  # Saturday!
            "rating_val": [1.0, 9.0],
        }
    )
    asof_path = tmp_path / "dense_asof.parquet"
    asof_df.write_parquet(asof_path)

    spec = al.DataSpec(
        primary=prim_path,
        joins=[al.AsofJoin(asof_path, by="ts_code", event_date="ann_date", fields=["rating_val"])],
    )
    lab = al.AlfarsLab.from_data_spec(spec, cutoff=dates[-1].isoformat())
    panel = lab.data.panel(codes=["S0000.SZ"], fields=["rating_val"])
    d2t = {d: i for i, d in enumerate(panel["dates"])}
    assert panel["rating_val"][d2t["2024-01-12"], 0] == 1.0  # Friday: MUST NOT be 9.0!
    assert panel["rating_val"][d2t["2024-01-15"], 0] == 9.0  # Monday: 9.0 arrives!
    lab.close()


# ---------------------------------------------------------------------------
# AF-050 & AF-051: Pricing ops (bs_implied_vol & bond_ytm) — Stage 1 & Stage 2
# cross-checked against SciPy oracle
# ---------------------------------------------------------------------------


def _scipy_bs_price(s: float, k: float, t: float, r: float, sigma: float, is_call: bool) -> float:
    srt = sigma * math.sqrt(t)
    d1 = (math.log(s / k) + (r + 0.5 * sigma * sigma) * t) / srt
    d2 = d1 - srt
    disc = math.exp(-r * t)
    if is_call:
        return s * _norm_cdf(d1) - k * disc * _norm_cdf(d2)
    return k * disc * _norm_cdf(-d2) - s * _norm_cdf(-d1)


def _scipy_bond_ytm_annual(price: float, t: float, redemption: float, avg_coupon: float) -> float:
    """Independent SciPy brentq oracle matching annual-coupon discrete-compounding bond PV."""
    m = math.ceil(t)
    t0 = t - (m - 1)

    def f(y: float) -> float:
        r_c = math.log1p(y)
        pv = redemption * math.exp(-r_c * t)
        if avg_coupon > 0.0:
            for j in range(m):
                pv += avg_coupon * math.exp(-r_c * (t0 + j))
        return pv - price

    return _solve_root(f, -0.95, 50.0, xtol=1e-13)


def test_af050_af051_pricing_ops_stage1_and_stage2_scipy_oracle(tmp_path: Path):
    """AF-050 + AF-051: bs_implied_vol & bond_ytm match SciPy in BOTH Stage-1 DataSpec and Stage-2 Expr."""
    dates = _trading_dates(date(2024, 1, 2), 10)
    # Construct diverse European call option & bond cases across symbols
    cases = [
        # (sym, spot, strike, T, r, true_iv, bond_px, remain_y, redemp, coupon)
        ("A001", 100.0, 100.0, 1.0, 0.03, 0.25, 95.0, 3.0, 106.0, 1.5),   # ATM call + discount bond
        ("B002", 120.0, 100.0, 0.5, 0.02, 0.40, 112.0, 4.5, 110.0, 2.0),  # ITM call + premium bond
        ("C003", 80.0, 100.0, 2.0, 0.04, 0.35, 85.0, 2.5, 100.0, 0.0),    # OTM call + zero-coupon bond
        ("D004", 95.0, 100.0, 1.5, 0.03, 0.65, 105.0, 1.0, 105.0, 0.5),   # High-vol call
        ("E005", 100.0, 100.0, 1.0, 0.03, float("nan"), 100.0, 0.0, 105.0, 1.0),  # invalid inputs -> NaN
    ]
    rows = []
    for d in dates:
        for sym, s, k, t_opt, r, true_iv, bpx, rem_y, redemp, cpn in cases:
            opt_px = (
                _scipy_bs_price(s, k, t_opt, r, true_iv, True)
                if math.isfinite(true_iv)
                else 0.01  # below intrinsic / invalid edge
            )
            rows.append(
                {
                    "ts_code": sym,
                    "trade_date": d,
                    "open": bpx,
                    "high": bpx,
                    "low": bpx,
                    "close": bpx,
                    "vwap": bpx,
                    "volume": 1000.0,
                    "amount": 1000.0 * bpx,
                    "adj_factor": 1.0,
                    "opt_price": opt_px,
                    "spot": s,
                    "strike": k,
                    "t_opt": t_opt,
                    "rf": r,
                    "remain_years": rem_y,
                    "redemption": redemp,
                    "avg_coupon": cpn,
                }
            )
    p = tmp_path / "pricing.parquet"
    pl.DataFrame(rows).write_parquet(p)

    spec = al.DataSpec(
        primary=p,
        derived={
            "s1_iv": "bs_implied_vol(opt_price, spot, strike, rf, t_opt)",
            "s1_ytm_ann": "bond_ytm(close, remain_years, redemption, avg_coupon)",
            "s1_ytm_cont": "bond_ytm(close, remain_years, redemption, avg_coupon, 1.0)",
        },
    )
    lab = al.AlfarsLab.from_data_spec(spec, cutoff=dates[-1].isoformat())
    panel = lab.data.panel(fields=["s1_iv", "s1_ytm_ann", "s1_ytm_cont"])
    f_iv = lab.factor.eval_raw("bs_implied_vol(opt_price, spot, strike, rf, t_opt)")
    f_ytm_ann = lab.factor.eval_raw("bond_ytm(close, remain_years, redemption, avg_coupon)")
    f_ytm_cont = lab.factor.eval_raw("bond_ytm(close, remain_years, redemption, avg_coupon, 1.0)")

    for idx, (sym, s, k, t_opt, r, true_iv, bpx, rem_y, redemp, cpn) in enumerate(cases):
        if math.isfinite(true_iv):
            assert abs(panel["s1_iv"][0, idx] - true_iv) < 1e-6, f"Stage1 IV mismatch for {sym}"
            assert abs(f_iv["values"][0, idx] - true_iv) < 1e-6, f"Stage2 IV mismatch for {sym}"
            assert abs(panel["s1_iv"][0, idx] - f_iv["values"][0, idx]) < 1e-12
        else:
            assert math.isnan(panel["s1_iv"][0, idx]) and math.isnan(f_iv["values"][0, idx])

        if rem_y > 0.0:
            oracle_ann = _scipy_bond_ytm_annual(bpx, rem_y, redemp, cpn)
            oracle_cont = math.log1p(oracle_ann)
            assert abs(panel["s1_ytm_ann"][0, idx] - oracle_ann) < 1e-8
            assert abs(f_ytm_ann["values"][0, idx] - oracle_ann) < 1e-8
            assert abs(panel["s1_ytm_cont"][0, idx] - oracle_cont) < 1e-8
            assert abs(f_ytm_cont["values"][0, idx] - oracle_cont) < 1e-8
            if cpn == 0.0:
                # Zero-coupon continuous YTM must equal ln(R/P)/T identically
                exact_zc = math.log(redemp / bpx) / rem_y
                assert abs(panel["s1_ytm_cont"][0, idx] - exact_zc) < 1e-10
        else:
            assert math.isnan(panel["s1_ytm_ann"][0, idx]) and math.isnan(f_ytm_ann["values"][0, idx])
    lab.close()


# ---------------------------------------------------------------------------
# AF-042, AF-049, AF-059, AF-060: Optimizer overlay, hysteresis + hard exit,
# zero-dust KKT & QP, and rebalance cadence
# ---------------------------------------------------------------------------


def test_af042_af049_af060_opt_overlay_hysteresis_and_cadence():
    """AF-042 + AF-049 + AF-060: time-varying target_sum/all-cash, Hold+max_weight hysteresis/hard-exit, rebalance_every."""
    df, dates, _ = _make_panel_df(n_days=40, symbols=["A001", "B002", "C003", "D004", "E005"], seed=7)
    # Craft entry/hold hysteresis on A001:
    # t=0..9: in U_entry & U_hold
    # t=10..19: dropped from U_entry (still in U_hold) -> Hold keeps position!
    # t=20..39: dropped from U_hold (max_weight -> 0.0) -> IMMEDIATE hard exit!
    d10 = dates[10]
    d20 = dates[20]
    df = df.with_columns(
        pl.when((pl.col("ts_code") == "A001") & (pl.col("trade_date") >= d10))
        .then(False)
        .otherwise(True)
        .alias("is_entry"),
        pl.when((pl.col("ts_code") == "A001") & (pl.col("trade_date") >= d20))
        .then(False)
        .otherwise(True)
        .alias("is_hold"),
        # Make A001 top alpha initially so it definitely enters on t=0..9
        pl.when(pl.col("ts_code") == "A001")
        .then(10.0)
        .otherwise(pl.col("score_raw"))
        .alias("score_raw"),
    )
    lab = al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )
    lab.universe.register(
        al.UniverseSpec("U_entry", "is_entry > 0.5"),
        al.UniverseSpec("U_hold", "is_hold > 0.5"),
    )
    sig = lab.factor.eval("score_raw")

    # 1. AF-049: mask="U_entry" + disqualified_policy="hold" + max_weight="where(U_hold, 0.30, 0.0)"
    spec_hyst = al.BookSpec(
        solver="kkt",
        mask="U_entry",
        disqualified_policy="hold",
        max_weight="where(is_hold > 0.5, 0.30, 0.0)",
        turnover_l1=0.01,
    )
    opt_hyst = lab.opt.optimize(sig, optimizer=spec_hyst)  # also tests AF-045 optimizer= alias!
    w = opt_hyst.values
    a0 = opt_hyst.symbols.index("A001")
    # Lagged factor: bar t=10 is executed at row t=11; check well inside each regime:
    assert w[5, a0] > 0.15, "A001 should enter during U_entry window"
    assert w[15, a0] > 0.05, "AF-049: A001 must be held (not force-exited) when only dropped from U_entry"
    assert w[15, a0] <= 0.30 + 1e-9
    assert w[25, a0] == 0.0, "AF-049: A001 must immediately force-exit to 0.0 when max_weight becomes 0.0!"

    # 2. AF-042: Time-varying target_sum (Sequence + Mapping) with exact 0.0 all-cash days on both KKT and QP
    ts_map = {d.isoformat(): (0.0 if 12 <= t <= 16 else 0.75) for t, d in enumerate(dates)}
    for solver_name in ("kkt", "qp"):
        opt_cash = lab.opt.optimize(
            sig,
            spec=al.BookSpec(solver=solver_name, max_weight=0.35, target_sum=ts_map),
        )
        row_sums = opt_cash.values.sum(axis=1)
        assert np.allclose(row_sums[12:17], 0.0, atol=1e-9), f"{solver_name} all-cash failed"
        assert np.allclose(row_sums[20:], 0.75, atol=1e-6), f"{solver_name} dynamic target_sum failed"

    # 3. AF-060: rebalance_every=5 + off-rebalance hard exit + lab.backtest(optimizer=..., rebalance_every=5)
    spec_cad = al.BookSpec(
        solver="kkt",
        mask="U_entry",
        disqualified_policy="hold",
        max_weight="where(is_hold > 0.5, 0.30, 0.0)",
        rebalance_every=5,
        rebalance_anchor=dates[0].isoformat(),
    )
    opt_cad = lab.opt.optimize(sig, spec=spec_cad)
    # Even if t=21 is an off-rebalance day (21 % 5 != 0), hard risk exit (max_weight == 0) must zero A001 immediately!
    assert opt_cad.values[21, a0] == 0.0, "AF-060: off-rebalance day must still execute hard risk exit"
    bt_daily = lab.backtest(sig, optimizer=al.BookSpec(max_weight=0.30, rebalance_every=1), tradable=False)
    bt_weekly = lab.backtest(sig, optimizer=al.BookSpec(max_weight=0.30), rebalance_every=5, tradable=False)
    assert bt_weekly["summary"]["avg_daily_turnover_2way"] < bt_daily["summary"]["avg_daily_turnover_2way"]
    lab.close()


def test_af059_zero_dust_full_deployment_kkt_and_qp():
    """AF-059: 25-asset signal flip under min_pos_weight=0.04 & max_turnover_1way=0.25 -> zero dust & sum(w)>=0.99."""
    syms = [f"A{i:02d}" for i in range(25)]
    df, dates, _ = _make_panel_df(n_days=25, symbols=syms, seed=99)
    # Signal flips cleanly halfway through to trigger binding turnover + min_pos_weight
    flip_date = dates[10]
    sym_rank = {s: float(i) for i, s in enumerate(syms)}
    df = df.with_columns(
        pl.when(pl.col("trade_date") < flip_date)
        .then(pl.col("ts_code").replace_strict(sym_rank))
        .otherwise(24.0 - pl.col("ts_code").replace_strict(sym_rank))
        .alias("flip_sig")
    )
    lab = al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )
    sig = lab.factor.eval("flip_sig")
    for solver_name in ("kkt", "qp"):
        res = lab.opt.optimize(
            sig,
            spec=al.BookSpec(
                solver=solver_name,
                alpha_transform="zscore",
                max_weight=0.12,
                min_pos_weight=0.04,
                max_turnover_1way=0.25,
                target_sum=1.0,
            ),
        )
        W = res.values[2:]  # skip lag row
        dust_mask = (W > 1e-9) & (W < 0.04 - 1e-9)
        assert not dust_mask.any(), f"{solver_name} produced dust weights: {W[dust_mask]}"
        row_sums = W.sum(axis=1)
        assert (row_sums >= 0.99).all(), f"{solver_name} under-deployed: min sum={row_sums.min()}"
    lab.close()


# ---------------------------------------------------------------------------
# AF-047, AF-056, AF-057, AF-058: Label-free LinearSpec, max_feature_weight,
# canonical symbol order, and type-isolated lab.predict_live + LookaheadError
# ---------------------------------------------------------------------------


def test_af047_af056_af057_af058_linear_pipeline_canonical_order_and_predict_live():
    """AF-047 + AF-056 + AF-057 + AF-058: label-free models, bounded simplex, sorted symbols, live_predict & LookaheadError."""
    df, dates, raw_syms = _make_panel_df(n_days=65, seed=123)
    sorted_syms = sorted(raw_syms)
    assert raw_syms != sorted_syms  # prove input was genuinely unsorted

    lab = al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )
    panel = lab.data.panel(fields=["close"])
    assert panel["codes"] == sorted_syms

    # AF-057: Factor.symbols, Factor.codes, eval_raw, StratLinearResearch, StratPreview, OptResult all sorted identically
    f1 = lab.factor.eval("close / ts_mean(close, 5) - 1.0")
    assert f1.symbols == sorted_syms
    assert f1.codes == sorted_syms
    assert f1.lag_sessions == 1
    raw = lab.factor.eval_raw("close")
    assert raw["codes"] == sorted_syms

    f2_prev = lab.factor.eval("score_raw")
    prev = lab.strat.preview({"a": f1, "b": f2_prev})
    assert prev.symbols == sorted_syms

    # AF-047: label-free equal_weight and custom weights inside Pipeline + BlendSpec without fit_window!
    pipe_lf = al.Pipeline(
        factors={"f1": "close / ts_mean(close, 5) - 1.0", "f2": "score_raw"},
        models={
            "eq": al.LinearSpec(model="equal_weight", label=None, feature_transform="cs_rank"),
            "fixed": al.LinearSpec(weights={"f1": 0.3, "f2": 0.7}, label=None, feature_transform="cs_rank"),
        },
        blend=al.BlendSpec(method="rank_average", weights={"eq": 0.5, "fixed": 0.5}),
        optimizer=al.BookSpec(max_weight=0.35),
    )
    run_lf = lab.run_pipeline(
        pipe_lf,
        inference_window=(dates[10].isoformat(), dates[-1].isoformat()),
        run_backtest=False,
    )
    assert run_lf.models["eq"].symbols == sorted_syms
    assert run_lf.opt.symbols == sorted_syms

    # AF-056: positive + l1_normalize + min_feature_weight / max_feature_weight bounded simplex
    f2 = lab.factor.eval("score_raw")
    f3 = lab.factor.eval("ts_std(close, 5)")
    f4 = lab.factor.eval("volume / ts_mean(volume, 5)")
    lin_bounded = lab.strat.research_linear(
        {"f1": f1, "f2": f2, "f3": f3, "f4": f4},
        model="ridge",
        alpha=1.0,
        label="fwd_ret(close, 5)",
        fit_window=(dates[5].isoformat(), dates[30].isoformat()),
        inference_window=(dates[31].isoformat(), dates[-1].isoformat()),
        positive=True,
        l1_normalize=True,
        min_feature_weight=0.10,
        max_feature_weight=0.40,
    )
    assert lin_bounded.symbols == sorted_syms
    for w_rec in lin_bounded.windows:
        raw_coefs = w_rec["coefficients"]
        coef_vals = list(raw_coefs.values()) if isinstance(raw_coefs, dict) else raw_coefs
        coefs = np.array(coef_vals, dtype=float)
        assert np.all(coefs >= 0.10 - 1e-7) and np.all(coefs <= 0.40 + 1e-7), coefs
        assert abs(coefs.sum() - 1.0) < 1e-6, coefs

    # AF-056: infeasible max_feature_weight (4 * 0.20 = 0.80 < 1.0) must fail closed with ValueError
    with pytest.raises(ValueError):
        lab.strat.research_linear(
            {"f1": f1, "f2": f2, "f3": f3, "f4": f4},
            model="ridge",
            alpha=1.0,
            label="fwd_ret(close, 5)",
            fit_window=(dates[5].isoformat(), dates[30].isoformat()),
            inference_window=(dates[31].isoformat(), dates[-1].isoformat()),
            positive=True,
            l1_normalize=True,
            max_feature_weight=0.20,
        )

    # AF-058: lab.predict_live returns LivePrediction(lag_sessions=0, for_execution_session="next_open")
    # matching unlagged bar-T factor value (NOT lagged bar T-1!)
    pipe_live = al.Pipeline(
        factors={"f_close": "close"},
        optimizer=al.BookSpec(max_weight=0.35),
    )
    live = lab.predict_live(pipe_live)
    assert isinstance(live, al.LivePrediction)
    assert live.lag_sessions == 0
    assert live.for_execution_session == "next_open"
    assert live.as_of_date == dates[-1].isoformat()
    assert live.symbols == sorted_syms
    # Verify unlagged bar-T close matches panel["close"][-1] (NOT panel["close"][-2]!)
    assert np.allclose(live.signal, panel["close"][-1], atol=1e-12)
    assert not np.allclose(live.signal, panel["close"][-2], atol=1e-6)
    assert live.target_weights is not None
    assert abs(float(np.sum(live.target_weights)) - 1.0) < 1e-6
    assert len(live.to_polars()) == len(sorted_syms)
    assert len(live.to_pandas()) == len(sorted_syms)

    # AF-058: Structural anti-lookahead guard — LivePrediction MUST raise LookaheadError in historical APIs
    with pytest.raises(al.LookaheadError):
        lab.backtest(live)
    with pytest.raises(al.LookaheadError):
        lab.backtest_quantiles(live)
    with pytest.raises(al.LookaheadError):
        lab.backtest_quantiles_many({"live": live})
    with pytest.raises(al.LookaheadError):
        lab.opt.optimize(live)

    lab.close()


# ---------------------------------------------------------------------------
# AF-043, AF-045, AF-048, AF-061: Benchmark mask, UX sugar, Multiple Testing
# (BH-FDR / DSR / CSCV-PBO), and PM 4-layer Tearsheet + SciPy Oracle
# ---------------------------------------------------------------------------


def test_af043_af045_af048_af061_ergonomics_multiple_testing_and_pm_tearsheet_oracle():
    """AF-043 + AF-045 + AF-048 + AF-061: benchmark(mask), eval_many->quantiles, BH/DSR/PBO & PM tearsheet SciPy oracle."""
    df, dates, _ = _make_panel_df(n_days=90, seed=2024)
    lab = al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )
    lab.universe.register(al.UniverseSpec("U_tradable", "tradable > 0.5"))

    # AF-043: lab.benchmark("U_tradable")
    bm = lab.benchmark("U_tradable")
    assert len(bm["nav"]) == len(dates)
    assert np.isfinite(bm["nav"]).all() and bm["nav"][-1] > 0.0

    # AF-045 + AF-048: eval_many -> backtest_quantiles_many auto-unwrap + top_* + p_value/bh_q + "groups" alias
    many = lab.factor.eval_many({"mom": "close / ts_mean(close, 5) - 1.0", "raw": "score_raw"})
    qcoll = lab.backtest_quantiles_many(many, groups=3, tradable=False)
    assert "groups" in qcoll["mom"]
    qsum = qcoll.summary_table()
    for col in ("top_ann_ret", "top_sharpe", "top_mdd", "p_value", "bh_q"):
        assert col in qsum.columns, f"Missing column {col} in QuantileReportCollection.summary_table()"
    # SciPy oracle on two-sided normal p_value from hac_t and BH-FDR monotonicity
    for _, qrow in qsum.iterrows():
        t_stat = float(qrow["hac_t"])
        if math.isfinite(t_stat):
            oracle_p = 2.0 * _norm_sf(abs(t_stat))
            assert abs(float(qrow["p_value"]) - oracle_p) < 1e-9
            assert float(qrow["bh_q"]) >= float(qrow["p_value"]) - 1e-12
            assert float(qrow["bh_q"]) <= 1.0 + 1e-12

    # AF-045: OptResult.to_execution_weights() & BacktestResult ergonomics
    opt_res = lab.opt.optimize(many["factors"]["mom"], optimizer=al.BookSpec(max_weight=0.35))
    ew = opt_res.to_execution_weights()
    assert isinstance(ew, np.ndarray)
    assert ew.shape == opt_res.values.shape
    # Already lag_sessions==1 -> default shift=False preserves alignment (no double lag); explicit shift=True lags by 1 row
    assert np.allclose(ew, opt_res.values, equal_nan=True)
    ew_s1 = opt_res.to_execution_weights(shift=True)
    assert np.allclose(ew_s1[1:], opt_res.values[:-1], equal_nan=True)

    bt1 = lab.backtest(many["factors"]["mom"], tradable=False)
    bt2 = lab.backtest(many["factors"]["raw"], tradable=False)
    bt3 = lab.backtest(opt_res, tradable=False)
    assert bt1.cagr == bt1["summary"]["ann_return"]
    assert bt1.sharpe == bt1["summary"]["sharpe"]
    assert bt1.max_drawdown == bt1["summary"]["max_drawdown"]
    assert isinstance(bt1.metrics, dict) and isinstance(bt1.summary_dict(), dict)
    assert len(bt1.to_pandas()) == len(bt1["dates"])
    assert len(repr(bt1)) < 240

    # AF-048 + AF-061: BacktestComparison multiple-testing (dsr, pbo) + detail="pm" vs SciPy oracle
    cmp = lab.backtest_many({"s1": many["factors"]["mom"], "s2": many["factors"]["raw"], "s3": opt_res}, benchmark=bm, tradable=False)
    tbl = cmp.summary_table(n_trials=3, rf=0.02, detail="pm")
    for col in (
        "dsr",
        "info_ratio",
        "beta",
        "jensen_alpha_ann",
        "cvar_95",
        "skew",
        "max_underwater_days",
        "ex_best_5_sharpe",
        "up_capture",
        "down_capture",
        "cash_p90",
        "ret_per_turnover_bps",
    ):
        assert col in tbl.columns, f"Missing column {col}"

    # Verify DSR formula against SciPy (population skewness & raw kurtosis, cross-strategy SR std)
    rets1 = np.array(bt1["returns"], dtype=float)
    r_f_daily = 0.02 / 252.0
    ex1 = rets1 - r_f_daily
    n1 = len(ex1)
    sr1_daily = float(np.mean(ex1) / np.std(ex1, ddof=1))
    sr1_ann = sr1_daily * math.sqrt(252.0)
    row1 = tbl[tbl["strategy"] == "s1"].iloc[0]

    all_srs = [float(bt.sharpe) for bt in (bt1, bt2, bt3)]
    sr_std = float(np.std(all_srs, ddof=1))
    euler_gamma = 0.5772156649015329
    sr0 = sr_std * (
        (1.0 - euler_gamma) * _norm_ppf(1.0 - 1.0 / 3.0)
        + euler_gamma * _norm_ppf(1.0 - 1.0 / (3.0 * math.e))
    )
    g3 = _pop_skew(ex1)
    g4 = _pop_kurtosis_raw(ex1)
    sr1_d = sr1_ann / math.sqrt(252.0)
    sr0_d = sr0 / math.sqrt(252.0)
    denom = math.sqrt(max(1e-12, (1.0 - g3 * sr1_d + 0.25 * (g4 - 1.0) * sr1_d * sr1_d) / (n1 - 1.0)))
    oracle_dsr1 = _norm_cdf((sr1_d - sr0_d) / denom)
    assert abs(float(row1["dsr"]) - oracle_dsr1) < 1e-8

    # Verify CSCV-PBO
    pbo = cmp.pbo(n_subperiods=8, max_combos=200, seed=42, rf=0.02)
    assert 0.0 <= pbo["pbo"] <= 1.0
    assert pbo["n_combos"] == 70  # C(8, 4) = 70
    assert pbo["n_subperiods"] == 8
    assert pbo["n_strategies"] == 3
    assert math.isfinite(pbo["logit_median"]) and math.isfinite(pbo["logit_mean"])

    # AF-061: PM Tearsheet 4 layers + periodic_table + monthly_matrix + rolling_metrics + causal vol-regime truncation invariance
    ts = bt1.tearsheet(benchmark=bm, rf=0.02, ex_best_days=3, rolling_window=20)
    assert {
        # Layer 1: Temporal stability & underwater anatomy
        "monthly_win_rate",
        "max_underwater_days",
        "ulcer_index",
        "top_drawdowns",
        # Layer 2: Daily tail & concentration diagnostics
        "ex_best_n_cagr",
        "ex_best_n_sharpe",
        "sortino",
        "skew",
        "cvar_95",
        "tail_ratio",
        "gain_to_pain",
        # Layer 3: Benchmark & causal regime decomposition
        "beta",
        "jensen_alpha_ann",
        "information_ratio",
        "up_capture_daily",
        "down_capture_daily",
        "vol_regime_active_ret",
        # Layer 4: Portfolio & execution microstructure
        "cash_mean",
        "cash_p90",
        "holdings_mean",
        "ret_per_turnover_bps",
    } <= set(ts.keys())
    # Cross-check Sortino against NumPy oracle
    downside = np.minimum(ex1, 0.0)
    down_rms = math.sqrt(float(np.mean(downside ** 2)))
    oracle_sortino = (float(np.mean(ex1)) / down_rms) * math.sqrt(252.0)
    assert abs(ts["sortino"] - oracle_sortino) < 1e-9

    pt_m = bt1.periodic_table("M", benchmark=bm)
    assert len(pt_m) >= 3
    mm = bt1.monthly_matrix()
    assert "YTD" in mm.columns
    roll = bt1.rolling_metrics(window=20, benchmark=bm, rf=0.02)
    assert len(roll) == len(bt1["dates"])

    # Causal rolling & vol-regime truncation invariance: prefix slice must equal full series prefix!
    cut_date = dates[59].isoformat()
    bt1_prefix = bt1.slice(dates[0].isoformat(), cut_date)
    roll_full = bt1.rolling_metrics(window=20)
    roll_pref = bt1_prefix.rolling_metrics(window=20)
    valid_pref = roll_pref["vol_ann"].dropna()
    valid_full = roll_full.loc[roll_pref.index, "vol_ann"].dropna()
    assert np.allclose(valid_pref.to_numpy(), valid_full.to_numpy(), atol=1e-12)
    lab.close()


def test_adversarial_review_regressions():
    """Regression locks for adversarial code-review findings (market-neutral KKT, predict_live mask,
    Factor.to_polars(symbols=...), positional benchmark_weights, Hold cap/exit, opt.backtest LookaheadError,
    and signed l1_normalize negative min_feature_weight).
    """
    raw_syms = ["Z004.SH", "A001.SZ", "M003.SH", "B002.SZ"]
    sorted_syms = sorted(raw_syms)
    df, dates, _ = _make_panel_df(n_days=45, symbols=raw_syms, seed=777)
    # Mark Z004.SH masked out on the final 5 bars (including live as_of bar)
    mask_cut = dates[-5]
    df = df.with_columns(
        pl.when((pl.col("ts_code") == "Z004.SH") & (pl.col("trade_date") >= mask_cut))
        .then(False)
        .otherwise(True)
        .alias("live_ok"),
    )
    lab = al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )
    lab.universe.register(al.UniverseSpec("U_live", "live_ok > 0.5"))

    f1 = lab.factor.eval("score_raw")

    # 1. Direct market-neutral solve_kkt (target_sum=0.0, lb < 0) MUST NOT short-circuit to all zeros!
    w_mn = lab.opt.solve_kkt(
        np.array([-1.5, -0.5, 0.5, 1.5]),
        np.zeros(4),
        np.full(4, -0.5),
        np.full(4, 0.5),
        turnover_l1=0.0,
        target_sum=0.0,
    )
    assert np.max(np.abs(w_mn)) > 0.05, f"Market-neutral KKT collapsed to zeros: {w_mn}"
    assert abs(float(np.sum(w_mn))) < 1e-6

    # 2. Factor.to_polars(symbols=f.symbols) matches Factor.to_polars() bit-for-bit on unsorted input
    df_default = f1.to_polars()
    df_explicit = f1.to_polars(symbols=f1.symbols)
    assert df_default.columns == df_explicit.columns
    for col in sorted_syms:
        np.testing.assert_allclose(
            df_default[col].to_numpy(),
            df_explicit[col].to_numpy(),
            atol=0.0,
            equal_nan=True,
        )

    # 3. lab.predict_live respects universe mask during linear scoring, blending, and optimization
    pipe_masked = al.Pipeline(
        factors={"f1": "score_raw", "f2": "close / ts_mean(close, 5) - 1.0"},
        mask="U_live",
        models={
            "eq": al.LinearSpec(
                model="equal_weight",
                label=None,
                feature_transform="cs_rank",
                impute="zero",
                post_zscore=True,
            ),
        },
        optimizer=al.BookSpec(max_weight=0.5),
    )
    live = lab.predict_live(pipe_masked)
    z_idx = live.symbols.index("Z004.SH")
    assert math.isnan(float(live.signal[z_idx])), f"Masked-out Z004.SH leaked finite signal: {live.signal}"
    assert live.target_weights is not None
    assert float(live.target_weights[z_idx]) == 0.0, f"Masked-out Z004.SH received weight: {live.target_weights}"
    assert abs(float(np.sum(live.target_weights)) - 1.0) < 1e-6

    # 4. lab.opt.backtest(live) raises LookaheadError (uniform AF-058 contract)
    with pytest.raises(al.LookaheadError):
        lab.opt.backtest(live)

    # 5. Positional benchmark_weights aligns to canonical sorted symbol order (matching Factor benchmark)
    bw_canonical = [0.40, 0.30, 0.20, 0.10]  # aligned to [A001.SZ, B002.SZ, M003.SH, Z004.SH]
    bm_factor = lab.factor.from_matrix(
        [d.isoformat() for d in dates],
        sorted_syms,
        np.tile(np.array(bw_canonical, dtype=float), (len(dates), 1)),
        name="bm_w",
        already_lagged=False,
    )
    qp_pos = lab.opt.optimize(
        f1,
        spec=al.BookSpec(
            solver="qp",
            max_weight=0.6,
            group={"A001.SZ": "G1", "B002.SZ": "G1", "M003.SH": "G2", "Z004.SH": "G2"},
            group_neutral=True,
            benchmark_weights=bw_canonical,
        ),
    )
    qp_fac = lab.opt.optimize(
        f1,
        spec=al.BookSpec(
            solver="qp",
            max_weight=0.6,
            group={"A001.SZ": "G1", "B002.SZ": "G1", "M003.SH": "G2", "Z004.SH": "G2"},
            group_neutral=True,
            benchmark_weights=bm_factor,
        ),
    )
    np.testing.assert_allclose(qp_pos.values, qp_fac.values, atol=1e-6)

    # 6. Signed l1_normalize with negative min_feature_weight fails closed
    with pytest.raises(ValueError):
        lab.strat.research_linear(
            {"f1": f1, "f2": lab.factor.eval("close")},
            model="ridge",
            alpha=1.0,
            label="fwd_ret(close, 5)",
            fit_window=(dates[5].isoformat(), dates[25].isoformat()),
            inference_window=(dates[26].isoformat(), dates[-1].isoformat()),
            positive=False,
            l1_normalize=True,
            min_feature_weight=-0.2,
            max_feature_weight=0.6,
        )

    lab.close()


# ---------------------------------------------------------------------------
# v0.8.1 fixes: AF-049 inline UniverseSpec in Expr DSL, AF-063 lab.panel,
# AF-064 AlfarsLab classmethod docstrings
# ---------------------------------------------------------------------------


def test_af049_inline_universe_expr_hysteresis_and_live_predict():
    """AF-049: registered UniverseSpec names and in_universe('name') resolve natively in Expr DSL."""
    n_days = 35
    dates = _trading_dates(date(2024, 1, 2), n_days)
    syms = ["110001.SH", "110002.SH", "110003.SH", "110004.SH"]
    rows = []
    for t, d in enumerate(dates):
        for s in syms:
            if s == "110001.SH":
                # t=0..9: 100 (in U_entry & U_hold)
                # t=10..19: 80 (dropped from U_entry >= 90, kept in U_hold >= 70)
                # t=20..34: 65 (dropped from U_hold >= 70 -> immediate hard exit)
                close = 100.0 if t < 10 else (80.0 if t < 20 else 65.0)
                sig = 10.0
            else:
                close = 105.0 + float(syms.index(s))
                sig = 1.0 + 0.1 * float(syms.index(s))
            rows.append(
                {
                    "ts_code": s,
                    "trade_date": d.strftime("%Y%m%d"),
                    "open": close,
                    "close": close,
                    "volume": 1000.0,
                    "adj_factor": 1.0,
                    "sig": sig,
                }
            )
    df = pl.DataFrame(rows)
    spec = al.DataSpec(
        primary=al.TableSource(df),
        universes=(
            al.UniverseSpec("U_hold", "ge(close, 70)"),
            al.UniverseSpec("U_entry", parent="U_hold", expr="ge(close, 90)"),
            al.UniverseSpec("U_hold_cs", parent="U_hold", expr="ge(cs_rank(close), 0.25)"),
        ),
    )
    with al.AlfarsLab.from_data_spec(
        spec,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    ) as lab:
        sig_f = lab.factor.eval("sig")

        # 1. Exact QR AF-049 repro: registered UniverseSpec name inside max_weight Expr
        opt_named = lab.opt.optimize(
            sig_f,
            spec=al.BookSpec(
                solver="kkt",
                mode="long_only",
                mask="U_entry",
                disqualified_policy="hold",
                max_weight="where(U_hold, 0.60, 0.0)",
                turnover_l1=0.01,
            ),
        )
        opt_fn = lab.opt.optimize(
            sig_f,
            spec=al.BookSpec(
                solver="kkt",
                mode="long_only",
                mask="U_entry",
                disqualified_policy="hold",
                max_weight="where(in_universe('U_hold'), 0.60, 0.0)",
                turnover_l1=0.01,
            ),
        )
        opt_inline = lab.opt.optimize(
            sig_f,
            spec=al.BookSpec(
                solver="kkt",
                mode="long_only",
                mask="U_entry",
                disqualified_policy="hold",
                max_weight="where(ge(close, 70), 0.60, 0.0)",
                turnover_l1=0.01,
            ),
        )
        np.testing.assert_array_equal(opt_named.values, opt_inline.values)
        np.testing.assert_array_equal(opt_fn.values, opt_inline.values)

        a0 = opt_named.symbols.index("110001.SH")
        assert opt_named.values[5, a0] > 0.20, "110001.SH should enter in U_entry"
        assert opt_named.values[15, a0] > 0.10, "110001.SH must stay held in hysteresis band"
        assert opt_named.values[25, a0] == 0.0, "110001.SH must immediately force-exit when !U_hold"

        # 2. Works across factor.eval, eval_raw, eval_many, and cascading parent cs_* UniverseSpec
        f_hold = lab.factor.eval("where(U_hold, 0.60, 0.0)")
        f_hold_fn = lab.factor.eval("where(in_universe('U_hold'), 0.60, 0.0)")
        np.testing.assert_array_equal(f_hold.values, f_hold_fn.values)
        assert float(f_hold.values[15, a0]) == 0.60
        assert float(f_hold.values[25, a0]) == 0.0

        raw_many = lab.factor.eval_many_raw(
            {
                "u_hold": "where(U_hold, 0.60, 0.0)",
                "u_cs": "where(U_hold_cs, 1.0, 0.0)",
            }
        )
        assert not raw_many["failures"]
        assert float(raw_many["values"]["u_hold"][20, a0]) == 0.0
        assert float(raw_many["values"]["u_cs"][20, a0]) == 0.0

        # 3. Unknown universe in in_universe(...) fails closed
        with pytest.raises((ValueError, RuntimeError)):
            lab.factor.eval("where(in_universe('NO_SUCH_UNIV'), 1.0, 0.0)")

        # 4. Works in predict_live with held position forced out when !U_hold at as_of
        pipe = al.Pipeline(
            factors={"sig": "sig"},
            models={"m": al.LinearSpec(model="equal_weight", label=None)},
            optimizer=al.BookSpec(
                solver="kkt",
                mode="long_only",
                mask="U_entry",
                disqualified_policy="hold",
                max_weight="where(U_hold, 0.60, 0.0)",
                turnover_l1=0.01,
            ),
        )
        live = lab.predict_live(
            pipe,
            current_weights={"110001.SH": 0.40, "110002.SH": 0.20, "110003.SH": 0.20, "110004.SH": 0.20},
        )
        assert live.target_weights is not None
        assert float(live.target_weights[live.symbols.index("110001.SH")]) == 0.0

        # 5. Strictly causal bit-exact truncation invariance (tol=0.0) across factor & optimizer
        pipe_audit = al.Pipeline(
            factors={
                "sig": "sig",
                "hold_cap": "where(U_hold, 0.60, 0.0)",
                "hold_cs": "where(U_hold_cs, 0.60, 0.0)",
            },
            optimizer=al.BookSpec(
                solver="kkt",
                mode="long_only",
                mask="U_entry",
                disqualified_policy="hold",
                max_weight="where(U_hold, 0.60, 0.0)",
                turnover_l1=0.01,
            ),
        )
        audit = lab.audit_truncation(
            pipe_audit,
            trunc_dates=[dates[18].isoformat(), dates[25].isoformat()],
            tol=0.0,
        )
        assert audit.passed, f"AF-049 truncation audit failed: {audit}"


def test_af063_af064_lab_panel_alias_and_docstrings():
    """AF-063 + AF-064: AlfarsLab.panel(...) alias parity with lab.data.panel and non-empty docstrings."""
    df = pl.DataFrame(
        {
            "ts_code": ["110002.SH", "110001.SH", "110002.SH", "110001.SH"],
            "trade_date": ["20220104", "20220104", "20220105", "20220105"],
            "close": [120.0, 100.0, 121.0, 101.0],
            "adj_factor": [1.0, 1.0, 1.0, 1.0],
        }
    )
    with al.AlfarsLab.from_data_spec(
        al.DataSpec(primary=al.TableSource(df)),
        cutoff="2022-01-05",
        data_range=("2022-01-04", "2022-01-05"),
    ) as lab:
        p_se = lab.panel(fields=["close"], start="2022-01-04", end="2022-01-05")
        p_win = lab.panel(fields="close", window=("2022-01-04", "2022-01-05"))
        p_data = lab.data.panel(fields=["close"], window=("2022-01-04", "2022-01-05"))
        assert p_se["dates"] == p_data["dates"] == ["2022-01-04", "2022-01-05"]
        assert p_se["codes"] == p_data["codes"] == ["110001.SH", "110002.SH"]
        np.testing.assert_array_equal(p_se["close"], p_data["close"])
        np.testing.assert_array_equal(p_win["close"], p_data["close"])
        assert float(p_se["close"][0, 0]) == 100.0

        with pytest.raises(ValueError, match="not both"):
            lab.panel(fields=["close"], window=("2022-01-04", "2022-01-05"), start="2022-01-04")
        with pytest.raises(ValueError, match="provided together"):
            lab.panel(fields=["close"], start="2022-01-04")

    doc = al.AlfarsLab.from_config.__doc__ or ""
    assert "version = 1" in doc and "[env]" in doc and "[data]" in doc
