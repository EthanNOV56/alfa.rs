"""End-to-end Python contract, PIT-invariance, and real-data schema integration
tests for AF-108 (`run_pseudo_prod(matching='snapshot'|'lob')`).

Synthetic-data discipline: all synthetic daily bar panels, L2 depth snapshots,
and unified/paired MBO streams in this module are explicitly constructed
mathematical and regression fixtures written to temporary Parquet files (never
presented as real market validation). Real-data schema integration tests at the
bottom of this file are guarded with `pytest.mark.skipif` against local sample
Parquet files.
"""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import alfars as al

_LOB_SAMPLE_ROOT = Path(os.environ.get("ALFARS_LOB_SAMPLE_ROOT", ".data/lob_samples"))
REAL_FUTURES_L1_PATH = _LOB_SAMPLE_ROOT / "futures_l1_train_sample.parquet"
REAL_WIND_L2_DIR = _LOB_SAMPLE_ROOT / "stock_l2_20170103"
REAL_WIND_L2_SNAP = REAL_WIND_L2_DIR / "l2_snapshot_20170103.parquet"
REAL_WIND_L2_ORDER = REAL_WIND_L2_DIR / "l2_order_20170103.parquet"
REAL_WIND_L2_TRADE = REAL_WIND_L2_DIR / "l2_trade_20170103.parquet"

ATTRIBUTION_KEYS = (
    "fill_rate",
    "unfilled_ratio",
    "spread_cost_bps",
    "market_impact_bps",
    "total_slippage_bps",
    "total_orders",
    "filled_orders",
    "partial_fill_orders",
    "unfilled_orders",
    "matched_sessions",
)


def _trading_dates(n_days: int, start: dt.date = dt.date(2024, 1, 2)) -> list[dt.date]:
    out: list[dt.date] = []
    cur = start
    while len(out) < n_days:
        if cur.weekday() < 5:
            out.append(cur)
        cur += dt.timedelta(days=1)
    return out


def _write_synthetic_daily_panel(
    tmp_path: Path,
    *,
    dates: list[dt.date],
    codes: list[str],
    base_price: float = 100.0,
    daily_drift: float = 0.002,
    name: str = "daily",
) -> tuple[Path, Path, dict[tuple[dt.date, str], float]]:
    """Create a deterministic synthetic daily OHLCV + signal Parquet panel and calendar."""
    rows: list[dict[str, object]] = []
    open_lookup: dict[tuple[dt.date, str], float] = {}
    n_syms = len(codes)

    for t, day in enumerate(dates):
        for j, code in enumerate(codes):
            px_open = round(base_price * ((1.0 + daily_drift) ** t) + 0.5 * j, 4)
            px_close = round(px_open * (1.0 + 0.001), 4)
            px_prev = (
                round(base_price * ((1.0 + daily_drift) ** max(t - 1, 0)) + 0.5 * j, 4)
                if t > 0
                else px_open
            )
            px_vwap = round(0.5 * (px_open + px_close), 4)
            # Deterministic cross-sectional signal that rotates winners across sessions.
            phase = (j + (t // 2)) % n_syms
            sig_main = float(n_syms - phase)
            open_lookup[(day, code)] = px_open
            rows.append(
                {
                    "trade_date": day,
                    "ts_code": code,
                    "open": px_open,
                    "high": round(px_close * 1.01, 4),
                    "low": round(px_open * 0.99, 4),
                    "close": px_close,
                    "prev_close": px_prev,
                    "vwap": px_vwap,
                    "volume": 500_000.0,
                    "amount": 500_000.0 * px_vwap,
                    "adj_factor": 1.0,
                    "tradable": 1.0,
                    "sig_main": sig_main,
                }
            )

    panel_path = tmp_path / f"{name}_panel.parquet"
    pl.DataFrame(rows).write_parquet(panel_path)

    cal_path = tmp_path / f"{name}_cal.parquet"
    pl.DataFrame(
        {
            "cal_date": [d.strftime("%Y%m%d") for d in dates],
            "is_open": [1] * len(dates),
        }
    ).write_parquet(cal_path)

    return panel_path, cal_path, open_lookup


def _open_lab(
    panel_path: Path,
    cal_path: Path,
    dates: list[dt.date],
    *,
    cutoff: dt.date | None = None,
) -> al.AlfarsLab:
    spec = al.DataSpec(
        primary=al.TableSource(panel_path),
        calendar=al.TableSource(cal_path, date_col="cal_date"),
    )
    eff_cutoff = cutoff if cutoff is not None else dates[-1]
    return al.AlfarsLab.from_data_spec(
        spec,
        cutoff=eff_cutoff.isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )


def _build_l2_snapshot_df(
    dates: list[dt.date],
    codes: list[str],
    open_lookup: dict[tuple[dt.date, str], float],
    *,
    level_sizes: tuple[float, float, float] = (150.0, 200.0, 2_000.0),
    spread_half_bps: tuple[float, float, float] = (10.0, 40.0, 120.0),
) -> pl.DataFrame:
    """Build synthetic 3-level L2 order-book snapshots in canonical English schema."""
    rows: list[dict[str, object]] = []
    s1, s2, s3 = level_sizes
    b1, b2, b3 = (x / 10_000.0 for x in spread_half_bps)
    for day in dates:
        day_str = day.isoformat()
        for code in codes:
            mid = open_lookup[(day, code)]
            for hhmmss in ("09:30:03", "10:30:00", "14:55:00"):
                rows.append(
                    {
                        "ts_code": code,
                        "trade_date": day,
                        "timestamp": f"{day_str} {hhmmss}",
                        "bid_px_1": round(mid * (1.0 - b1), 4),
                        "bid_sz_1": s1,
                        "bid_px_2": round(mid * (1.0 - b2), 4),
                        "bid_sz_2": s2,
                        "bid_px_3": round(mid * (1.0 - b3), 4),
                        "bid_sz_3": s3,
                        "ask_px_1": round(mid * (1.0 + b1), 4),
                        "ask_sz_1": s1,
                        "ask_px_2": round(mid * (1.0 + b2), 4),
                        "ask_sz_2": s2,
                        "ask_px_3": round(mid * (1.0 + b3), 4),
                        "ask_sz_3": s3,
                        "last_px": mid,
                    }
                )
    return pl.DataFrame(rows)


def _build_unified_mbo_df(
    dates: list[dt.date],
    codes: list[str],
    open_lookup: dict[tuple[dt.date, str], float],
    *,
    queue_ahead_qty: float = 200.0,
    first_trade_qty: float = 150.0,
    second_trade_qty: float = 250.0,
    include_second_trade: bool = True,
) -> pl.DataFrame:
    """Build deterministic unified MBO stream (Add + Trade events) for FIFO LOB tests."""
    rows: list[dict[str, object]] = []
    oid_seq = 1_000
    for day in dates:
        day_str = day.isoformat()
        for code in codes:
            mid = open_lookup[(day, code)]
            bid_px = round(mid - 0.10, 4)
            ask_px = round(mid + 0.10, 4)
            bid_oid = oid_seq
            ask_oid = oid_seq + 1
            oid_seq += 10

            # Pre-injection resting book: one market bid and one market ask ahead of us.
            rows.append(
                {
                    "ts_code": code,
                    "trade_date": day,
                    "timestamp": f"{day_str} 09:30:00",
                    "event_type": "add",
                    "side": "buy",
                    "price": bid_px,
                    "qty": queue_ahead_qty,
                    "order_id": bid_oid,
                    "bid_order_id": 0,
                    "ask_order_id": 0,
                }
            )
            rows.append(
                {
                    "ts_code": code,
                    "trade_date": day,
                    "timestamp": f"{day_str} 09:30:01",
                    "event_type": "add",
                    "side": "sell",
                    "price": ask_px,
                    "qty": queue_ahead_qty,
                    "order_id": ask_oid,
                    "bid_order_id": 0,
                    "ask_order_id": 0,
                }
            )
            # First trade strictly consumes resting queue strictly ahead of our passive order.
            rows.append(
                {
                    "ts_code": code,
                    "trade_date": day,
                    "timestamp": f"{day_str} 09:30:05",
                    "event_type": "trade",
                    "side": "sell",
                    "price": bid_px,
                    "qty": first_trade_qty,
                    "order_id": 0,
                    "bid_order_id": bid_oid,
                    "ask_order_id": 0,
                }
            )
            if include_second_trade:
                # Second trade clears remaining queue ahead and partially fills our resting buy.
                rows.append(
                    {
                        "ts_code": code,
                        "trade_date": day,
                        "timestamp": f"{day_str} 09:30:10",
                        "event_type": "trade",
                        "side": "sell",
                        "price": bid_px,
                        "qty": second_trade_qty,
                        "order_id": 0,
                        "bid_order_id": 0,
                        "ask_order_id": 0,
                    }
                )
                # Symmetric aggressive buy trade lifting resting ask queue for passive sells.
                rows.append(
                    {
                        "ts_code": code,
                        "trade_date": day,
                        "timestamp": f"{day_str} 09:35:00",
                        "event_type": "trade",
                        "side": "buy",
                        "price": ask_px,
                        "qty": queue_ahead_qty + 200.0,
                        "order_id": 0,
                        "bid_order_id": 0,
                        "ask_order_id": 0,
                    }
                )
    return pl.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1. matching="snapshot": Multi-level depth sweep, attribution, signal invariance
# ---------------------------------------------------------------------------


def test_af108_snapshot_end_to_end_sweep_attribution_and_signal_invariance(
    tmp_path: Path,
):
    """AF-108: matching='snapshot' runs multi-level L2 book sweep with bit-exact
    signal invariance vs matching='bar', positive spread_cost_bps & market_impact_bps,
    partial-fill tracking under shallow depth, TableSource/Path/DataFrame input parity,
    and working compare_matrix(...)."""
    dates = _trading_dates(16)
    codes = [f"{600000 + i:06d}.SH" for i in range(6)]
    panel_path, cal_path, open_lookup = _write_synthetic_daily_panel(
        tmp_path, dates=dates, codes=codes, base_price=100.0, daily_drift=0.002
    )
    eval_win = (dates[4].isoformat(), dates[13].isoformat())

    # Full-fill multi-level sweep book: orders (~1000 shares/asset) sweep L1 (150) + L2 (200) + L3.
    snap_df = _build_l2_snapshot_df(
        dates,
        codes,
        open_lookup,
        level_sizes=(150.0, 200.0, 3_000.0),
        spread_half_bps=(10.0, 45.0, 120.0),
    )
    snap_path = tmp_path / "l2_snapshots.parquet"
    snap_df.write_parquet(snap_path)

    # Shallow-depth book: caps fills at 300 shares/asset so partial fills occur.
    shallow_df = _build_l2_snapshot_df(
        dates,
        codes,
        open_lookup,
        level_sizes=(100.0, 100.0, 100.0),
        spread_half_bps=(10.0, 45.0, 120.0),
    )

    exec_spec = al.ExecutionSpec(
        sizing="nav",
        execution="open",
        booksize=300_000.0,
        fee=0.0,
        slippage=0.0,
        lot_size=100,
        tradable=False,
    )
    pipe = al.Pipeline(
        name="af108_snap",
        factors={"f1": "sig_main"},
        optimizer=al.BookSpec(solver="kkt", mode="long_only", max_weight=0.35, rebalance_every=1),
        execution=exec_spec,
    )

    with _open_lab(panel_path, cal_path, dates) as lab:
        mat_run = lab.run_pipeline(pipe, inference_window=eval_win, run_backtest=True)
        pp_bar = lab.run_pseudo_prod(
            pipe, window=eval_win, initial_cash=300_000.0, matching="bar"
        )
        pp_snap = lab.run_pseudo_prod(
            pipe,
            window=eval_win,
            initial_cash=300_000.0,
            matching="snapshot",
            matching_source=al.TableSource(snap_path),
        )
        pp_snap_path = lab.run_pseudo_prod(
            pipe,
            window=eval_win,
            initial_cash=300_000.0,
            matching="snapshot",
            matching_source=snap_path,
        )
        pp_snap_df = lab.run_pseudo_prod(
            pipe,
            window=eval_win,
            initial_cash=300_000.0,
            matching="snapshot",
            matching_source=snap_df,
        )

        # Tier labels and summary schema checks
        assert pp_bar.matching == "bar"
        assert pp_bar.summary["matching"] == "bar"
        for k in ATTRIBUTION_KEYS:
            assert k not in pp_bar.summary

        assert pp_snap.matching == "snapshot"
        assert pp_snap.summary["matching"] == "snapshot"
        for k in ATTRIBUTION_KEYS:
            assert k in pp_snap.summary

        # Bit-exact Pipeline signal invariance across bar vs snapshot tiers
        np.testing.assert_array_equal(pp_bar.signals, pp_snap.signals)
        assert pp_snap.dates == pp_bar.dates
        assert pp_snap.symbols == pp_bar.symbols

        # Multi-level sweep slippage decomposition
        s = pp_snap.summary
        assert s["spread_cost_bps"] > 0.0
        assert s["market_impact_bps"] > 0.0
        assert s["total_slippage_bps"] > s["spread_cost_bps"]
        assert s["total_slippage_bps"] == pytest.approx(
            s["spread_cost_bps"] + s["market_impact_bps"], rel=1e-9, abs=1e-9
        )
        assert 0.0 < s["fill_rate"] <= 1.0
        assert s["unfilled_ratio"] == pytest.approx(1.0 - s["fill_rate"], abs=1e-12)
        assert s["total_orders"] > 0
        assert s["total_orders"] == (
            s["filled_orders"] + s["partial_fill_orders"] + s["unfilled_orders"]
        )
        assert s["matched_sessions"] > 0
        assert s["final_nav"] < pp_bar.summary["final_nav"]
        assert np.all(pp_snap.cash >= -1e-9)

        # Input representation parity: TableSource == Path == Polars DataFrame
        np.testing.assert_array_equal(pp_snap.nav, pp_snap_path.nav)
        np.testing.assert_array_equal(pp_snap.nav, pp_snap_df.nav)
        assert pp_snap.summary == pp_snap_path.summary
        assert pp_snap.summary == pp_snap_df.summary

        # compare_matrix(...) works seamlessly on snapshot PseudoProdResult
        cmp = pp_snap.compare_matrix(mat_run)
        assert cmp["signal_max_abs_diff"] <= 1e-12
        assert np.isfinite(float(cmp["nav_tracking_error"]))

        # Shallow depth triggers partial fills and non-zero unfilled_ratio
        pp_shallow = lab.run_pseudo_prod(
            pipe,
            window=eval_win,
            initial_cash=300_000.0,
            matching="snapshot",
            matching_source=shallow_df,
        )
        np.testing.assert_array_equal(pp_bar.signals, pp_shallow.signals)
        assert 0.0 < pp_shallow.summary["fill_rate"] < 1.0
        assert pp_shallow.summary["unfilled_ratio"] > 0.0
        assert pp_shallow.summary["partial_fill_orders"] > 0


# ---------------------------------------------------------------------------
# 2. matching="lob": Unified & paired MBO FIFO queue priority & partial fill
# ---------------------------------------------------------------------------


def test_af108_lob_unified_mbo_fifo_queue_partial_fill_and_signal_invariance(
    tmp_path: Path,
):
    """AF-108: matching='lob' enforces strict FIFO queue priority (zero fill when
    trade volume <= queue ahead; partial fill when spillover crosses our order),
    keeps signals 100% invariant vs matching='bar', supports unified MBO and
    paired dict/tuple (orders, trades) inputs, and populates attribution summary."""
    dates = _trading_dates(12)
    codes = [f"{300001 + i:06d}.SZ" for i in range(4)]
    panel_path, cal_path, open_lookup = _write_synthetic_daily_panel(
        tmp_path, dates=dates, codes=codes, base_price=100.0, daily_drift=0.001
    )
    eval_win = (dates[4].isoformat(), dates[9].isoformat())

    # Stream A: trade qty=150 < queue_ahead=200 -> queue ahead never clears -> 0 fills.
    mbo_blocked_df = _build_unified_mbo_df(
        dates,
        codes,
        open_lookup,
        queue_ahead_qty=200.0,
        first_trade_qty=150.0,
        include_second_trade=False,
    )
    # Stream B: second trade qty=250 clears remaining 50 ahead and fills 200 of ~500 ordered.
    mbo_partial_df = _build_unified_mbo_df(
        dates,
        codes,
        open_lookup,
        queue_ahead_qty=200.0,
        first_trade_qty=150.0,
        second_trade_qty=250.0,
        include_second_trade=True,
    )
    mbo_partial_path = tmp_path / "mbo_partial.parquet"
    mbo_partial_df.write_parquet(mbo_partial_path)

    # Paired orders + trades tables equivalent to mbo_partial_df.
    orders_df = mbo_partial_df.filter(pl.col("event_type") == "add")
    trades_df = mbo_partial_df.filter(pl.col("event_type") == "trade")

    exec_spec = al.ExecutionSpec(
        sizing="nav",
        execution="vwap",
        booksize=100_000.0,
        fee=0.0,
        slippage=0.0,
        lot_size=100,
        tradable=False,
    )
    pipe = al.Pipeline(
        name="af108_lob",
        factors={"f1": "sig_main"},
        optimizer=al.BookSpec(solver="kkt", mode="long_only", max_weight=0.50, rebalance_every=1),
        execution=exec_spec,
    )

    with _open_lab(panel_path, cal_path, dates) as lab:
        pp_bar = lab.run_pseudo_prod(
            pipe, window=eval_win, initial_cash=100_000.0, matching="bar"
        )
        pp_blocked = lab.run_pseudo_prod(
            pipe,
            window=eval_win,
            initial_cash=100_000.0,
            matching="lob",
            matching_source=mbo_blocked_df,
        )
        pp_partial = lab.run_pseudo_prod(
            pipe,
            window=eval_win,
            initial_cash=100_000.0,
            matching="lob",
            matching_source=al.TableSource(mbo_partial_path),
        )
        pp_paired_dict = lab.run_pseudo_prod(
            pipe,
            window=eval_win,
            initial_cash=100_000.0,
            matching="lob",
            matching_source={"orders": orders_df, "trades": trades_df},
        )
        pp_paired_tuple = lab.run_pseudo_prod(
            pipe,
            window=eval_win,
            initial_cash=100_000.0,
            matching="lob",
            matching_source=(orders_df, trades_df),
        )

        # Signal invariance across bar and all LOB runs
        np.testing.assert_array_equal(pp_bar.signals, pp_blocked.signals)
        np.testing.assert_array_equal(pp_bar.signals, pp_partial.signals)
        np.testing.assert_array_equal(pp_bar.signals, pp_paired_dict.signals)

        # FIFO queue priority: Stream A cannot fill behind uncleared resting queue
        assert pp_blocked.matching == "lob"
        assert pp_blocked.summary["matching"] == "lob"
        assert pp_blocked.summary["total_orders"] > 0
        assert pp_blocked.summary["fill_rate"] == pytest.approx(0.0, abs=1e-12)
        assert pp_blocked.summary["unfilled_ratio"] == pytest.approx(1.0, abs=1e-12)
        assert pp_blocked.summary["filled_orders"] == 0
        assert pp_blocked.summary["partial_fill_orders"] == 0
        assert pp_blocked.summary["unfilled_orders"] == pp_blocked.summary["total_orders"]

        # Stream B clears queue ahead and records partial fills + attribution metrics
        s = pp_partial.summary
        for k in ATTRIBUTION_KEYS:
            assert k in s
        assert 0.0 < s["fill_rate"] < 1.0
        assert s["unfilled_ratio"] == pytest.approx(1.0 - s["fill_rate"], abs=1e-12)
        assert s["partial_fill_orders"] > 0
        assert s["matched_sessions"] > 0
        assert np.isfinite(s["spread_cost_bps"])
        assert np.isfinite(s["market_impact_bps"])
        assert np.isfinite(s["total_slippage_bps"])
        assert np.all(pp_partial.cash >= -1e-9)

        # Paired dict and 2-tuple representations match unified MBO replay bit-exactly
        np.testing.assert_array_equal(pp_partial.nav, pp_paired_dict.nav)
        np.testing.assert_array_equal(pp_partial.nav, pp_paired_tuple.nav)
        assert pp_partial.summary == pp_paired_dict.summary
        assert pp_partial.summary == pp_paired_tuple.summary


# ---------------------------------------------------------------------------
# 3. Fail-fast schema & argument validation
# ---------------------------------------------------------------------------


def test_af108_fail_fast_schema_and_argument_validation(tmp_path: Path):
    """AF-108: missing matching_source, missing depth/MBO columns, or malformed
    dict/tuple matching_source fail fast with clean ValueError."""
    dates = _trading_dates(10)
    codes = ["000001.SZ", "000002.SZ"]
    panel_path, cal_path, _ = _write_synthetic_daily_panel(
        tmp_path, dates=dates, codes=codes, base_price=50.0
    )
    eval_win = (dates[3].isoformat(), dates[7].isoformat())
    pipe = al.Pipeline(
        name="af108_val",
        factors={"f1": "sig_main"},
        execution=al.ExecutionSpec(sizing="nav", execution="open", tradable=False),
    )

    bad_snap_df = pl.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "trade_date": [dates[3]],
            "timestamp": [f"{dates[3].isoformat()} 09:30:00"],
            "close": [50.0],
        }
    )
    bad_mbo_df = pl.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "trade_date": [dates[3]],
            "timestamp": [f"{dates[3].isoformat()} 09:30:00"],
            "side": ["buy"],
            "price": [50.0],
            "qty": [100.0],
            # Missing event_type and order_id
        }
    )

    with _open_lab(panel_path, cal_path, dates) as lab:
        # Unknown matching tier
        with pytest.raises(ValueError, match="matching must be"):
            lab.run_pseudo_prod(pipe, window=eval_win, matching="unknown")

        # Missing matching_source for snapshot / lob
        for tier in ("snapshot", "lob"):
            with pytest.raises(ValueError, match="matching_source"):
                lab.run_pseudo_prod(pipe, window=eval_win, matching=tier)

        # Missing required depth columns for snapshot (daily bar table or incomplete DF)
        with pytest.raises(ValueError, match="bid|ask|Level-1|timestamp"):
            lab.run_pseudo_prod(
                pipe,
                window=eval_win,
                matching="snapshot",
                matching_source=al.TableSource(panel_path),
            )
        with pytest.raises(ValueError, match="Level-1"):
            lab.run_pseudo_prod(
                pipe,
                window=eval_win,
                matching="snapshot",
                matching_source=bad_snap_df,
            )

        # Mapping rejected for snapshot
        with pytest.raises(ValueError, match="not a mapping"):
            lab.run_pseudo_prod(
                pipe,
                window=eval_win,
                matching="snapshot",
                matching_source={"orders": bad_snap_df},
            )

        # Missing required MBO columns for lob
        with pytest.raises(ValueError, match="event_type|timestamp"):
            lab.run_pseudo_prod(
                pipe,
                window=eval_win,
                matching="lob",
                matching_source=bad_mbo_df,
            )

        # Malformed dict / tuple for lob
        with pytest.raises(ValueError, match="orders"):
            lab.run_pseudo_prod(
                pipe,
                window=eval_win,
                matching="lob",
                matching_source={"trades": bad_mbo_df},
            )
        with pytest.raises(ValueError, match="unsupported key"):
            lab.run_pseudo_prod(
                pipe,
                window=eval_win,
                matching="lob",
                matching_source={"orders": bad_mbo_df, "extra_key": bad_mbo_df},
            )
        with pytest.raises(ValueError, match="length 2"):
            lab.run_pseudo_prod(
                pipe,
                window=eval_win,
                matching="lob",
                matching_source=(bad_mbo_df,),
            )


# ---------------------------------------------------------------------------
# 4. PIT cutoff invariance (0 ULP) + LookaheadError guard
# ---------------------------------------------------------------------------


def test_af108_pit_cutoff_invariance_snapshot_and_lob(tmp_path: Path):
    """AF-108: Appending extreme post-cutoff intraday snapshots or MBO events
    must leave nav, realized_weights, signals, and summary bit-identical (0 ULP),
    and requesting window[1] > lab.cutoff raises LookaheadError."""
    dates = _trading_dates(16)
    cutoff_day = dates[10]
    codes = ["000001.SZ", "000002.SZ", "000003.SZ"]
    panel_path, cal_path, open_lookup = _write_synthetic_daily_panel(
        tmp_path, dates=dates, codes=codes, base_price=100.0
    )
    eval_win = (dates[4].isoformat(), cutoff_day.isoformat())
    pre_dates = [d for d in dates if d <= cutoff_day]
    post_dates = [d for d in dates if d > cutoff_day]

    # Clean vs post-cutoff-contaminated snapshot tables
    clean_snap = _build_l2_snapshot_df(pre_dates, codes, open_lookup)
    extreme_lookup = {(d, c): 9_999.0 for d in post_dates for c in codes}
    future_snap = _build_l2_snapshot_df(
        post_dates,
        codes,
        extreme_lookup,
        level_sizes=(1e9, 1e9, 1e9),
        spread_half_bps=(500.0, 1000.0, 2000.0),
    )
    contaminated_snap = pl.concat([clean_snap, future_snap])

    # Clean vs post-cutoff-contaminated MBO tables
    clean_mbo = _build_unified_mbo_df(pre_dates, codes, open_lookup)
    future_mbo = _build_unified_mbo_df(
        post_dates,
        codes,
        extreme_lookup,
        queue_ahead_qty=1e8,
        first_trade_qty=1e8,
        second_trade_qty=1e8,
    )
    contaminated_mbo = pl.concat([clean_mbo, future_mbo])

    pipe = al.Pipeline(
        name="af108_pit",
        factors={"f1": "sig_main"},
        optimizer=al.BookSpec(solver="kkt", mode="long_only", max_weight=0.50, rebalance_every=1),
        execution=al.ExecutionSpec(
            sizing="nav",
            execution="open",
            booksize=150_000.0,
            fee=0.0002,
            slippage=0.0,
            lot_size=100,
            tradable=False,
        ),
    )

    with _open_lab(panel_path, cal_path, dates, cutoff=cutoff_day) as lab:
        # Snapshot PIT cutoff invariance (0 ULP)
        pp_snap_clean = lab.run_pseudo_prod(
            pipe,
            window=eval_win,
            initial_cash=150_000.0,
            matching="snapshot",
            matching_source=clean_snap,
        )
        pp_snap_contam = lab.run_pseudo_prod(
            pipe,
            window=eval_win,
            initial_cash=150_000.0,
            matching="snapshot",
            matching_source=contaminated_snap,
        )
        np.testing.assert_array_equal(pp_snap_clean.nav, pp_snap_contam.nav)
        np.testing.assert_array_equal(
            pp_snap_clean.realized_weights, pp_snap_contam.realized_weights
        )
        np.testing.assert_array_equal(pp_snap_clean.signals, pp_snap_contam.signals)
        assert pp_snap_clean.summary == pp_snap_contam.summary

        # LOB PIT cutoff invariance (0 ULP)
        pp_lob_clean = lab.run_pseudo_prod(
            pipe,
            window=eval_win,
            initial_cash=150_000.0,
            matching="lob",
            matching_source=clean_mbo,
        )
        pp_lob_contam = lab.run_pseudo_prod(
            pipe,
            window=eval_win,
            initial_cash=150_000.0,
            matching="lob",
            matching_source=contaminated_mbo,
        )
        np.testing.assert_array_equal(pp_lob_clean.nav, pp_lob_contam.nav)
        np.testing.assert_array_equal(
            pp_lob_clean.realized_weights, pp_lob_contam.realized_weights
        )
        np.testing.assert_array_equal(pp_lob_clean.signals, pp_lob_contam.signals)
        assert pp_lob_clean.summary == pp_lob_contam.summary

        # Lookahead window > cutoff raises LookaheadError on both tiers
        oob_win = (dates[4].isoformat(), dates[-1].isoformat())
        with pytest.raises(al.LookaheadError):
            lab.run_pseudo_prod(
                pipe,
                window=oob_win,
                matching="snapshot",
                matching_source=contaminated_snap,
            )
        with pytest.raises(al.LookaheadError):
            lab.run_pseudo_prod(
                pipe,
                window=oob_win,
                matching="lob",
                matching_source=contaminated_mbo,
            )


# ---------------------------------------------------------------------------
# 5. Real-Data Schema Integration Tests (guarded with skipif)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not REAL_FUTURES_L1_PATH.exists(),
    reason=f"real CN futures L1 sample not present at {REAL_FUTURES_L1_PATH}",
)
def test_af108_real_data_cn_futures_l1_snapshot(tmp_path: Path):
    """Real-data schema integration: CN Futures L1 parquet (`IF2310`, `2023-10-18`)
    with `SessionClock('cn_futures')` under `matching='snapshot'`."""
    dates = [dt.date(2023, 10, 17), dt.date(2023, 10, 18)]
    panel_path, cal_path, _ = _write_synthetic_daily_panel(
        tmp_path,
        dates=dates,
        codes=["IF2310"],
        base_price=3_636.0,
        daily_drift=0.0,
        name="fut_l1",
    )
    pipe = al.Pipeline(
        name="real_fut_l1",
        factors={"f": "sig_main"},
        execution=al.ExecutionSpec(
            sizing="nav",
            execution="open",
            booksize=50_000.0,
            fee=0.0001,
            slippage=0.0,
            lot_size=1,
            tradable=False,
        ),
    )

    with _open_lab(panel_path, cal_path, dates, cutoff=dates[-1]) as lab:
        pp = lab.run_pseudo_prod(
            pipe,
            window=("2023-10-18", "2023-10-18"),
            initial_cash=50_000.0,
            matching="snapshot",
            matching_source=al.TableSource(
                REAL_FUTURES_L1_PATH, session_clock="cn_futures"
            ),
        )
        assert pp.matching == "snapshot"
        assert pp.dates == ["2023-10-18"]
        s = pp.summary
        assert s["matching"] == "snapshot"
        assert s["matched_sessions"] >= 1
        assert s["total_orders"] >= 1
        assert (s["filled_orders"] + s["partial_fill_orders"]) >= 1
        assert np.isfinite(s["spread_cost_bps"])
        assert np.isfinite(s["market_impact_bps"])
        assert np.isfinite(s["total_slippage_bps"])
        assert float(pp.cash[-1]) >= 0.0


@pytest.mark.skipif(
    not (
        REAL_WIND_L2_SNAP.exists()
        and REAL_WIND_L2_ORDER.exists()
        and REAL_WIND_L2_TRADE.exists()
    ),
    reason=f"real CN A-share Wind L2 sample not present in {REAL_WIND_L2_DIR}",
)
def test_af108_real_data_cn_ashare_wind_l2_snapshot_and_lob(tmp_path: Path):
    """Real-data schema integration: CN A-share Wind L2 (`000001.SZ`, `2017-01-03`)
    for both 10-level `l2_snapshot` (`matching='snapshot'`) and paired
    `{'orders': l2_order, 'trades': l2_trade}` (`matching='lob'`)."""
    dates = [dt.date(2017, 1, 2), dt.date(2017, 1, 3)]
    panel_path, cal_path, _ = _write_synthetic_daily_panel(
        tmp_path,
        dates=dates,
        codes=["000001.SZ"],
        base_price=9.10,
        daily_drift=0.0,
        name="wind_l2",
    )
    pipe = al.Pipeline(
        name="real_wind_l2",
        factors={"f": "sig_main"},
        execution=al.ExecutionSpec(
            sizing="nav",
            execution="vwap",
            booksize=100_000.0,
            buy_fee=0.0003,
            sell_fee=0.0013,
            slippage=0.0,
            lot_size=100,
            tradable=False,
        ),
    )

    with _open_lab(panel_path, cal_path, dates, cutoff=dates[-1]) as lab:
        pp_snap = lab.run_pseudo_prod(
            pipe,
            window=("2017-01-03", "2017-01-03"),
            initial_cash=100_000.0,
            matching="snapshot",
            matching_source=REAL_WIND_L2_SNAP,
        )
        assert pp_snap.matching == "snapshot"
        assert pp_snap.dates == ["2017-01-03"]
        ss = pp_snap.summary
        assert ss["matched_sessions"] >= 1
        assert ss["total_orders"] >= 1
        assert (ss["filled_orders"] + ss["partial_fill_orders"]) >= 1
        assert np.isfinite(ss["spread_cost_bps"])
        assert np.isfinite(ss["market_impact_bps"])
        assert np.isfinite(ss["total_slippage_bps"])
        assert float(pp_snap.cash[-1]) >= 0.0
        # Sanity check Wind 1e-4 integer price scaling (~9.10 RMB, realistic NAV near 100k)
        assert 80_000.0 < float(pp_snap.nav[-1]) < 120_000.0

        pp_lob_dict = lab.run_pseudo_prod(
            pipe,
            window=("2017-01-03", "2017-01-03"),
            initial_cash=100_000.0,
            matching="lob",
            matching_source={
                "orders": REAL_WIND_L2_ORDER,
                "trades": REAL_WIND_L2_TRADE,
            },
        )
        pp_lob_tuple = lab.run_pseudo_prod(
            pipe,
            window=("2017-01-03", "2017-01-03"),
            initial_cash=100_000.0,
            matching="lob",
            matching_source=(REAL_WIND_L2_ORDER, REAL_WIND_L2_TRADE),
        )
        assert pp_lob_dict.matching == "lob"
        sl = pp_lob_dict.summary
        assert sl["matched_sessions"] >= 1
        assert sl["total_orders"] >= 1
        assert np.isfinite(sl["spread_cost_bps"])
        assert np.isfinite(sl["market_impact_bps"])
        assert np.isfinite(sl["total_slippage_bps"])
        assert float(pp_lob_dict.cash[-1]) >= 0.0
        assert 80_000.0 < float(pp_lob_dict.nav[-1]) < 120_000.0

        # Signal invariance between snapshot and LOB + dict/tuple parity
        np.testing.assert_array_equal(pp_snap.signals, pp_lob_dict.signals)
        np.testing.assert_array_equal(pp_lob_dict.nav, pp_lob_tuple.nav)
        assert pp_lob_dict.summary == pp_lob_tuple.summary
