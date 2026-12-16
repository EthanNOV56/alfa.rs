"""Synthetic end-to-end regression suite covering release-gate Python binding,
ergonomic, and causality fixes (AF-009, AF-023, AF-024, AF-028, AF-038, AF-040,
AF-042, AF-052, AF-085, AF-122, AF-127, AF-145, AF-147, AF-151, MappingProxyType,
Pythonic `__repr__`, and fail-fast spec enum validation).

Synthetic-data discipline: every market panel, event table, intraday bar stream,
L2 depth snapshot, and mock ClickHouse payload in this file is generated
deterministically in memory or under pytest's `tmp_path` (never presented as
live market evidence).
"""

from __future__ import annotations

import datetime as dt
import http.server
import io
import socketserver
import threading
import urllib.parse
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import alfars as al


def _trading_dates(n_days: int, start: dt.date = dt.date(2024, 1, 2)) -> list[dt.date]:
    out: list[dt.date] = []
    cur = start
    while len(out) < n_days:
        if cur.weekday() < 5:
            out.append(cur)
        cur += dt.timedelta(days=1)
    return out


def _make_synthetic_panel(
    *,
    n_days: int = 30,
    codes: list[str] | None = None,
    seed: int = 20260601,
    start: dt.date = dt.date(2024, 1, 2),
) -> tuple[pl.DataFrame, list[dt.date], list[str]]:
    """Build a deterministic synthetic daily OHLCV + style/signal DataFrame."""
    rng = np.random.default_rng(seed)
    syms = codes or [f"0000{i:02d}.SZ" for i in range(1, 9)]
    dates = _trading_dates(n_days, start=start)
    rows: list[dict[str, Any]] = []
    px = np.linspace(10.0, 25.0, len(syms), dtype=np.float64)
    for t, day in enumerate(dates):
        rets = rng.normal(0.0005, 0.015, size=len(syms))
        for j, code in enumerate(syms):
            prev_c = float(px[j])
            open_p = max(1.0, prev_c * (1.0 + float(rng.normal(0.0, 0.003))))
            close_p = max(1.0, prev_c * (1.0 + float(rets[j])))
            high_p = max(open_p, close_p) * 1.01
            low_p = min(open_p, close_p) * 0.99
            vwap_p = 0.5 * (open_p + close_p)
            vol = float(10_000.0 * (j + 1) + 500.0 * (t % 5))
            rows.append(
                {
                    "trade_date": day,
                    "ts_code": code,
                    "open": round(open_p, 4),
                    "high": round(high_p, 4),
                    "low": round(low_p, 4),
                    "close": round(close_p, 4),
                    "prev_close": round(prev_c, 4),
                    "vwap": round(vwap_p, 4),
                    "volume": vol,
                    "amount": round(vol * vwap_p, 2),
                    "adj_factor": 1.0,
                    "tradable": 1.0,
                    "sig_a": float(np.sin(0.35 * t + 0.7 * j) + 0.1 * j),
                    "style_size": float((j - 0.5 * (len(syms) - 1)) / max(1, len(syms))),
                    "style_vol": float(0.1 + 0.05 * ((t + j) % 4)),
                }
            )
            px[j] = close_p
    return pl.DataFrame(rows), dates, syms


# ---------------------------------------------------------------------------
# 1. AF-040: TableJoin accepts TableSource(df), pl.DataFrame, and Parquet str
# ---------------------------------------------------------------------------


def test_af040_table_join_accepts_table_source_df_and_str_path(tmp_path: Path) -> None:
    """AF-040: `TableJoin` produces identical joined panels whether its source is
    a `TableSource(df)`, a raw `pl.DataFrame`, or a Parquet `str` path.
    """
    base_df, dates, codes = _make_synthetic_panel(n_days=12, codes=["A", "B", "C", "D"], seed=40)
    side_rows = [
        {
            "trade_date": d,
            "ts_code": c,
            "side_metric": float((t + 1) * 10 + j),
        }
        for t, d in enumerate(dates)
        for j, c in enumerate(codes)
    ]
    side_df = pl.DataFrame(side_rows)
    side_path = tmp_path / "side_metric.parquet"
    side_df.write_parquet(side_path)

    mats: list[np.ndarray] = []
    for src in (al.TableSource(side_df), side_df, str(side_path)):
        spec = al.DataSpec(
            primary=al.TableSource(base_df),
            joins=[
                al.TableJoin(
                    source=src,
                    on=("ts_code", "trade_date"),
                    fields=["side_metric"],
                )
            ],
            allow_custom_fields=True,
        )
        with al.AlfarsLab.from_data_spec(
            spec,
            cutoff=dates[-1].isoformat(),
            data_range=(dates[0].isoformat(), dates[-1].isoformat()),
        ) as lab:
            fac = lab.factor.eval("side_metric")
            mats.append(np.asarray(fac.values, dtype=np.float64))

    assert np.array_equal(mats[0], mats[1], equal_nan=True)
    assert np.array_equal(mats[0], mats[2], equal_nan=True)
    assert np.isfinite(mats[0][1:, :]).all()


# ---------------------------------------------------------------------------
# 2. AF-052: Dense >=50,000-row EventCountJoin + audit_truncation(tol=0.0)
# ---------------------------------------------------------------------------


def test_af052_dense_event_count_join_50k_rows_and_truncation_audit() -> None:
    """AF-052: `EventCountJoin` over >=50,000 dense synthetic event rows stays
    exact against a pure-Python oracle and passes `audit_truncation(tol=0.0)`.
    """
    codes = [f"S{i:02d}" for i in range(20)]
    base_df, dates, _ = _make_synthetic_panel(n_days=25, codes=codes, seed=52)

    # 20 symbols * 25 dates * 105 events per (symbol, date) = 52,500 event rows
    n_per_pair = 105
    evt_dates = np.repeat(np.array(dates, dtype=object), len(codes) * n_per_pair)
    evt_codes = np.tile(np.repeat(np.array(codes, dtype=object), n_per_pair), len(dates))
    evt_flags = np.tile(np.arange(n_per_pair, dtype=np.float64) % 3 == 0, len(dates) * len(codes))
    events_df = pl.DataFrame(
        {
            "ts_code": evt_codes.tolist(),
            "ann_date": evt_dates.tolist(),
            "evt_flag": evt_flags.astype(np.float64).tolist(),
        }
    )
    assert len(events_df) == 52_500

    spec = al.DataSpec(
        primary=al.TableSource(base_df),
        joins=[
            al.EventCountJoin(
                source=events_df,
                by="ts_code",
                date_col="ann_date",
                predicate="evt_flag > 0",
                window_td=5,
                alias="evt_cnt_5d",
            )
        ],
        allow_custom_fields=True,
    )
    with al.AlfarsLab.from_data_spec(
        spec,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    ) as lab:
        fac = lab.factor.eval("evt_cnt_5d")
        vals = np.asarray(fac.values, dtype=np.float64)
        # Each day has 35 matching events (105 / 3). Because Factor is lagged by 1 session,
        # row t reflects the 5-trading-day count ending at t - 1 -> 5 * 35 = 175 once t >= 5.
        assert np.allclose(vals[5:, :], 175.0, atol=1e-12)

        rep = lab.audit_truncation(
            lambda sub: sub.factor.eval("evt_cnt_5d"),
            trunc_dates=[dates[10].isoformat(), dates[18].isoformat()],
            tol=0.0,
        )
        assert rep.passed is True
        assert rep.max_abs_diff == 0.0


# ---------------------------------------------------------------------------
# 3. AF-085: group_cumfrac_mask, intraday_same_slot_agg ('std', 'cs_regresi'),
#    and daily DSL fail-closed rejection
# ---------------------------------------------------------------------------


def test_af085_intraday_cumfrac_std_cs_regresi_and_daily_dsl_reject() -> None:
    """AF-085: verify `group_cumfrac_mask`, `intraday_same_slot_agg` (`std` and
    `cs_regresi`), and fail-closed rejection of intraday-only operators in daily DSL.
    """
    codes = ["A", "B"]
    dates = _trading_dates(6, start=dt.date(2024, 2, 1))
    daily_df, _, _ = _make_synthetic_panel(n_days=6, codes=codes, start=dates[0], seed=85)

    slots = ["09:35:00", "10:00:00", "10:30:00", "14:30:00"]
    bar_rows: list[dict[str, Any]] = []
    for t, day in enumerate(dates):
        for j, code in enumerate(codes):
            for s_idx, hhmmss in enumerate(slots):
                vol = float(100.0 + 15.0 * t + 7.0 * s_idx + 20.0 * j)
                score = float(10.0 - s_idx + 0.1 * j)
                x_val = float(1.0 + s_idx + 0.5 * t)
                y_val = float(2.0 * x_val + 0.5 * (t % 3) + 0.25 * j)
                bar_rows.append(
                    {
                        "ts_code": code,
                        "trade_date": day,
                        "timestamp": f"{day.isoformat()} {hhmmss}",
                        "bar_time": float((s_idx + 1) * 100),
                        "bar_vol": vol,
                        "bar_score": score,
                        "bar_x": x_val,
                        "bar_y": y_val,
                    }
                )
    bars_df = pl.DataFrame(bar_rows)
    bars_src = al.TableSource(
        bars_df,
        frequency="5m",
        timestamp_col="timestamp",
        session_clock=al.SessionClock.cn_equity(),
    )

    spec = al.DataSpec(
        primary=al.TableSource(daily_df),
        joins=[
            al.IntradayRollupJoin(
                source=bars_src,
                by="ts_code",
                bar_derived=[
                    ("m_top", "group_cumfrac_mask(bar_score, 0.5, bar_vol, 1)"),
                    ("slot_std", "intraday_same_slot_agg(bar_vol, bar_time, 5, 'std', 2, 1)"),
                    (
                        "slot_res",
                        "intraday_same_slot_agg(bar_y, bar_time, 5, 'cs_regresi', 2, 1, bar_x)",
                    ),
                ],
                aggs={
                    "top_cnt": "sum(m_top)",
                    "mean_slot_std": "mean(slot_std)",
                    "mean_slot_res": "mean(slot_res)",
                },
            )
        ],
        allow_custom_fields=True,
    )
    with al.AlfarsLab.from_data_spec(
        spec,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    ) as lab:
        top_cnt = np.asarray(lab.factor.eval("top_cnt").values, dtype=np.float64)
        slot_std = np.asarray(lab.factor.eval("mean_slot_std").values, dtype=np.float64)
        slot_res = np.asarray(lab.factor.eval("mean_slot_res").values, dtype=np.float64)

        # Row 0 is lagged NaN; rows 1..5 have >= 1 bar selected by 50% cumulative fraction mask
        assert np.all(top_cnt[1:, :] >= 1.0) and np.all(top_cnt[1:, :] <= 4.0)
        # By day index >= 3 (after 1-day factor lag -> >= 2 prior days of history),
        # sample std of a linear 15.0 * t sequence is strictly positive and finite.
        assert np.all(np.isfinite(slot_std[3:, :])) and np.all(slot_std[3:, :] > 0.0)
        assert np.all(np.isfinite(slot_res[3:, :]))

    # Intraday-only operators MUST be rejected in daily DataSpec.derived
    for bad_expr in (
        "group_cumfrac_mask(close, 0.5)",
        "intraday_same_slot_agg(volume, close, 5, 'std', 2, 1)",
    ):
        bad_spec = al.DataSpec(
            primary=al.TableSource(daily_df),
            derived={"bad_col": bad_expr},
            allow_custom_fields=True,
        )
        with pytest.raises((ValueError, RuntimeError)):
            al.AlfarsLab.from_data_spec(bad_spec, cutoff=dates[-1].isoformat())


# ---------------------------------------------------------------------------
# 4. AF-145: UniverseSpec + cs_count / cs_rank_desc / cs_rank_band / cs_top_k
# ---------------------------------------------------------------------------


def test_af145_universe_spec_with_cs_count_rank_desc_band_and_top_k() -> None:
    """AF-145: verify `UniverseSpec` combined with `cs_count`, `cs_rank_desc`,
    `cs_rank_band`, and `cs_top_k` matches an independent NumPy oracle.
    """
    codes = ["A", "B", "C", "D", "E"]
    df, dates, _ = _make_synthetic_panel(n_days=10, codes=codes, seed=145)
    # Deterministic distinct prices & a liquidity universe excluding symbol "A" (smallest volume)
    u_liq = al.UniverseSpec(
        name="u_liq",
        expr="volume >= 20000",
        description="Synthetic liquid subset excluding smallest-volume symbol",
    )
    spec = al.DataSpec(
        primary=al.TableSource(df),
        universes=[u_liq],
        allow_custom_fields=True,
    )
    with al.AlfarsLab.from_data_spec(
        spec,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    ) as lab:
        close_v = np.asarray(lab.factor.eval("close", mask="u_liq").values, dtype=np.float64)
        cnt = np.asarray(lab.factor.eval("cs_count(close)", mask="u_liq").values, dtype=np.float64)
        rdesc = np.asarray(
            lab.factor.eval("cs_rank_desc(close)", mask="u_liq").values, dtype=np.float64
        )
        band = np.asarray(
            lab.factor.eval("cs_rank_band(close, 2, 3)", mask="u_liq").values, dtype=np.float64
        )
        topk = np.asarray(
            lab.factor.eval("cs_top_k(close, 2)", mask="u_liq").values, dtype=np.float64
        )
        band12 = np.asarray(
            lab.factor.eval("cs_rank_band(close, 1, 2)", mask="u_liq").values, dtype=np.float64
        )

        # Symbol "A" (col 0) is masked out -> NaN on all active rows (t >= 1)
        assert np.all(np.isnan(cnt[1:, 0]))
        assert np.allclose(cnt[1:, 1:], 4.0, atol=1e-12)
        assert np.array_equal(topk, band12, equal_nan=True)

        # Cross-check row-by-row against NumPy descending ranks over valid entries
        for t in range(1, len(dates)):
            row = close_v[t, 1:]
            order = np.argsort(-row)  # descending
            expected_rank_1based = np.empty(4, dtype=np.float64)
            for pos, idx in enumerate(order, start=1):
                expected_rank_1based[idx] = float(pos)
            assert np.allclose(rdesc[t, 1:], expected_rank_1based, atol=1e-12)
            assert np.allclose(
                band[t, 1:],
                ((expected_rank_1based >= 2) & (expected_rank_1based <= 3)).astype(np.float64),
                atol=1e-12,
            )
            assert np.allclose(
                topk[t, 1:],
                (expected_rank_1based <= 2).astype(np.float64),
                atol=1e-12,
            )


# ---------------------------------------------------------------------------
# 5. AF-147: In-process ClickHouse mock — callback audit_truncation has ZERO
#    GIL deadlock + run_pseudo_prod(matching="snapshot", matching_source=ch)
# ---------------------------------------------------------------------------


def test_af147_clickhouse_callback_audit_no_gil_deadlock_and_snapshot_matching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AF-147: in-process Python ClickHouse HTTP mock completes callback
    `audit_truncation` without GIL deadlock (via detached clone) and feeds
    `run_pseudo_prod(matching='snapshot', matching_source=ch_snap)`.
    """
    codes = ["000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ"]
    dates = _trading_dates(16, start=dt.date(2024, 3, 1))
    daily_rows: list[dict[str, Any]] = []
    snap_rows: list[dict[str, Any]] = []
    for t, day in enumerate(dates):
        ymd = int(day.strftime("%Y%m%d"))
        day_iso = day.isoformat()
        for j, code in enumerate(codes):
            px_open = round(100.0 + 0.4 * t + 1.5 * j, 4)
            px_close = round(px_open * (1.0 + 0.002 * ((t + j) % 3 - 1)), 4)
            px_prev = round(100.0 + 0.4 * max(t - 1, 0) + 1.5 * j, 4)
            px_vwap = round(0.5 * (px_open + px_close), 4)
            daily_rows.append(
                {
                    "trade_date": ymd,
                    "ts_code": code,
                    "open": px_open,
                    "high": round(max(px_open, px_close) * 1.01, 4),
                    "low": round(min(px_open, px_close) * 0.99, 4),
                    "close": px_close,
                    "prev_close": px_prev,
                    "vwap": px_vwap,
                    "volume": 500_000.0,
                    "amount": round(500_000.0 * px_vwap, 2),
                    "adj_factor": 1.0,
                    "tradable": 1.0,
                }
            )
            for hhmmss in ("09:30:03", "10:30:00", "14:55:00"):
                snap_rows.append(
                    {
                        "trade_date": ymd,
                        "ts_code": code,
                        "timestamp": f"{day_iso} {hhmmss}",
                        "bid_px_1": round(px_open * 0.999, 4),
                        "bid_sz_1": 50_000.0,
                        "bid_px_2": round(px_open * 0.996, 4),
                        "bid_sz_2": 50_000.0,
                        "ask_px_1": round(px_open * 1.001, 4),
                        "ask_sz_1": 50_000.0,
                        "ask_px_2": round(px_open * 1.004, 4),
                        "ask_sz_2": 50_000.0,
                        "last_px": px_open,
                    }
                )

    daily_df = pl.DataFrame(daily_rows)
    snap_df = pl.DataFrame(snap_rows)

    class _MockCHHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            sql = self.rfile.read(length).decode("utf-8", errors="replace")
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            assert qs.get("readonly") == ["1"]

            df = snap_df if "ch_snap" in sql else daily_df
            # Honor `<= YYYYMMDD` cutoff pushdown dynamically.
            import re

            m_le = re.search(r"<=\s*(\d{8})", sql)
            if m_le:
                df = df.filter(pl.col("trade_date") <= int(m_le.group(1)))
            m_ge = re.search(r">=\s*(\d{8})", sql)
            if m_ge:
                df = df.filter(pl.col("trade_date") >= int(m_ge.group(1)))

            buf = io.BytesIO()
            pq.write_table(pa.Table.from_pydict(df.to_dict(as_series=False)), buf)
            payload = buf.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    class _ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    srv = _ThreadedServer(("127.0.0.1", 0), _MockCHHandler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()

    monkeypatch.setenv("ALFARS_CH_URL", f"http://127.0.0.1:{port}/")
    monkeypatch.setenv("ALFARS_CH_USER", "test_user")
    monkeypatch.setenv("ALFARS_CH_PASSWORD", "test_pw")
    monkeypatch.setenv("ALFARS_CH_DATABASE", "test_db")

    daily_cols = list(daily_df.columns)
    snap_cols = list(snap_df.columns)
    try:
        ch_daily = al.TableSource.from_clickhouse(
            "ch_daily",
            columns=daily_cols,
            date_format="ymd_int",
        )
        ch_snap = al.TableSource.from_clickhouse(
            "ch_snap",
            columns=snap_cols,
            date_format="ymd_int",
            frequency="tick",
            timestamp_col="timestamp",
            session_clock=al.SessionClock.cn_equity(),
        )
        with al.AlfarsLab.from_data_spec(
            al.DataSpec(primary=ch_daily),
            cutoff=dates[-1].isoformat(),
            data_range=(dates[0].isoformat(), dates[-1].isoformat()),
        ) as lab:
            # Previously deadlocked waiting on GIL while HTTP client awaited Python server thread.
            rep = lab.audit_truncation(
                lambda sub: sub.factor.eval("cs_rank(close / ts_delay(close, 1) - 1.0)"),
                trunc_dates=[dates[8].isoformat(), dates[12].isoformat()],
                tol=0.0,
            )
            assert rep.passed is True
            assert rep.max_abs_diff == 0.0

            pipe = al.Pipeline(
                factors={"mom": "cs_rank(close / ts_delay(close, 1) - 1.0)"},
                optimizer=al.BookSpec(
                    solver="kkt", mode="long_only", max_weight=0.4, target_sum=1.0
                ),
                execution=al.ExecutionSpec(
                    tier="t2", sizing="nav", execution="open", fee=0.0005, tradable=True
                ),
            )
            pp = lab.run_pseudo_prod(
                pipe,
                window=(dates[4].isoformat(), dates[-1].isoformat()),
                initial_cash=200_000.0,
                matching="snapshot",
                matching_source=ch_snap,
            )
            assert np.all(np.isfinite(pp.nav)) and float(pp.nav[-1]) > 0.0
            assert pp.summary["matched_sessions"] > 0
            assert pp.summary["fill_rate"] > 0.0
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 6. AF-038: Zero-match glob / empty file list raises FileNotFoundError
# ---------------------------------------------------------------------------


def test_af038_zero_match_glob_raises_file_not_found_error(tmp_path: Path) -> None:
    """AF-038: zero-match globs and empty file lists map to `FileNotFoundError`
    rather than generic `RuntimeError`.
    """
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    other_dir = tmp_path / "other_dir"
    other_dir.mkdir()
    pl.DataFrame(
        {"ts_code": ["A"], "trade_date": [dt.date(2024, 1, 2)], "close": [10.0]}
    ).write_parquet(other_dir / "actual.parquet")

    for src in (
        al.TableSource(empty_dir, glob="*.parquet"),
        al.TableSource(other_dir, glob="no_match_*.parquet"),
        al.TableSource([]),
    ):
        with pytest.raises(FileNotFoundError):
            al.AlfarsLab.from_data_spec(al.DataSpec(primary=src))


# ---------------------------------------------------------------------------
# 7. AF-028: lab.set_execution inheritance in run_pipeline / run_pipelines /
#    run_pseudo_prod + BacktestSpec in backtest_many
# ---------------------------------------------------------------------------


def test_af028_set_execution_inheritance_override_and_backtest_many_spec() -> None:
    """AF-028: `lab.set_execution(spec)` is inherited by `run_pipeline`,
    `run_pipelines`, and `run_pseudo_prod` when `pipeline.execution is None`,
    while explicit `pipeline.execution` / `execution=` overrides win. Also covers
    `BacktestSpec` inside `lab.backtest_many(...)`.
    """
    df, dates, _ = _make_synthetic_panel(n_days=25, seed=28)
    inf_win = (dates[5].isoformat(), dates[-1].isoformat())
    opt = al.BookSpec(solver="kkt", mode="long_only", max_weight=0.35, target_sum=1.0)
    exec_high_fee = al.ExecutionSpec(
        tier="t2", sizing="nav", execution="open", fee=0.01, booksize=250_000.0, tradable=True
    )
    exec_zero_fee = al.ExecutionSpec(
        tier="t2", sizing="nav", execution="open", fee=0.0, booksize=250_000.0, tradable=True
    )
    pipe_no_exec = al.Pipeline(factors={"a": "cs_rank(sig_a)"}, optimizer=opt)
    pipe_explicit_zero = al.Pipeline(
        factors={"a": "cs_rank(sig_a)"}, optimizer=opt, execution=exec_zero_fee
    )
    pipe_explicit_high = al.Pipeline(
        factors={"a": "cs_rank(sig_a)"}, optimizer=opt, execution=exec_high_fee
    )

    with al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    ) as lab:
        # Without set_execution: pipeline without execution runs without backtest (unchanged).
        run_no_default = lab.run_pipeline(pipe_no_exec, inference_window=inf_win)
        assert run_no_default.backtest is None

        # Set lab-level default execution.
        lab.set_execution(exec_high_fee)

        run_inherited = lab.run_pipeline(pipe_no_exec, inference_window=inf_win)
        run_explicit_hi = lab.run_pipeline(pipe_explicit_high, inference_window=inf_win)
        run_explicit_lo = lab.run_pipeline(pipe_explicit_zero, inference_window=inf_win)
        assert run_inherited.backtest is not None
        assert run_inherited.backtest.metrics["total_return"] == pytest.approx(
            run_explicit_hi.backtest.metrics["total_return"], abs=1e-12
        )
        assert (
            run_explicit_lo.backtest.metrics["total_return"]
            > run_inherited.backtest.metrics["total_return"]
        )

        # run_pipelines batch inheritance + override.
        cmp = lab.run_pipelines(
            {"inherit": pipe_no_exec, "override_zero": pipe_explicit_zero},
            inference_window=inf_win,
        )
        assert cmp.runs["inherit"].backtest is not None
        assert cmp.runs["inherit"].backtest.metrics["total_return"] == pytest.approx(
            run_inherited.backtest.metrics["total_return"], abs=1e-12
        )
        assert (
            cmp.runs["override_zero"].backtest.metrics["total_return"]
            > cmp.runs["inherit"].backtest.metrics["total_return"]
        )

        # run_pseudo_prod inherits set_execution when both pipeline.execution and kwarg are None.
        pp_inherit = lab.run_pseudo_prod(pipe_no_exec, window=inf_win, initial_cash=250_000.0)
        pp_explicit_hi = lab.run_pseudo_prod(
            pipe_no_exec, window=inf_win, initial_cash=250_000.0, execution=exec_high_fee
        )
        pp_override_kw = lab.run_pseudo_prod(
            pipe_no_exec, window=inf_win, initial_cash=250_000.0, execution=exec_zero_fee
        )
        pp_override_pipe = lab.run_pseudo_prod(
            pipe_explicit_zero, window=inf_win, initial_cash=250_000.0
        )
        assert np.allclose(pp_inherit.nav, pp_explicit_hi.nav, atol=1e-10)
        assert float(pp_override_kw.nav[-1]) > float(pp_inherit.nav[-1])
        assert np.allclose(pp_override_pipe.nav, pp_override_kw.nav, atol=1e-10)

        # BacktestSpec in backtest_many
        sig = lab.factor.eval("cs_rank(sig_a)")
        bm = lab.backtest_many(
            {
                "zero_fee": al.BacktestSpec(sig, optimizer=opt, exec=exec_zero_fee),
                "high_fee": al.BacktestSpec(sig, optimizer=opt, exec=exec_high_fee),
            },
            window=inf_win,
        )
        assert bm["zero_fee"].metrics["total_return"] > bm["high_fee"].metrics["total_return"]


# ---------------------------------------------------------------------------
# 8. AF-023 + MappingProxyType: named style dict + style_bounds + Mapping support
# ---------------------------------------------------------------------------


def test_af023_named_style_dict_bounds_and_mapping_proxy_support() -> None:
    """AF-023: `BookSpec(styles={'size': 'style_size'}, style_bounds={'size': 0.2})`
    retains dict labels across `optimize`, `run_pipeline`, `run_pseudo_prod`,
    `predict_live`, and `to_dict`/`from_dict`, and supports `MappingProxyType`
    on every mapping argument without silent value drop.
    """
    df, dates, codes = _make_synthetic_panel(n_days=25, seed=23)
    inf_win = (dates[8].isoformat(), dates[-1].isoformat())

    spec_named = al.BookSpec(
        solver="qp",
        mode="long_only",
        covariance="diagonal",
        cov_lookback=6,
        cov_min_obs=3,
        max_weight=0.5,
        target_sum=1.0,
        styles={"size": "style_size", "vol": "style_vol"},
        style_bounds={"size": 0.08, "vol": 0.30},
    )
    # Round-trip preserves named dict styles and style_bounds
    d_named = spec_named.to_dict()
    assert d_named["styles"] == {"size": "style_size", "vol": "style_vol"}
    assert d_named["style_bounds"] == {"size": 0.08, "vol": 0.30}
    spec_rt = al.BookSpec.from_dict(MappingProxyType(d_named))
    assert spec_rt.to_dict() == d_named

    # List mode continues to round-trip as list
    spec_list = al.BookSpec(
        solver="qp",
        mode="long_only",
        covariance="diagonal",
        cov_lookback=6,
        cov_min_obs=3,
        max_weight=0.5,
        target_sum=1.0,
        styles=["style_size"],
        style_bounds={"style_size": 0.08},
    )
    assert spec_list.to_dict()["styles"] == ["style_size"]
    assert al.BookSpec.from_dict(spec_list.to_dict()).to_dict() == spec_list.to_dict()

    # MappingProxyType across styles, style_bounds, group, target_sum, gross_limit, risk_budgets
    spec_proxy = al.BookSpec(
        solver="qp",
        mode="long_only",
        covariance="diagonal",
        cov_lookback=6,
        cov_min_obs=3,
        max_weight=0.5,
        styles=MappingProxyType({"size": "style_size"}),
        style_bounds=MappingProxyType({"size": 0.08}),
        group=MappingProxyType({c: ("G0" if i < 4 else "G1") for i, c in enumerate(codes)}),
        target_sum=MappingProxyType({d.isoformat(): 1.0 for d in dates}),
    )
    assert spec_proxy.to_dict()["styles"] == {"size": "style_size"}
    assert spec_proxy.to_dict()["style_bounds"] == {"size": 0.08}

    spec_rb_proxy = al.BookSpec(
        solver="risk_budget",
        mode="long_only",
        covariance="diagonal",
        cov_lookback=6,
        cov_min_obs=3,
        max_weight=0.5,
        risk_budgets=MappingProxyType({c: 1.0 for c in codes}),
    )
    assert isinstance(spec_rb_proxy.risk_budgets, dict)

    with al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    ) as lab:
        sig = lab.factor.eval("cs_rank(sig_a)")
        size_vals = np.asarray(lab.factor.eval("style_size").values, dtype=np.float64)

        opt_res = lab.opt.optimize(sig, spec=spec_named)
        w = np.asarray(opt_res.values, dtype=np.float64)
        for t in range(8, len(dates)):
            exposure = abs(float(np.nansum(w[t] * size_vals[t])))
            assert exposure <= 0.08 + 1e-4

        opt_proxy_res = lab.opt.optimize(sig, spec=spec_proxy)
        assert np.all(np.isfinite(opt_proxy_res.values[8:]))

        pipe = al.Pipeline(
            factors={"a": "cs_rank(sig_a)"},
            optimizer=spec_named,
            execution=al.ExecutionSpec(tier="t2", sizing="nav", execution="open", fee=0.0005),
        )
        run = lab.run_pipeline(pipe, inference_window=inf_win)
        pp = lab.run_pseudo_prod(pipe, window=inf_win, initial_cash=100_000.0)
        live = lab.predict_live(pipe, as_of=dates[-1].isoformat())
        assert run.opt is not None
        assert np.all(np.isfinite(pp.nav))
        assert live.target_weights is not None


# ---------------------------------------------------------------------------
# 9. AF-127 / AF-042: audit_truncation with BookSpec containing Factor planes
# ---------------------------------------------------------------------------


def test_af127_af042_audit_truncation_with_book_spec_factor_planes() -> None:
    """AF-127 / AF-042: `Pipeline.fingerprint` and `lab.audit_truncation(pipe)`
    succeed when `BookSpec` carries in-memory `Factor` planes (`risk_budgets`,
    `target_sum`, `gross_limit`, `max_weight`), while `to_dict()` / `to_json()`
    continue to fail closed.
    """
    codes = ["A", "B", "C", "D"]
    df, dates, _ = _make_synthetic_panel(n_days=22, codes=codes, seed=127)
    date_strs = [d.isoformat() for d in dates]

    with al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    ) as lab:
        rb_mat_1 = np.tile(np.array([[0.1, 0.2, 0.3, 0.4]]), (len(dates), 1))
        rb_mat_1[0, :] = np.nan
        f_rb_1 = lab.factor.from_matrix(
            date_strs, codes, rb_mat_1, name="rb_plane_1", already_lagged=True
        )
        rb_mat_2 = np.tile(np.array([[0.4, 0.3, 0.2, 0.1]]), (len(dates), 1))
        rb_mat_2[0, :] = np.nan
        f_rb_2 = lab.factor.from_matrix(
            date_strs, codes, rb_mat_2, name="rb_plane_2", already_lagged=True
        )
        ts_mat = np.full((len(dates), len(codes)), 0.9, dtype=np.float64)
        ts_mat[0, :] = np.nan
        f_ts = lab.factor.from_matrix(
            date_strs, codes, ts_mat, name="ts_plane", already_lagged=True
        )

        opt_rb_1 = al.BookSpec(
            solver="risk_budget",
            mode="long_only",
            covariance="diagonal",
            cov_lookback=6,
            cov_min_obs=3,
            max_weight=0.6,
            risk_budgets=f_rb_1,
            target_sum=f_ts,
        )
        opt_rb_2 = al.BookSpec(
            solver="risk_budget",
            mode="long_only",
            covariance="diagonal",
            cov_lookback=6,
            cov_min_obs=3,
            max_weight=0.6,
            risk_budgets=f_rb_2,
            target_sum=f_ts,
        )
        pipe_1 = al.Pipeline(optimizer=opt_rb_1)
        pipe_2 = al.Pipeline(optimizer=opt_rb_2)

        # Fail-closed serialization invariant preserved
        with pytest.raises(ValueError, match="cannot be serialized"):
            opt_rb_1.to_dict()
        with pytest.raises(ValueError, match="cannot be serialized"):
            pipe_1.to_dict()
        with pytest.raises(ValueError, match="cannot be serialized"):
            pipe_1.to_json()

        # Deterministic fingerprint distinguishes distinct Factor planes
        assert len(pipe_1.fingerprint) == 16
        assert pipe_1.fingerprint != pipe_2.fingerprint

        rep = lab.audit_truncation(
            pipe_1,
            trunc_dates=[dates[12].isoformat(), dates[17].isoformat()],
            tol=0.0,
        )
        assert rep.passed is True
        assert rep.max_abs_diff == 0.0


# ---------------------------------------------------------------------------
# 10. AF-024: limit_rule="cn_cb_pit" and "cn_ashare_pit" e2e enforcement
# ---------------------------------------------------------------------------


def test_af024_limit_rule_cn_cb_pit_and_cn_ashare_pit_e2e() -> None:
    """AF-024: verify end-to-end limit-lock execution blocking under both
    `limit_rule='cn_ashare_pit'` (A-share +/-10%) and `limit_rule='cn_cb_pit'`
    (CB +/-20% post-2022-08-01).
    """
    for symbol, rule, shock_ratio in (
        ("000001.SZ", "cn_ashare_pit", 1.10),
        ("110059.SH", "cn_cb_pit", 1.20),
    ):
        dates = _trading_dates(8, start=dt.date(2024, 4, 1))
        rows: list[dict[str, Any]] = []
        prev_px = 100.0
        for t, day in enumerate(dates):
            if t == 2:
                # One-tick limit-up locked session (open == high == low == close == limit_up)
                px = round(prev_px * shock_ratio, 4)
                open_p = high_p = low_p = close_p = px
            else:
                open_p = round(prev_px * 1.001, 4)
                close_p = round(prev_px * 1.005, 4)
                high_p = round(close_p * 1.01, 4)
                low_p = round(open_p * 0.99, 4)
            rows.append(
                {
                    "trade_date": day,
                    "ts_code": symbol,
                    "open": open_p,
                    "high": high_p,
                    "low": low_p,
                    "close": close_p,
                    "prev_close": prev_px,
                    "vwap": round(0.5 * (open_p + close_p), 4),
                    "volume": 100_000.0,
                    "amount": round(100_000.0 * close_p, 2),
                    "adj_factor": 1.0,
                    "tradable": 1.0,
                }
            )
            prev_px = close_p
        df = pl.DataFrame(rows)
        with al.AlfarsLab.from_dataframe(
            df,
            cutoff=dates[-1].isoformat(),
            data_range=(dates[0].isoformat(), dates[-1].isoformat()),
        ) as lab:
            # Target weight jumps from 0 -> 1 on the limit-locked session (t == 2)
            w_mat = np.zeros((len(dates), 1), dtype=np.float64)
            w_mat[2:, 0] = 1.0
            bt_pit = lab.backtest(
                w_mat,
                dates=[d.isoformat() for d in dates],
                codes=[symbol],
                tier="t2",
                execution="open",
                fee=0.0,
                limit_rule=rule,
                tradable=True,
            )
            bt_none = lab.backtest(
                w_mat,
                dates=[d.isoformat() for d in dates],
                codes=[symbol],
                tier="t2",
                execution="open",
                fee=0.0,
                limit_rule="none",
                tradable=True,
            )
            # Under PIT limit rule, buy on locked day t==2 is blocked -> different turnover/return profile
            to_pit = np.asarray(bt_pit["turnover"], dtype=np.float64)
            to_none = np.asarray(bt_none["turnover"], dtype=np.float64)
            assert to_none[2] > 0.5
            assert to_pit[2] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 11. AF-122: FactorNS.list trimmed status, status=None, and freshness parity
# ---------------------------------------------------------------------------


def test_af122_factor_ns_list_trimmed_status_none_and_freshness_parity(tmp_path: Path) -> None:
    """AF-122: `lab.factor.list(status=' rejected ')` and `lab.factor.list(status=None)`
    apply `.trim()` and `resolve_default_freshness`, matching `FactorWarehouse.list`.
    """
    df, dates, _ = _make_synthetic_panel(
        n_days=35, codes=[f"0000{i:02d}.SZ" for i in range(1, 13)], seed=1220
    )
    wh_dir = tmp_path / "wh_trim"
    with al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    ) as lab:
        lab.configure_factor_warehouse(
            al.FactorWarehouseConfig(
                wh_dir,
                asset_class="cn_equity_trim",
                is_val_max_date=dates[-1].isoformat(),
                minimum_effect=0.35,
                min_monotonicity=0.95,
                require_truncation_audit=False,
                groups=3,
                ic_horizon=1,
            )
        )
        rep = lab.factor.test_batch(
            [{"name": "f_reject_trim", "expression": "cs_rank(sig_a)", "direction": "long"}],
            window=(dates[2].isoformat(), dates[-3].isoformat()),
        )
        assert len(rep.rejected) == 1

        # Whitespace-padded status=" rejected " resolves default freshness -> "any" (NOT "valid")
        p_trim_lab = lab.factor.list(status=" rejected ")
        p_none_lab = lab.factor.list(status=None)
        assert len(p_trim_lab) == 1
        assert len(p_none_lab) == 1

        wh = al.FactorWarehouse.open_readonly(wh_dir, asset_class="cn_equity_trim")
        p_trim_wh = wh.list(status=" rejected ")
        p_none_wh = wh.list(status=None)
        assert len(p_trim_wh) == len(p_trim_lab) == 1
        assert len(p_none_wh) == len(p_none_lab) == 1


# ---------------------------------------------------------------------------
# 12. Pythonic __repr__ (no Rust Debug leaks) + fail-fast spec enum validation
# ---------------------------------------------------------------------------


def test_pythonic_reprs_without_rust_debug_syntax_leaks(tmp_path: Path) -> None:
    """Core spec & report `__repr__` outputs use Python syntax (`None`, `True`,
    `False`, dicts/lists) with zero Rust Debug leaks (`Some(`, `true`, `false`,
    `Named(`, `Scalar(`).
    """
    df, dates, _ = _make_synthetic_panel(n_days=16, seed=72)
    exec_spec = al.ExecutionSpec(
        tier="t2",
        sizing="nav",
        fee_schedule="cn_ashare_pit",
        lot_size=100,
        allow_cash=True,
        contract_multiplier=300.0,
    )
    lin_spec = al.LinearSpec(model="ridge", label="fwd_ret(vwap, 1)", post_zscore=False)
    lgb_spec = al.LgbmSpec(label="fwd_ret(vwap, 1)", post_zscore=True)
    blend_spec = al.BlendSpec(method="rank_average", weights={"a": 0.6, "b": 0.4}, mask="tradable")
    ts_spec = al.TableSource(df, partition_keys=["trade_date"], frequency="1d", timestamp_col="ts")
    u_spec = al.UniverseSpec("u1", "close > 0", parent="u0", description="desc")
    clk_custom = al.SessionClock("custom", sessions=[(34200, 54000)], night_rollover_sec=72000)
    tl_cfg = al.TrialLedgerConfig(tmp_path / "tl", mode="off", is_val_max_date="2024-06-30")

    with al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    ) as lab:
        pipe = al.Pipeline(
            factors={"a": "cs_rank(sig_a)"},
            optimizer=al.BookSpec(solver="kkt", max_weight=0.4, target_sum=1.0),
            execution=al.ExecutionSpec(tier="t2", sizing="nav", execution="open", fee=0.0005),
        )
        live = lab.predict_live(pipe, as_of=dates[-1].isoformat())
        cmp_p = lab.run_pipelines(
            {"p1": pipe}, inference_window=(dates[5].isoformat(), dates[-1].isoformat())
        )
        qr = lab.backtest_quantiles(
            lab.factor.eval("cs_rank(sig_a)"),
            groups=3,
            ic_horizon=1,
            oos_start=dates[8].isoformat(),
        )
        objs = [
            exec_spec,
            lin_spec,
            lgb_spec,
            blend_spec,
            ts_spec,
            u_spec,
            clk_custom,
            tl_cfg,
            live,
            cmp_p,
            cmp_p.comparison,
            qr,
        ]
        for obj in objs:
            r = repr(obj)
            for forbidden in ("Some(", "Named(", "Scalar(", "=true", "=false"):
                assert forbidden not in r, f"Rust Debug syntax {forbidden!r} leaked in repr: {r}"


def test_fail_fast_enum_validation_on_spec_constructors() -> None:
    """`BlendSpec`, `LinearSpec`, and `LgbmSpec` fail fast at construction time
    (and in `from_dict`) with a `ValueError` listing valid enum values.
    """
    with pytest.raises(ValueError, match="rank_average"):
        al.BlendSpec(method="bogus_method")
    with pytest.raises(ValueError, match="renormalize"):
        al.BlendSpec(missing_policy="bogus_policy")
    with pytest.raises(ValueError, match="rank_average"):
        al.BlendSpec.from_dict({"method": "bogus_method"})

    with pytest.raises(ValueError, match="ridge"):
        al.LinearSpec(model="bogus_model")
    with pytest.raises(ValueError, match="expanding"):
        al.LinearSpec(fit_mode="bogus_fit_mode")
    with pytest.raises(ValueError, match="median"):
        al.LinearSpec(impute="bogus_impute")
    with pytest.raises(ValueError, match="cs_rank"):
        al.LinearSpec(feature_transform="bogus_transform")
    with pytest.raises(ValueError, match="ridge"):
        al.LinearSpec.from_dict({"model": "bogus_model"})

    with pytest.raises(ValueError, match="expanding"):
        al.LgbmSpec(fit_mode="bogus_fit_mode")
    with pytest.raises(ValueError, match="cs_rank"):
        al.LgbmSpec(feature_transform="bogus_transform")
    with pytest.raises(ValueError, match="expanding"):
        al.LgbmSpec.from_dict({"fit_mode": "bogus_fit_mode"})


# ---------------------------------------------------------------------------
# 13. AF-151: ClickHouse leaky matching_source raises LookaheadError & writes
#     zero cache files
# ---------------------------------------------------------------------------


def test_af151_pseudo_prod_leaky_clickhouse_snapshot_raises_lookahead_no_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AF-151: `lab.run_pseudo_prod(matching='snapshot', matching_source=ch_leaky)`
    strictly raises `alfars.LookaheadError` (never `ValueError`) and writes zero
    files to `cache_dir` when ClickHouse returns rows beyond `cutoff`.
    """
    codes = ["000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ"]
    dates = _trading_dates(16, start=dt.date(2024, 3, 1))
    cutoff_date = dates[10]

    daily_df, _, _ = _make_synthetic_panel(
        n_days=len(dates), codes=codes, start=dates[0], seed=151
    )
    snap_rows: list[dict[str, Any]] = []
    for t, day in enumerate(dates):
        ymd = int(day.strftime("%Y%m%d"))
        day_iso = day.isoformat()
        for j, code in enumerate(codes):
            px = round(100.0 + 0.4 * t + 1.5 * j, 4)
            snap_rows.append(
                {
                    "trade_date": ymd,
                    "ts_code": code,
                    "timestamp": f"{day_iso} 09:30:03",
                    "bid_px_1": round(px * 0.999, 4),
                    "bid_sz_1": 50_000.0,
                    "ask_px_1": round(px * 1.001, 4),
                    "ask_sz_1": 50_000.0,
                    "last_px": px,
                }
            )
    leaky_snap_df = pl.DataFrame(snap_rows)

    class _LeakySnapCHHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            buf = io.BytesIO()
            # Intentionally ignore cutoff WHERE clause and leak post-cutoff rows.
            pq.write_table(pa.Table.from_pydict(leaky_snap_df.to_dict(as_series=False)), buf)
            payload = buf.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    class _ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    srv = _ThreadedServer(("127.0.0.1", 0), _LeakySnapCHHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    monkeypatch.setenv("ALFARS_CH_URL", f"http://127.0.0.1:{port}/")
    monkeypatch.setenv("ALFARS_CH_USER", "test_user")
    monkeypatch.setenv("ALFARS_CH_PASSWORD", "test_pw")
    monkeypatch.setenv("ALFARS_CH_DATABASE", "test_db")

    cache_dir = tmp_path / "ch_leaky_snap_cache"
    try:
        ch_leaky = al.TableSource.from_clickhouse(
            "ch_snap_leaky",
            columns=list(leaky_snap_df.columns),
            date_format="ymd_int",
            frequency="tick",
            timestamp_col="timestamp",
            session_clock=al.SessionClock.cn_equity(),
            cache_dir=cache_dir,
        )
        with al.AlfarsLab.from_data_spec(
            al.DataSpec(primary=al.TableSource(daily_df)),
            cutoff=cutoff_date.isoformat(),
            data_range=(dates[0].isoformat(), cutoff_date.isoformat()),
        ) as lab:
            pipe = al.Pipeline(
                factors={"mom": "cs_rank(close / ts_delay(close, 1) - 1.0)"},
                optimizer=al.BookSpec(
                    solver="kkt", mode="long_only", max_weight=0.4, target_sum=1.0
                ),
                execution=al.ExecutionSpec(
                    tier="t2", sizing="nav", execution="open", fee=0.0005, tradable=True
                ),
            )
            with pytest.raises(al.LookaheadError) as exc_info:
                lab.run_pseudo_prod(
                    pipe,
                    window=(dates[3].isoformat(), cutoff_date.isoformat()),
                    initial_cash=200_000.0,
                    matching="snapshot",
                    matching_source=ch_leaky,
                )
            assert not isinstance(exc_info.value, ValueError)
            assert not cache_dir.exists() or list(cache_dir.rglob("*")) == []
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 14. AF-009: In-place overwrite of external cal.parquet invalidates market
#     cache for both from_parquet and from_data_spec, and cache_dir=None
#     writes zero files to disk
# ---------------------------------------------------------------------------


def test_af009_external_calendar_overwrite_invalidates_quantile_market_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AF-009: overwriting an external `cal.parquet` in-place (preserving path
    and open trading days inside `data_range`) flips `market_cache_hit` from
    `True` to `False` for both `AlfarsLab.from_parquet(..., calendar_source=...)`
    and `AlfarsLab.from_data_spec(DataSpec(..., calendar=...))`, while
    `cache_dir=None` writes zero files to disk.
    """
    codes = [f"0000{i:02d}.SZ" for i in range(1, 10)]
    panel_df, dates, _ = _make_synthetic_panel(
        n_days=16, codes=codes, start=dt.date(2024, 1, 2), seed=9
    )
    canonical_cols = [
        "trade_date",
        "ts_code",
        "open",
        "high",
        "low",
        "close",
        "prev_close",
        "vwap",
        "volume",
        "amount",
        "adj_factor",
    ]
    pq_path = tmp_path / "panel.parquet"
    cal_path = tmp_path / "cal.parquet"
    panel_df.select(canonical_cols).write_parquet(pq_path)

    base_cal_ymds = [d.strftime("%Y%m%d") for d in dates]
    extra_closed_ymd = (dates[-1] + dt.timedelta(days=1)).strftime("%Y%m%d")
    data_range = (dates[0].isoformat(), dates[-1].isoformat())
    cutoff = dates[-1].isoformat()

    def _write_cal(with_extra_closed_day: bool) -> None:
        ymds = list(base_cal_ymds)
        flags = [1] * len(base_cal_ymds)
        if with_extra_closed_day:
            ymds.append(extra_closed_ymd)
            flags.append(0)
        pl.DataFrame({"cal_date": ymds, "is_open": flags}).write_parquet(cal_path)

    def _open_lab(mode: str) -> al.AlfarsLab:
        if mode == "from_parquet":
            return al.AlfarsLab.from_parquet(
                pq_path,
                calendar_source=cal_path,
                cutoff=cutoff,
                data_range=data_range,
            )
        spec = al.DataSpec(primary=pq_path, calendar=cal_path)
        return al.AlfarsLab.from_data_spec(
            spec,
            cutoff=cutoff,
            data_range=data_range,
        )

    for mode in ("from_parquet", "from_data_spec"):
        # 1) Disk-backed cache_dir: cross-session hit -> in-place overwrite -> miss
        cache_dir = tmp_path / f"market_cache_{mode}"
        cache_dir.mkdir()
        _write_cal(with_extra_closed_day=False)

        with _open_lab(mode) as lab1:
            sig1 = lab1.factor.eval("cs_rank(close / ts_delay(close, 1) - 1.0)")
            rep1 = lab1.backtest_quantiles(sig1, groups=3, ic_horizon=1, cache_dir=cache_dir)
            assert rep1["timings"]["market_cache_hit"] is False

        with _open_lab(mode) as lab2:
            sig2 = lab2.factor.eval("cs_rank(close / ts_delay(close, 1) - 1.0)")
            rep2 = lab2.backtest_quantiles(sig2, groups=3, ic_horizon=1, cache_dir=cache_dir)
            assert rep2["timings"]["market_cache_hit"] is True

        # Overwrite cal.parquet in-place keeping path and data_range open days identical
        _write_cal(with_extra_closed_day=True)

        with _open_lab(mode) as lab3:
            sig3 = lab3.factor.eval("cs_rank(close / ts_delay(close, 1) - 1.0)")
            rep3 = lab3.backtest_quantiles(sig3, groups=3, ic_horizon=1, cache_dir=cache_dir)
            assert rep3["timings"]["market_cache_hit"] is False

        # 2) cache_dir=None: in-session hit -> in-place overwrite -> miss, ZERO disk files
        work_dir = tmp_path / f"no_cache_cwd_{mode}"
        work_dir.mkdir()
        monkeypatch.chdir(work_dir)
        _write_cal(with_extra_closed_day=False)
        before_files = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file())

        with _open_lab(mode) as lab_mem:
            sig_m = lab_mem.factor.eval("cs_rank(close / ts_delay(close, 1) - 1.0)")
            r_cold = lab_mem.backtest_quantiles(sig_m, groups=3, ic_horizon=1, cache_dir=None)
            assert r_cold["timings"]["market_cache_hit"] is False

            r_hit = lab_mem.backtest_quantiles(sig_m, groups=3, ic_horizon=1, cache_dir=None)
            assert r_hit["timings"]["market_cache_hit"] is True

            _write_cal(with_extra_closed_day=True)

            r_inv = lab_mem.backtest_quantiles(sig_m, groups=3, ic_horizon=1, cache_dir=None)
            assert r_inv["timings"]["market_cache_hit"] is False

        after_files = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file())
        assert after_files == before_files
        assert list(work_dir.rglob("*")) == []
