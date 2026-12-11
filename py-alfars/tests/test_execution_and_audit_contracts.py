"""v0.14.0 end-to-end contract & regression tests covering AF-148 through AF-157.

All fixtures below are explicitly synthetic/mathematical test fixtures verifying
PIT causality, truncation invariance (tol=0.0), Matrix-vs-PseudoProd parity,
credential hygiene, and exact external NumPy/Pandas oracle parity.
"""

from __future__ import annotations

import datetime as dt
import http.server
import io
import json
import pathlib
import socketserver
import threading
import zipfile
from typing import Any

import numpy as np
import polars as pl
import pytest

import alfars as al


def _trading_dates(n: int, start: dt.date = dt.date(2024, 1, 2)) -> list[str]:
    out: list[str] = []
    cur = start
    while len(out) < n:
        if cur.weekday() < 5:
            out.append(cur.strftime("%Y%m%d"))
        cur += dt.timedelta(days=1)
    return out


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


# =============================================================================
# AF-148: Declarative RemoteHttpBackend adapter atop DesensitizedBundle
# =============================================================================


def test_af148_remote_http_backend_roundtrip_hygiene_and_fail_closed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dates = _trading_dates(30)
    rng = np.random.default_rng(148)
    codes = ["000001.SZ", "000002.SZ", "600000.SH", "600519.SH"]
    rows = []
    px = np.array([10.0, 15.0, 20.0, 50.0])
    for d in dates:
        px = px * np.exp(rng.normal(0.0, 0.015, size=len(codes)))
        for i, c in enumerate(codes):
            rows.append(
                {
                    "trade_date": d,
                    "ts_code": c,
                    "open": float(px[i]),
                    "high": float(px[i] * 1.01),
                    "low": float(px[i] * 0.99),
                    "close": float(px[i]),
                    "volume": 100_000.0,
                    "amount": float(px[i] * 100_000.0),
                    "adj_factor": 1.0,
                }
            )

    received_log: list[dict[str, Any]] = []
    mode = {"behavior": "ok"}

    class _MockMLWorker(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            bid = self.headers.get("X-Alfars-Bundle-Id", "")
            auth = self.headers.get("Authorization", "")
            received_log.append(
                {"bundle_id": bid, "auth": auth, "content_type": self.headers.get("Content-Type"), "bytes": raw}
            )

            if mode["behavior"] == "http_500":
                msg = b"remote error on http://127.0.0.1:9999 with secret_tok_af148_xyz"
                self.send_response(500)
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)
                return

            if mode["behavior"] == "redirect":
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1:1/steal")
                self.end_headers()
                return

            # Parse zero-PII ZIP bundle and produce deterministic predictions from features.npy
            with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
                names = set(zf.namelist())
                manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
                feats = np.load(io.BytesIO(zf.read("features.npy")))
                mask = np.load(io.BytesIO(zf.read("mask.npy")))

            # Simple deterministic model: mean across feature axis where masked
            preds = np.nanmean(feats, axis=2).astype(np.float64)
            preds = np.where(mask, preds, np.nan)
            buf = io.BytesIO()
            np.save(buf, preds)
            out_bytes = buf.getvalue()

            received_log[-1]["zip_names"] = names
            received_log[-1]["preds"] = preds

            resp_bid = "deadbeef" * 4 if mode["behavior"] == "bad_bundle_id" else manifest["bundle_id"]
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("X-Alfars-Bundle-Id", resp_bid)
            self.send_header("Content-Length", str(len(out_bytes)))
            self.end_headers()
            self.wfile.write(out_bytes)

    srv = _ThreadedHTTPServer(("127.0.0.1", 0), _MockMLWorker)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    secret_url = f"http://127.0.0.1:{port}/train"
    secret_token = "secret_tok_af148_xyz"
    secret_hdr_val = "hdr_secret_af148_999"
    monkeypatch.setenv("ALFARS_ML_REMOTE_URL", secret_url)
    monkeypatch.setenv("ALFARS_ML_REMOTE_TOKEN", secret_token)

    try:
        backend = al.RemoteHttpBackend(
            url_env="ALFARS_ML_REMOTE_URL",
            token_env="ALFARS_ML_REMOTE_TOKEN",
            headers={"X-Custom-Secret": secret_hdr_val},
            timeout_secs=30.0,
        )

        # Hygiene: repr / to_dict / to_json must NEVER expose URL, token, or custom header values
        for serialized in (repr(backend), json.dumps(backend.to_dict()), backend.to_json()):
            assert secret_url not in serialized
            assert secret_token not in serialized
            assert secret_hdr_val not in serialized
            assert "127.0.0.1" not in serialized

        with al.AlfarsLab.from_dataframe(pl.DataFrame(rows), cutoff=dates[-1]) as lab:
            factors = {
                "mom5": "ts_delta(close, 5) / ts_delay(close, 5)",
                "vol5": "ts_std(close, 5)",
            }
            # 1) Local file-drop reference (AF-146)
            bdir = tmp_path / "bundle"
            kpath = tmp_path / "keys" / "private_key.json"
            meta = lab.ml.export_bundle(
                factors,
                bundle_dir=bdir,
                key_path=kpath,
                label="fwd_ret(close, 1)",
                transform="cs_rank_gauss",
                seed=77,
            )

            # 2) Remote HTTP round-trip via submit_bundle & run_remote
            remote_fac = lab.ml.submit_bundle(bdir, backend=backend, key_path=kpath, name="remote_pred")
            assert remote_fac.lag_sessions == 1
            assert len(received_log) == 1
            rec = received_log[0]
            assert rec["auth"] == f"Bearer {secret_token}"
            assert rec["bundle_id"] == meta["bundle_id"]
            assert rec["zip_names"] == {"manifest.json", "features.npy", "labels.npy", "mask.npy"}
            # Zero PII in outbound ZIP payload bytes
            for pii in (*codes, dates[0], dates[-1], "mom5", "vol5", "private_key"):
                assert pii.encode("utf-8") not in rec["bytes"]

            # Exact bit-for-bit parity (max_abs_diff == 0.0) vs local file-drop import
            local_fac = lab.ml.import_predictions(
                rec["preds"], bundle_id=meta["bundle_id"], key_path=kpath, name="remote_pred"
            )
            np.testing.assert_allclose(remote_fac.values, local_fac.values, rtol=0.0, atol=0.0, equal_nan=True)

            # run_remote one-shot wrapper produces identical values
            one_shot = lab.ml.run_remote(
                factors,
                backend=backend,
                label="fwd_ret(close, 1)",
                transform="cs_rank_gauss",
                seed=77,
                name="remote_pred",
            )
            np.testing.assert_allclose(one_shot.values, local_fac.values, rtol=0.0, atol=0.0, equal_nan=True)

            # Pipeline.fingerprint is strictly independent of backend URL / credentials
            pipe_local = al.Pipeline(
                name="p_ml",
                factors={"ml": local_fac},
                optimizer=al.BookSpec(solver="kkt", mode="long_only", max_weight=0.5, target_sum=1.0),
            )
            pipe_remote = al.Pipeline(
                name="p_ml",
                factors={"ml": one_shot},
                optimizer=al.BookSpec(solver="kkt", mode="long_only", max_weight=0.5, target_sum=1.0),
            )
            assert pipe_local.fingerprint == pipe_remote.fingerprint
            assert secret_url not in pipe_remote.fingerprint
            assert secret_token not in pipe_remote.fingerprint

            # Fail closed on mismatched bundle_id
            mode["behavior"] = "bad_bundle_id"
            with pytest.raises(ValueError, match="bundle_id mismatch"):
                lab.ml.submit_bundle(bdir, backend=backend, key_path=kpath)

            # Fail closed on HTTP 500 with full secret redaction
            mode["behavior"] = "http_500"
            with pytest.raises(RuntimeError) as exc_info:
                lab.ml.submit_bundle(bdir, backend=backend, key_path=kpath)
            err_msg = str(exc_info.value)
            assert secret_token not in err_msg
            assert secret_url not in err_msg
            assert "127.0.0.1" not in err_msg

            # Fail closed on injected extra PII key in manifest.json (deny_unknown_fields)
            mode["behavior"] = "ok"
            m_path = bdir / "manifest.json"
            orig_manifest = m_path.read_text(encoding="utf-8")
            tampered_manifest = json.loads(orig_manifest)
            tampered_manifest["codes"] = codes
            m_path.write_text(json.dumps(tampered_manifest), encoding="utf-8")
            try:
                with pytest.raises(ValueError, match="manifest"):
                    lab.ml.submit_bundle(bdir, backend=backend, key_path=kpath)
            finally:
                m_path.write_text(orig_manifest, encoding="utf-8")

            # Fail closed on 302 redirect when allow_redirects=False (default)
            mode["behavior"] = "redirect"
            with pytest.raises(RuntimeError):
                lab.ml.submit_bundle(bdir, backend=backend, key_path=kpath)
    finally:
        srv.shutdown()
        srv.server_close()


# =============================================================================
# AF-149: compare_matrix passed=True on hold_off_cadence
# =============================================================================


def test_af149_compare_matrix_off_cadence_weight_diff_false_negative() -> None:
    rng = np.random.default_rng(7)
    dates = _trading_dates(100, start=dt.date(2023, 1, 3))
    rows = []
    px = np.array([100.0, 100.0, 100.0])
    for d in dates:
        px = px * np.exp(rng.normal(0.0, [0.005, 0.015, 0.03]))
        for i, c in enumerate(["BOND", "GOLD", "EQ"]):
            rows.append(
                {
                    "trade_date": d,
                    "ts_code": c,
                    "open": float(px[i]),
                    "high": float(px[i] * 1.01),
                    "low": float(px[i] * 0.99),
                    "close": float(px[i]),
                    "volume": 10000.0,
                    "amount": float(px[i] * 10000.0),
                    "adj_factor": 1.0,
                }
            )

    with al.AlfarsLab.from_dataframe(pl.DataFrame(rows), cutoff=dates[-1]) as lab:
        pipe = al.Pipeline(
            name="af149_repro",
            factors={"eq": "where(close > 0.0, 1.0, nan)"},
            optimizer=al.BookSpec(
                solver="kkt",
                mode="long_only",
                gamma=1.0,
                max_weight=1.0,
                rebalance_every=20,
                rebalance_anchor=dates[20],
            ),
            execution=al.ExecutionSpec(
                execution="open",
                fee=0.0005,
                slippage=0.0,
                tradable=True,
                limit_rule="none",
                allow_cash=True,
            ),
        )
        mat = lab.run_pipeline(pipe, fit_window=(dates[0], dates[19]), inference_window=(dates[20], dates[-1]))
        pp = lab.run_pseudo_prod(
            pipe, fit_window=(dates[0], dates[19]), window=(dates[20], dates[-1]), initial_cash=1_000_000.0
        )
        cmp = pp.compare_matrix(mat)
        assert cmp["passed"] is True
        assert cmp["solver_status_match_rate"] == 1.0
        assert cmp["nav_tracking_error"] < 1e-12
        assert cmp["final_nav_diff"] < 1e-12
        assert cmp["weight_max_abs_diff"] < 1e-9


# =============================================================================
# AF-150: string_columns/string_panel and FuturesRollJoin snapshot routing
# =============================================================================


def test_af150_string_panel_and_snapshot_routing_custom_primary_key(tmp_path: pathlib.Path) -> None:
    ds = _trading_dates(14, start=dt.date(2024, 1, 2))
    results: dict[str, dict[str, Any]] = {}

    for key_col in ("ts_code", "product"):
        pl.DataFrame(
            [{"trade_date": d, key_col: "cu", "close": 1.0, "adj_factor": 1.0, "sig": 1.0} for d in ds]
        ).write_parquet(tmp_path / f"prod_{key_col}.parquet")
        pl.DataFrame(
            [
                {
                    "trade_date": d,
                    "product": "cu",
                    "ts_code": "cu2405",
                    "delist_date": "20240515",
                    "open": 70000.0 + 10 * t,
                    "high": 70100.0,
                    "low": 69900.0,
                    "close": 70000.0 + 10 * t,
                    "vol": 100.0,
                    "oi": 5000.0,
                }
                for t, d in enumerate(ds)
            ]
        ).write_parquet(tmp_path / f"fut_{key_col}.parquet")
        pl.DataFrame(
            [
                {
                    "TradingDay": d,
                    "InstrumentID": "cu2405",
                    "TimeStamp": f"{d[:4]}-{d[4:6]}-{d[6:8]} 09:00:05",
                    "BidPrice1": 69990.0 + 10 * t,
                    "AskPrice1": 70010.0 + 10 * t,
                    "BidVolume1": 50.0,
                    "AskVolume1": 50.0,
                    "LastPrice": 70000.0 + 10 * t,
                }
                for t, d in enumerate(ds)
            ]
        ).write_parquet(tmp_path / f"snap_{key_col}.parquet")

        spec = al.DataSpec(
            primary=al.TableSource(tmp_path / f"prod_{key_col}.parquet", key=key_col, date_col="trade_date"),
            joins=[
                al.FuturesRollJoin(
                    al.TableSource(tmp_path / f"fut_{key_col}.parquet", key="ts_code", date_col="trade_date"),
                    product_col="product",
                    contract_col="ts_code",
                    expiry_col="delist_date",
                    slots=("dominant",),
                    fields=("open", "high", "low", "close", "vol", "oi"),
                )
            ],
            rename={"dominant_open": "open", "dominant_high": "high", "dominant_low": "low", "dominant_close": "close"},
        )
        snap_src = al.TableSource(
            tmp_path / f"snap_{key_col}.parquet",
            key="InstrumentID",
            date_col="TradingDay",
            timestamp_col="TimeStamp",
            session_clock=al.SessionClock.cn_futures(),
        )
        with al.AlfarsLab.from_data_spec(spec, cutoff=ds[-1]) as lab:
            pipe = al.Pipeline(
                name="p",
                factors={"s": "sig"},
                optimizer=al.BookSpec(solver="kkt", mode="long_only", max_weight=1.0, target_sum=1.0),
                execution=al.ExecutionSpec(
                    tier="t2",
                    sizing="nav",
                    execution="open",
                    booksize=2_000_000.0,
                    lot_size=1,
                    contract_multiplier={"cu": 5.0},
                    allow_cash=True,
                    tradable=False,
                ),
            )
            pp = lab.run_pseudo_prod(
                pipe,
                fit_window=(ds[0], ds[3]),
                window=(ds[4], ds[-1]),
                initial_cash=2_000_000.0,
                matching="snapshot",
                matching_source=snap_src,
            )
            results[key_col] = {
                "string_columns": lab.data.string_columns(),
                "string_panel": lab.data.string_panel("dominant_contract"),
                "matched_sessions": pp.summary["matched_sessions"],
                "fill_rate": pp.summary["fill_rate"],
                "nav": pp.nav.copy(),
            }

    assert results["ts_code"]["string_columns"] == ["dominant_contract"]
    assert results["product"]["string_columns"] == ["dominant_contract"]
    assert results["product"]["string_panel"] == results["ts_code"]["string_panel"]
    assert results["product"]["matched_sessions"] == 10
    assert results["product"]["fill_rate"] == 1.0
    np.testing.assert_allclose(results["product"]["nav"], results["ts_code"]["nav"], rtol=0.0, atol=1e-12)


# =============================================================================
# AF-151: ClickHouse post-query cutoff & cache guard
# =============================================================================


def test_af151_clickhouse_post_query_cutoff_cache_guard(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dates = _trading_dates(20, start=dt.date(2024, 1, 2))
    df = pl.DataFrame(
        [
            {
                "trade_date": d,
                "ts_code": "000001.SZ",
                "open": 10.0,
                "high": 10.1,
                "low": 9.9,
                "close": 10.0,
                "volume": 1000.0,
                "amount": 10000.0,
                "adj_factor": 1.0,
            }
            for d in dates
        ]
    )

    class _LeakyCH(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            buf = io.BytesIO()
            df.write_parquet(buf)  # Intentionally leaks dates > cutoff
            pld = buf.getvalue()
            self.send_response(200)
            self.send_header("Content-Length", str(len(pld)))
            self.end_headers()
            self.wfile.write(pld)

    srv = _ThreadedHTTPServer(("127.0.0.1", 0), _LeakyCH)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("ALFARS_CH_URL", f"http://127.0.0.1:{srv.server_address[1]}/")
    try:
        cdir = tmp_path / "cache"
        src = al.TableSource.from_clickhouse(
            "tbl", date_col="trade_date", symbol_col="ts_code", date_format="ymd_str", cache_dir=cdir
        )
        with pytest.raises((al.LookaheadError, RuntimeError)):
            al.AlfarsLab.from_data_spec(al.DataSpec(primary=src), cutoff=dates[10])
        assert not cdir.exists() or list(cdir.glob("*")) == []
    finally:
        srv.shutdown()
        srv.server_close()


# =============================================================================
# AF-152: run_pseudo_prod honors lot_rounding="greedy_topup"
# =============================================================================


def test_af152_pseudo_prod_honors_lot_rounding_greedy_topup() -> None:
    dates = _trading_dates(16, start=dt.date(2024, 1, 2))
    rows = []
    for t, d in enumerate(dates):
        for sym, px in [("BOND_HI", 120.0 + 0.1 * t), ("EQ_LO", 4.0 + 0.05 * t), ("GOLD_LO", 5.0 + 0.03 * t)]:
            rows.append(
                {
                    "trade_date": d,
                    "ts_code": sym,
                    "open": px,
                    "high": px * 1.01,
                    "low": px * 0.99,
                    "close": px,
                    "volume": 100_000.0,
                    "amount": px * 100_000.0,
                    "adj_factor": 1.0,
                    "sig": 1.0,
                }
            )

    out: dict[str, dict[str, float]] = {}
    with al.AlfarsLab.from_dataframe(pl.DataFrame(rows), allow_custom_fields=True, cutoff=dates[-1]) as lab:
        for rd in ("floor", "greedy_topup"):
            pipe = al.Pipeline(
                name=f"af152_{rd}",
                factors={"s": "sig"},
                optimizer=al.BookSpec(solver="kkt", mode="long_only", gamma=1.0, max_weight=1.0, target_sum=1.0),
                execution=al.ExecutionSpec(
                    tier="t2",
                    sizing="nav",
                    execution="open",
                    booksize=50_000.0,
                    lot_size=100,
                    lot_rounding=rd,
                    fee=0.0003,
                    min_commission=5.0,
                    tradable=False,
                    allow_cash=True,
                ),
            )
            mat = lab.run_pipeline(pipe, fit_window=(dates[0], dates[2]), inference_window=(dates[3], dates[-1]))
            pp = lab.run_pseudo_prod(
                pipe,
                fit_window=(dates[0], dates[2]),
                window=(dates[3], dates[-1]),
                initial_cash=50_000.0,
                lot_rounding=rd,
            )
            cmp = pp.compare_matrix(mat)
            mat_cash = float(mat.backtest.to_polars()["cash_ratio"].mean())
            pp_cash = float(np.mean(pp.cash_ratio))
            out[rd] = {
                "mat_cash": mat_cash,
                "pp_cash": pp_cash,
                "nav_te": float(cmp["nav_tracking_error"]),
                "final_nav_diff": float(cmp["final_nav_diff"]),
            }

    assert out["greedy_topup"]["pp_cash"] < out["floor"]["pp_cash"] - 0.01
    assert abs(out["greedy_topup"]["pp_cash"] - out["greedy_topup"]["mat_cash"]) < 1e-6
    assert out["greedy_topup"]["nav_te"] < 1e-6
    assert out["greedy_topup"]["final_nav_diff"] < 1e-6


# =============================================================================
# AF-153, AF-154, AF-155, AF-156: EWMA cov, drift_band, empty factors, equal_group
# =============================================================================


def _make_all_weather_panel(n_days: int = 180) -> tuple[list[str], pl.DataFrame]:
    rng = np.random.default_rng(153)
    dates = _trading_dates(n_days, start=dt.date(2023, 1, 3))
    specs = [
        ("BOND_A", 0.02 / np.sqrt(252.0), 1),
        ("BOND_B", 0.022 / np.sqrt(252.0), 1),
        ("EQ_A", 0.20 / np.sqrt(252.0), 2),
        ("EQ_B", 0.22 / np.sqrt(252.0), 2),
        ("GOLD", 0.14 / np.sqrt(252.0), 3),
    ]
    px = np.array([100.0] * len(specs))
    rows = []
    for t, d in enumerate(dates):
        mkt = rng.normal(0.0, 1.0)
        for i, (code, vol, bucket) in enumerate(specs):
            # Staggered listing: EQ_B lists at day 40
            if code == "EQ_B" and t < 40:
                continue
            r = 0.0002 + vol * (0.4 * mkt + np.sqrt(1.0 - 0.16) * rng.normal(0.0, 1.0))
            px[i] *= np.exp(r)
            rows.append(
                {
                    "trade_date": d,
                    "ts_code": code,
                    "open": float(px[i]),
                    "high": float(px[i] * 1.005),
                    "low": float(px[i] * 0.995),
                    "close": float(px[i]),
                    "volume": 500_000.0,
                    "amount": float(px[i] * 500_000.0),
                    "adj_factor": 1.0,
                    "bucket_id": float(bucket),
                }
            )
    return dates, pl.DataFrame(rows)


def test_af153_af155_af156_ewma_empty_factors_and_group_risk_budgets() -> None:
    # Validation checks
    with pytest.raises(ValueError):
        al.BookSpec(solver="erc", covariance="ewma", cov_halflife=0.0)
    with pytest.raises(ValueError):
        al.BookSpec(solver="erc", covariance="ewma", cov_diag_shrink=1.5)
    with pytest.raises(ValueError):
        al.BookSpec(solver="risk_budget", covariance="ewma", risk_budgets="equal_group")
    with pytest.raises(ValueError):
        al.Pipeline(name="bad_kkt", factors=None, optimizer=al.BookSpec(solver="kkt"))
    with pytest.raises(ValueError):
        al.Pipeline(name="bad_qp", factors={}, optimizer=al.BookSpec(solver="qp", covariance="sample"))

    dates, df = _make_all_weather_panel(160)
    with al.AlfarsLab.from_dataframe(df, allow_custom_fields=True, cutoff=dates[-1]) as lab:
        # AF-153 + AF-155 + AF-156 combined: alpha-free Pipeline(factors=None) + EWMA + equal_group!
        opt_eq_grp = al.BookSpec(
            solver="risk_budget",
            mode="long_only",
            covariance="ewma",
            cov_lookback=120,
            cov_min_obs=30,
            cov_halflife=40.0,
            cov_diag_shrink=0.10,
            group="bucket_id",
            risk_budgets="equal_group",
            max_weight=1.0,
            target_sum=1.0,
        )
        # Round-trip serialization
        opt_rt = al.BookSpec.from_dict(opt_eq_grp.to_dict())
        assert opt_rt.covariance == "ewma"
        assert opt_rt.cov_halflife == 40.0
        assert opt_rt.cov_diag_shrink == 0.10
        assert opt_rt.risk_budgets == "equal_group"

        pipe = al.Pipeline(
            name="aw_ewma_eq_group",
            factors=None,
            optimizer=opt_eq_grp,
            execution=al.ExecutionSpec(tier="t2", sizing="nav", execution="open", fee=0.0002, tradable=False),
        )
        assert pipe.factors == {}
        pipe_rt = al.Pipeline.from_json(pipe.to_json())
        assert pipe_rt.fingerprint == pipe.fingerprint

        mat = lab.run_pipeline(pipe, fit_window=(dates[0], dates[39]), inference_window=(dates[40], dates[-1]))
        pp = lab.run_pseudo_prod(
            pipe, fit_window=(dates[0], dates[39]), window=(dates[40], dates[-1]), initial_cash=1_000_000.0
        )
        cmp = pp.compare_matrix(mat)
        assert cmp["passed"] is True
        assert cmp["nav_tracking_error"] < 1e-9

        # Bond bucket (low vol ~2%) must get majority of weight (not crushed by identity shrinkage)
        syms = mat.opt.symbols
        last_w = dict(zip(syms, mat.opt.values[-1], strict=True))
        bond_w = last_w["BOND_A"] + last_w["BOND_B"]
        assert bond_w > 0.65, f"expected bond_w > 0.65 under EWMA diagonal-preserving shrinkage, got {bond_w:.4f}"

        # Truncation invariance tol=0.0
        audit = lab.audit_truncation(
            pipe,
            trunc_dates=[dates[80], dates[120]],
            fit_window=(dates[0], dates[39]),
            inference_window=(dates[40], dates[-1]),
            tol=0.0,
        )
        assert audit.passed is True

        # Custom string-keyed group_risk_budgets mapping + round-trip
        grp_map = {"BOND_A": "rates", "BOND_B": "rates", "EQ_A": "equity", "EQ_B": "equity", "GOLD": "gold"}
        opt_custom_grp = al.BookSpec(
            solver="risk_budget",
            mode="long_only",
            covariance="ewma",
            cov_lookback=120,
            cov_min_obs=30,
            cov_halflife=40.0,
            cov_diag_shrink=0.10,
            group=grp_map,
            group_risk_budgets={"rates": 0.5, "equity": 0.3, "gold": 0.2},
            max_weight=1.0,
            target_sum=1.0,
        )
        opt_custom_rt = al.BookSpec.from_dict(opt_custom_grp.to_dict())
        assert opt_custom_rt.group_risk_budgets == {"equity": 0.3, "gold": 0.2, "rates": 0.5}
        pipe_custom = al.Pipeline(
            name="aw_custom_grp",
            factors={},
            optimizer=opt_custom_grp,
            execution=al.ExecutionSpec(tier="t2", sizing="nav", execution="open", tradable=False),
        )
        mat_c = lab.run_pipeline(pipe_custom, fit_window=(dates[0], dates[39]), inference_window=(dates[40], dates[-1]))
        pp_c = lab.run_pseudo_prod(
            pipe_custom, fit_window=(dates[0], dates[39]), window=(dates[40], dates[-1]), initial_cash=1_000_000.0
        )
        assert pp_c.compare_matrix(mat_c)["passed"] is True


def test_af154_opt_portfolio_drift_band_rebalance_trigger() -> None:
    with pytest.raises(ValueError):
        al.BookSpec(solver="erc", covariance="sample", drift_band=-0.01)
    with pytest.raises(ValueError):
        al.BookSpec(solver="erc", covariance="sample", max_hold_days=0)

    dates, df = _make_all_weather_panel(160)
    with al.AlfarsLab.from_dataframe(df, allow_custom_fields=True, cutoff=dates[-1]) as lab:
        opt = al.BookSpec(
            solver="erc",
            mode="long_only",
            covariance="ewma",
            cov_lookback=90,
            cov_min_obs=30,
            cov_halflife=40.0,
            cov_diag_shrink=0.10,
            drift_band=0.03,
            max_hold_days=25,
            max_weight=1.0,
            target_sum=1.0,
        )
        opt_rt = al.BookSpec.from_dict(opt.to_dict())
        assert opt_rt.drift_band == 0.03
        assert opt_rt.max_hold_days == 25

        pipe = al.Pipeline(
            name="af154_drift_band",
            factors=None,
            optimizer=opt,
            execution=al.ExecutionSpec(tier="t2", sizing="nav", execution="open", fee=0.0003, tradable=False),
        )
        mat = lab.run_pipeline(pipe, fit_window=(dates[0], dates[39]), inference_window=(dates[40], dates[-1]))
        pp = lab.run_pseudo_prod(
            pipe, fit_window=(dates[0], dates[39]), window=(dates[40], dates[-1]), initial_cash=1_000_000.0
        )
        statuses = mat.opt.diagnostics["solver_status"]
        n_hold = sum(1 for s in statuses if s == "hold_off_cadence")
        n_solved = sum(1 for s in statuses if s not in ("hold_off_cadence", "warmup_cov", "no_eligible"))
        assert n_hold > 20, f"expected substantial hold_off_cadence days under drift_band=0.03, got {n_hold}"
        assert n_solved >= 3, f"expected periodic max_hold_days/drift triggers, got {n_solved}"

        # Exact zero turnover on every hold_off_cadence day in both Matrix and PseudoProd
        bt_df = mat.backtest.to_polars()
        for t, st in enumerate(pp.solver_statuses):
            if st == "hold_off_cadence":
                assert pp.turnover_1way[t] == 0.0
        for t, st in enumerate(statuses):
            if st == "hold_off_cadence":
                assert float(bt_df["turnover_1way"][t]) == 0.0

        cmp = pp.compare_matrix(mat)
        assert cmp["passed"] is True
        assert cmp["nav_tracking_error"] < 1e-6

        audit = lab.audit_truncation(
            pipe,
            trunc_dates=[dates[80], dates[120]],
            fit_window=(dates[0], dates[39]),
            inference_window=(dates[40], dates[-1]),
            tol=0.0,
        )
        assert audit.passed is True


# =============================================================================
# AF-157: BacktestResult & PseudoProdResult turnover_1way / turnover_2way / return
# =============================================================================


def test_af157_backtest_pseudo_prod_turnover_1way_schema_parity() -> None:
    dates = _trading_dates(14, start=dt.date(2024, 1, 2))
    rows = [
        {
            "trade_date": d,
            "ts_code": s,
            "open": 10.0 + i + 0.1 * t,
            "high": 10.5 + i,
            "low": 9.5 + i,
            "close": 10.0 + i + 0.1 * t,
            "volume": 10_000.0,
            "amount": 100_000.0,
            "adj_factor": 1.0,
            "sig": float(i + (t % 2)),
        }
        for t, d in enumerate(dates)
        for i, s in enumerate(["A", "B", "C"])
    ]
    with al.AlfarsLab.from_dataframe(pl.DataFrame(rows), allow_custom_fields=True, cutoff=dates[-1]) as lab:
        pipe = al.Pipeline(
            name="schema_check",
            factors={"s": "sig"},
            optimizer=al.BookSpec(solver="kkt", mode="long_only", max_weight=0.5, target_sum=1.0),
            execution=al.ExecutionSpec(tier="t2", sizing="nav", execution="open", allow_cash=True, tradable=False),
        )
        mat = lab.run_pipeline(pipe, fit_window=(dates[0], dates[2]), inference_window=(dates[3], dates[-1]))
        pp = lab.run_pseudo_prod(
            pipe, fit_window=(dates[0], dates[2]), window=(dates[3], dates[-1]), initial_cash=100_000.0
        )

        bt_pl = mat.backtest.to_polars()
        bt_pd = mat.backtest.to_pandas()
        pp_pl = pp.to_polars()
        pp_pd = pp.to_pandas()

        # Backward compatibility preserved + explicit harmonized columns present on both engines
        for col in ("trade_date", "nav", "return", "turnover", "turnover_1way", "turnover_2way", "cash_ratio"):
            assert col in bt_pl.columns
            assert col in bt_pd.columns
        for legacy_col in ("date", "returns", "pnl"):
            assert legacy_col in bt_pd.columns
        for col in ("trade_date", "nav", "daily_return", "return", "turnover_1way", "turnover_2way", "cash_ratio"):
            assert col in pp_pl.columns
            assert col in pp_pd.columns

        np.testing.assert_allclose(bt_pl["turnover_1way"].to_numpy(), 0.5 * bt_pl["turnover"].to_numpy(), atol=1e-15)
        np.testing.assert_allclose(bt_pl["turnover_2way"].to_numpy(), bt_pl["turnover"].to_numpy(), atol=1e-15)
        np.testing.assert_allclose(bt_pl["turnover_1way"].to_numpy(), pp.turnover_1way, atol=1e-9)
        np.testing.assert_allclose(pp_pl["turnover_2way"].to_numpy(), 2.0 * pp_pl["turnover_1way"].to_numpy(), atol=1e-15)
        np.testing.assert_allclose(pp_pl["return"].to_numpy(), pp_pl["daily_return"].to_numpy(), atol=0.0)
