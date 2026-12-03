"""Contract tests for AF-111, AF-112, and AF-113:
- AF-112: Rich Train-only diagnostic payloads (`ic_decay`, `rank_autocorr`,
  `yearly_ic`, `quantile_profile`, `nearest_peers`, `distribution_summary`)
  and `pillar`/`hypothesis` metadata on `FactorCandidate` / `DeclarativeFactorRecord`.
- AF-111: Standalone read-only `FactorWarehouse` handle (`open_readonly`,
  `list_asset_classes`, `list`, `get`, `history`, `aliases`, `summary`,
  `corr_matrix`, `export_catalog`, `reload`) with zero market-data access
  and strict write-method exclusion.
- AF-113: Built-in local read-only interactive Factor Board HTTP server
  (`FactorWarehouse.serve(...) -> FactorBoardServer`), zero-CDN CSP posture,
  anti-leaderboard pillar grouping, 405 write rejection, and `python -m alfars board --help`.

Note: All market panels in this module are explicitly labeled deterministic
mathematical fixtures designed to verify financial invariants, OOS firewalls,
and read-only persistence contracts.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

import alfars as al


def _build_fixture_panel(
    tmp_path: Path, n_days: int = 120, n_syms: int = 20
) -> tuple[Path, list[str]]:
    """Build a deterministic synthetic market panel fixture spanning 2022-2023.

    Constructs:
    - `planted_strong`: strong strictly causal alpha signal (higher IC).
    - `planted_second`: secondary strictly causal alpha signal (positive IC,
      moderately correlated with `planted_strong` for peer/corr-matrix coverage).
    - `noise_alpha`: zero-mean orthogonal pseudo-noise (falsified graveyard candidate).
    - `regime_ctx`: non-monotonic U-shaped state variable (`role='context'`).
    - `u_flag`: active universe flag (`1.0`).
    """
    rng = np.random.default_rng(20261202)
    start = dt.date(2022, 10, 3)
    dates: list[dt.date] = []
    cur = start
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += dt.timedelta(days=1)

    syms = [f"CB{i:04d}.SH" for i in range(1, n_syms + 1)]
    date_strs = [d.isoformat() for d in dates]

    # Induce mild AR(1) persistence so rank_autocorr is non-trivial and well-defined
    strong = np.zeros((n_days, n_syms), dtype=np.float64)
    second = np.zeros((n_days, n_syms), dtype=np.float64)
    noise = rng.normal(0.0, 1.0, size=(n_days, n_syms))

    strong[0] = rng.normal(0.0, 1.0, size=n_syms)
    second[0] = 0.35 * strong[0] + rng.normal(0.0, 1.0, size=n_syms)
    for t in range(1, n_days):
        strong[t] = 0.45 * strong[t - 1] + rng.normal(0.0, 1.0, size=n_syms)
        second[t] = (
            0.40 * second[t - 1] + 0.30 * strong[t] + rng.normal(0.0, 0.9, size=n_syms)
        )
    regime = np.abs(strong) + 0.25

    prices = np.full((n_days, n_syms), 100.0, dtype=np.float64)
    for t in range(1, n_days):
        if t >= 2:
            ret = (
                0.014 * strong[t - 2]
                + 0.008 * second[t - 2]
                + rng.normal(0.0, 0.006, size=n_syms)
            )
        else:
            ret = rng.normal(0.0, 0.006, size=n_syms)
        prices[t] = prices[t - 1] * np.exp(ret)

    rows_date: list[dt.date] = []
    rows_sym: list[str] = []
    rows_open: list[float] = []
    rows_high: list[float] = []
    rows_low: list[float] = []
    rows_close: list[float] = []
    rows_vwap: list[float] = []
    rows_vol: list[float] = []
    rows_amt: list[float] = []
    rows_strong: list[float] = []
    rows_second: list[float] = []
    rows_noise: list[float] = []
    rows_regime: list[float] = []
    rows_uflag: list[float] = []

    for t, d in enumerate(dates):
        for i, s in enumerate(syms):
            c = float(prices[t, i])
            rows_date.append(d)
            rows_sym.append(s)
            rows_open.append(c)
            rows_high.append(c * 1.01)
            rows_low.append(c * 0.99)
            rows_close.append(c)
            rows_vwap.append(c)
            rows_vol.append(100_000.0)
            rows_amt.append(100_000.0 * c)
            rows_strong.append(float(strong[t, i]))
            rows_second.append(float(second[t, i]))
            rows_noise.append(float(noise[t, i]))
            rows_regime.append(float(regime[t, i]))
            rows_uflag.append(1.0)

    df = pl.DataFrame(
        {
            "trade_date": rows_date,
            "ts_code": rows_sym,
            "open": rows_open,
            "high": rows_high,
            "low": rows_low,
            "close": rows_close,
            "vwap": rows_vwap,
            "volume": rows_vol,
            "amount": rows_amt,
            "planted_strong": rows_strong,
            "planted_second": rows_second,
            "noise_alpha": rows_noise,
            "regime_ctx": rows_regime,
            "u_flag": rows_uflag,
        }
    )
    tmp_path.mkdir(parents=True, exist_ok=True)
    parquet_path = tmp_path / "fixture_factor_board.parquet"
    df.write_parquet(parquet_path)
    return parquet_path, date_strs


def _open_fixture_lab(parquet_path: Path, cutoff: str) -> al.AlfarsLab:
    spec = al.DataSpec(
        primary=al.TableSource(str(parquet_path), date_col="trade_date", key="ts_code"),
        allow_custom_fields=True,
        universes=[al.UniverseSpec("U_entry", "gt(u_flag, 0.5)")],
    )
    return al.AlfarsLab.from_data_spec(spec, cutoff=cutoff)


def _populate_fixture_warehouse(
    tmp_path: Path,
) -> tuple[Path, Path, str, tuple[str, str], Any]:
    """Create a populated declarative warehouse with 2 admitted alphas, 1 alias,
    1 admitted context feature, and 1 graveyard rejected alpha, leaving dates[90:]
    strictly beyond `train_end` to verify the OOS firewall.
    """
    parquet_path, dates = _build_fixture_panel(tmp_path, n_days=120, n_syms=20)
    wh_dir = tmp_path / "warehouse_store"
    train_end = dates[89]
    eval_win = (dates[5], train_end)

    with _open_fixture_lab(parquet_path, cutoff=train_end) as lab:
        cfg = al.FactorWarehouseConfig(
            wh_dir,
            asset_class="cn_cb",
            is_val_max_date=train_end,
            fdr_method="bh",
            fdr_alpha=0.10,
            minimum_effect=0.04,
            desired_power=0.50,
            min_monotonicity=0.45,
            groups=5,
            ic_horizon=1,
            ic_horizons=[1, 3, 5],
            execution="open",
        )
        assert cfg.ic_horizons == [1, 3, 5]
        lab.configure_factor_warehouse(cfg)

        # Higher-IC alpha gets alphabetically later pillar ("z_value") to verify
        # anti-leaderboard pillar grouping in AF-113.
        c_strong = al.FactorCandidate(
            "alpha_strong_v1",
            "cs_rank(planted_strong)",
            universe="U_entry",
            direction="long",
            tags=["value", "cb"],
            market="cn_cb",
            role="alpha",
            pillar="z_value",
            hypothesis="Higher credit-adjusted carry predicts next-session excess return.",
        )
        c_strong_alias = al.FactorCandidate(
            "alpha_strong_alias",
            "cs_rank((planted_strong))",
            universe="U_entry",
            direction="long",
            tags=["alias"],
            market="cn_cb",
            role="alpha",
            pillar="z_value",
            hypothesis="Synonym alias of alpha_strong_v1.",
        )
        # Dict candidate using `description` fallback for `hypothesis`
        c_second_dict = {
            "name": "alpha_carry_v1",
            "expression": "cs_rank(planted_second)",
            "universe": "U_entry",
            "direction": "long",
            "tags": ["carry", "cb"],
            "market": "cn_cb",
            "role": "alpha",
            "pillar": "a_carry",
            "description": "Cross-sectional carry tilt over tradable bonds.",
        }
        c_noise_dict = {
            "name": "noise_graveyard",
            "expression": "cs_rank(noise_alpha)",
            "universe": "U_entry",
            "direction": "long",
            "tags": ["noise"],
            "market": "cn_cb",
            "role": "alpha",
            "pillar": "m_noise",
            "hypothesis": "Null control expected to fail FDR admission.",
        }
        c_ctx = al.FactorCandidate(
            "regime_vol_ctx",
            "regime_ctx",
            universe="U_entry",
            direction="long",
            tags=["regime"],
            market="cn_cb",
            role="context",
            pillar="r_regime",
            hypothesis="Non-monotonic volatility regime state variable.",
        )

        report = lab.factor.test_batch(
            [c_strong, c_strong_alias, c_second_dict, c_noise_dict, c_ctx],
            window=eval_win,
            train_end=train_end,
            reason="af111_112_113 fixture batch",
        )

    return wh_dir, parquet_path, train_end, eval_win, report


def _http_get_json(url: str) -> tuple[int, dict[str, str], Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=5) as resp:
        headers = {k.lower(): v for k, v in resp.headers.items()}
        payload = json.loads(resp.read().decode("utf-8"))
        return resp.status, headers, payload


def test_af112_candidate_metadata_and_diagnostic_payloads(tmp_path: Path) -> None:
    # Default ic_horizons on FactorWarehouseConfig + whitespace metadata normalization
    default_cfg = al.FactorWarehouseConfig(tmp_path / "cfg_check", asset_class="cn_cb")
    assert default_cfg.ic_horizons == [1, 5, 10, 20]

    blank_meta = al.FactorCandidate(
        "blank_meta",
        "cs_rank(close)",
        pillar="   ",
        hypothesis="\t\n",
    )
    assert blank_meta.pillar is None
    assert blank_meta.hypothesis is None

    trimmed_meta = al.FactorCandidate(
        "trimmed_meta",
        "cs_rank(close)",
        pillar="  momentum  ",
        hypothesis="  Trend continuation  ",
    )
    assert trimmed_meta.pillar == "momentum"
    assert trimmed_meta.hypothesis == "Trend continuation"

    _wh_dir, _parquet_path, train_end, eval_win, report = _populate_fixture_warehouse(tmp_path)
    by_name = {r.display_name: r for r in report.entries}

    # Admitted alphas carry pillar, hypothesis (incl. dict `description` fallback), and rich diagnostics
    strong = by_name["alpha_strong_v1"]
    carry = by_name["alpha_carry_v1"]
    noise = by_name["noise_graveyard"]
    ctx = by_name["regime_vol_ctx"]

    assert strong.lifecycle == "registered"
    assert carry.lifecycle == "registered"
    assert strong.pillar == "z_value"
    assert strong.hypothesis == "Higher credit-adjusted carry predicts next-session excess return."
    assert carry.pillar == "a_carry"
    assert carry.hypothesis == "Cross-sectional carry tilt over tradable bonds."

    # ic_decay: keyed by requested horizons [1, 3, 5]
    assert isinstance(strong.ic_decay, dict)
    assert set(strong.ic_decay.keys()) == {1, 3, 5}
    for h, stats in strong.ic_decay.items():
        assert isinstance(h, int)
        assert {"mean_ic", "ann_icir", "hac_t", "p_value", "win_rate", "days"} <= set(stats.keys())
        assert stats["days"] > 0
        assert math.isfinite(stats["mean_ic"])

    # rank_autocorr
    assert strong.rank_autocorr is not None
    assert math.isfinite(strong.rank_autocorr)
    assert -1.0 <= strong.rank_autocorr <= 1.0

    # yearly_ic spans 2022 & 2023 inside Train window
    assert isinstance(strong.yearly_ic, dict)
    assert len(strong.yearly_ic) >= 1
    for yr, ystats in strong.yearly_ic.items():
        assert isinstance(yr, str) and len(yr) == 4
        assert {"days", "mean_ic", "ann_icir", "win_rate"} <= set(ystats.keys())
        assert ystats["days"] > 0

    # quantile_profile strictly obeys Train-only OOS firewall (dates <= eval_window[1] <= train_end)
    qp = strong.quantile_profile
    assert isinstance(qp, dict)
    assert qp["groups"] == 5
    assert len(qp["buckets"]) == 5
    assert len(qp["dates"]) > 0
    assert max(qp["dates"]) <= eval_win[1] <= train_end
    assert len(qp["cum_bucket_nav"]) == 5
    assert len(qp["cum_rank_ic"]) == len(qp["dates"])

    # nearest_peers populated for admitted alphas
    assert isinstance(strong.nearest_peers, list)
    assert len(strong.nearest_peers) >= 1
    peer_names = {p["display_name"] for p in strong.nearest_peers}
    assert "alpha_carry_v1" in peer_names
    for peer in strong.nearest_peers:
        assert {"release_id", "display_name", "pillar", "role", "spearman_corr"} <= set(peer.keys())
        assert math.isfinite(peer["spearman_corr"])

    # to_dict() surfaces all AF-112 diagnostic and metadata keys
    rec_dict = strong.to_dict()
    for key in (
        "pillar",
        "hypothesis",
        "ic_decay",
        "rank_autocorr",
        "yearly_ic",
        "quantile_profile",
        "nearest_peers",
        "distribution_summary",
    ):
        assert key in rec_dict

    # role="context": directional diagnostic payloads must be None; distribution_summary populated
    assert ctx.lifecycle == "registered"
    assert ctx.role == "context"
    assert ctx.pillar == "r_regime"
    assert ctx.ic_decay is None
    assert ctx.yearly_ic is None
    assert ctx.quantile_profile is None
    assert ctx.mean_ic is None
    assert ctx.monotonicity is None
    assert ctx.rank_autocorr is not None and math.isfinite(ctx.rank_autocorr)

    dist = ctx.distribution_summary
    assert isinstance(dist, dict)
    for key in ("p05", "p25", "p50", "p75", "p95", "skew", "kurtosis", "yearly_coverage"):
        assert key in dist
    assert dist["p05"] <= dist["p25"] <= dist["p50"] <= dist["p75"] <= dist["p95"]
    assert isinstance(dist["yearly_coverage"], dict) and len(dist["yearly_coverage"]) >= 1
    for cov in dist["yearly_coverage"].values():
        assert 0.0 <= cov <= 1.0

    # Falsified graveyard alpha still retains Train-only diagnostics + admission_rejections
    assert noise.lifecycle == "rejected"
    assert len(noise.admission_rejections) >= 1
    assert isinstance(noise.ic_decay, dict) and 1 in noise.ic_decay
    assert isinstance(noise.yearly_ic, dict) and len(noise.yearly_ic) >= 1
    assert isinstance(noise.quantile_profile, dict)
    assert max(noise.quantile_profile["dates"]) <= eval_win[1]
    assert noise.rank_autocorr is not None and math.isfinite(noise.rank_autocorr)


def test_af111_standalone_readonly_warehouse_and_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wh_dir, parquet_path, train_end, _eval_win, report = _populate_fixture_warehouse(tmp_path)
    by_name = {r.display_name: r for r in report.entries}
    strong_id = by_name["alpha_strong_v1"].release_id

    # Fail-closed when ALFARS_WAREHOUSE_DIR is unset or points to a missing path
    monkeypatch.delenv("ALFARS_WAREHOUSE_DIR", raising=False)
    with pytest.raises(ValueError, match="ALFARS_WAREHOUSE_DIR"):
        al.FactorWarehouse.list_asset_classes(None)
    with pytest.raises(ValueError, match="ALFARS_WAREHOUSE_DIR"):
        al.FactorWarehouse.open_readonly(None, asset_class="cn_cb")

    missing_dir = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        al.FactorWarehouse.list_asset_classes(missing_dir)
    with pytest.raises(FileNotFoundError):
        al.FactorWarehouse.open_readonly(missing_dir, asset_class="cn_cb")
    with pytest.raises(FileNotFoundError):
        al.FactorWarehouse.open_readonly(wh_dir, asset_class="nonexistent_asset")
    with pytest.raises(ValueError):
        al.FactorWarehouse.open_readonly(wh_dir, asset_class="..")

    # Discovery and open via explicit path and ALFARS_WAREHOUSE_DIR fallback
    assert al.FactorWarehouse.list_asset_classes(wh_dir) == ["cn_cb"]
    monkeypatch.setenv("ALFARS_WAREHOUSE_DIR", str(wh_dir))
    assert al.FactorWarehouse.list_asset_classes() == ["cn_cb"]

    wh = al.FactorWarehouse.open_readonly(asset_class="cn_cb")
    assert wh.store_dir == str(wh_dir)
    assert wh.asset_class == "cn_cb"
    assert wh.read_only is True

    # Strict write-method exclusion on standalone handle
    assert not hasattr(wh, "reserve")
    assert not hasattr(wh, "test_batch")
    assert not hasattr(wh, "revise_policy")

    # Delete the raw market Parquet to prove zero market-data dependency for all read-only queries
    parquet_path.unlink()
    assert not parquet_path.exists()

    # list() with pillar, search, and role filters
    all_reg = wh.list(status="registered", freshness="valid")
    assert {r.display_name for r in all_reg.records} == {
        "alpha_strong_v1",
        "alpha_carry_v1",
        "regime_vol_ctx",
    }
    carry_only = wh.list(status="registered", freshness="valid", pillar="a_carry")
    assert [r.display_name for r in carry_only.records] == ["alpha_carry_v1"]

    search_hit = wh.list(status="any", freshness="any", search="credit-adjusted")
    assert [r.display_name for r in search_hit.records] == ["alpha_strong_v1"]

    ctx_only = wh.list(status="registered", freshness="valid", role="context")
    assert [r.display_name for r in ctx_only.records] == ["regime_vol_ctx"]

    # get(), history(), aliases()
    rec = wh.get(strong_id)
    assert rec.display_name == "alpha_strong_v1"
    assert rec.pillar == "z_value"

    hist = wh.history(strong_id)
    assert hist.release_id == strong_id
    assert len(hist.records) >= 1

    aliases = wh.aliases(strong_id)
    assert len(aliases) == 2
    assert {a.name for a in aliases} == {"alpha_strong_v1", "alpha_strong_alias"}
    assert all(a.pillar == "z_value" for a in aliases)

    # summary()
    summary = wh.summary()
    assert summary["asset_class"] == "cn_cb"
    assert summary["is_val_max_date"] == train_end
    assert isinstance(summary["active_policies"], list) and len(summary["active_policies"]) >= 1
    assert summary["m_cum"] >= 3
    assert summary["admitted_alpha_count"] == 2
    assert summary["admitted_context_count"] == 1
    assert summary["graveyard_count"] == 1
    assert summary["total_releases"] == 4
    assert summary["last_updated_micros"] > 0
    assert isinstance(summary["last_updated_iso"], str)

    # corr_matrix() returns FactorCorrMatrix with zero market data
    cm = wh.corr_matrix(role="alpha", status="registered")
    assert isinstance(cm, al.FactorCorrMatrix)
    assert set(cm.names) == {"alpha_strong_v1", "alpha_carry_v1"}
    assert cm.method == "spearman"
    assert cm.values.shape == (2, 2)
    assert cm.valid_days.shape == (2, 2)
    assert math.isfinite(cm.max_abs_offdiag)
    assert isinstance(cm.to_polars(), pl.DataFrame)

    # export_catalog() supports markdown & html + custom title
    md = wh.export_catalog(
        format="markdown",
        status="any",
        freshness="any",
        title="Custom CB Factor Catalog",
    )
    assert md.startswith("# Custom CB Factor Catalog")
    assert "alpha_strong_v1" in md
    assert "noise_graveyard" in md

    html = wh.export_catalog(
        format="html",
        status="registered",
        freshness="valid",
        pillar="a_carry",
        title="Carry Pillar Snapshot",
    )
    assert "<title>Carry Pillar Snapshot</title>" in html
    assert "alpha_carry_v1" in html
    assert "alpha_strong_v1" not in html

    # reload() returns False when unchanged, True when offline commit updates warehouse on disk
    assert wh.reload() is False

    # Re-create fixture parquet briefly to perform an offline write into the same warehouse
    parquet_path_2, dates_2 = _build_fixture_panel(tmp_path / "offline_write", n_days=120, n_syms=20)
    with _open_fixture_lab(parquet_path_2, cutoff=dates_2[89]) as writer_lab:
        writer_lab.configure_factor_warehouse(
            wh_dir,
            asset_class="cn_cb",
            is_val_max_date=dates_2[89],
        )
        writer_lab.factor.reserve(
            al.FactorCandidate(
                "offline_reserved_ctx",
                "ts_mean(regime_ctx, 5)",
                universe="U_entry",
                market="cn_cb",
                role="context",
                pillar="r_regime",
                hypothesis="Offline commit visibility check for reload().",
            )
        )
        # Also verify lab.factor.list(pillar=..., search=...) works on AlfarsLab namespace
        found = writer_lab.factor.list(
            status="any", freshness="any", pillar="r_regime", search="offline_reserved"
        )
        assert [r.display_name for r in found.records] == ["offline_reserved_ctx"]

    assert wh.reload() is True
    assert wh.reload() is False
    assert wh.summary()["total_releases"] == 5


def test_af113_factor_board_http_server_and_cli_smoke(tmp_path: Path) -> None:
    wh_dir, _parquet_path, train_end, _eval_win, report = _populate_fixture_warehouse(tmp_path)
    by_name = {r.display_name: r for r in report.entries}
    strong_id = by_name["alpha_strong_v1"].release_id

    with al.FactorWarehouse.serve(
        wh_dir,
        host="127.0.0.1",
        port=0,
        asset_class="cn_cb",
        background=True,
    ) as srv:
        assert isinstance(srv, al.FactorBoardServer)
        assert srv.is_running is True
        assert srv.host == "127.0.0.1"
        assert srv.port > 0
        assert srv.store_dir == str(wh_dir)
        assert srv.url == f"http://127.0.0.1:{srv.port}/"

        # 1. GET / serves self-contained zero-CDN HTML with CSP & security headers
        with urllib.request.urlopen(srv.url, timeout=5) as resp:
            assert resp.status == 200
            headers = {k.lower(): v for k, v in resp.headers.items()}
            html_body = resp.read().decode("utf-8")
            assert "content-security-policy" in headers
            assert "default-src 'self'" in headers["content-security-policy"]
            assert headers.get("x-frame-options") == "DENY"
            assert headers.get("x-content-type-options") == "nosniff"
            assert "http://" not in html_body
            assert "https://" not in html_body

        # 2. GET /api/assets
        status, _hdrs, assets_payload = _http_get_json(f"{srv.url}api/assets")
        assert status == 200
        assert assets_payload["assets"] == ["cn_cb"]
        assert assets_payload["default_asset"] == "cn_cb"

        # 3. GET /api/assets/cn_cb/summary
        status, _hdrs, sum_payload = _http_get_json(f"{srv.url}api/assets/cn_cb/summary")
        assert status == 200
        assert sum_payload["asset_class"] == "cn_cb"
        assert sum_payload["is_val_max_date"] == train_end
        assert sum_payload["admitted_alpha_count"] == 2
        assert sum_payload["admitted_context_count"] == 1
        assert sum_payload["graveyard_count"] == 1

        # 4. GET /api/assets/cn_cb/factors (anti-leaderboard alphabetical pillar ordering)
        status, _hdrs, factors_payload = _http_get_json(
            f"{srv.url}api/assets/cn_cb/factors?status=registered"
        )
        assert status == 200
        records = factors_payload["records"]
        pillars_and_names = [(r["pillar"], r["display_name"]) for r in records]
        assert pillars_and_names == [
            ("a_carry", "alpha_carry_v1"),
            ("r_regime", "regime_vol_ctx"),
            ("z_value", "alpha_strong_v1"),
        ]

        # 5. GET /api/assets/cn_cb/factors/{release_id}
        status, _hdrs, detail_payload = _http_get_json(
            f"{srv.url}api/assets/cn_cb/factors/{strong_id}"
        )
        assert status == 200
        assert detail_payload["record"]["release_id"] == strong_id
        assert detail_payload["record"]["pillar"] == "z_value"
        assert len(detail_payload["history"]["records"]) >= 1
        assert len(detail_payload["aliases"]) == 2

        # 6. GET /api/assets/cn_cb/corr-matrix
        status, _hdrs, corr_payload = _http_get_json(f"{srv.url}api/assets/cn_cb/corr-matrix")
        assert status == 200
        assert set(corr_payload["display_names"]) == {"alpha_strong_v1", "alpha_carry_v1"}
        assert len(corr_payload["matrix"]) == 2
        assert corr_payload["method"] == "spearman"

        # 7. POST /api/assets -> 405 Method Not Allowed (strict read-only posture)
        post_req = urllib.request.Request(
            f"{srv.url}api/assets",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(post_req, timeout=5)
        assert exc_info.value.code == 405

    # Context manager exit stops server cleanly
    assert srv.is_running is False

    # 8. CLI smoke test: `python -m alfars board --help`
    proc = subprocess.run(
        [sys.executable, "-m", "alfars", "board", "--help"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, f"CLI help failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}"
    assert "--store-dir" in proc.stdout or "--host" in proc.stdout
