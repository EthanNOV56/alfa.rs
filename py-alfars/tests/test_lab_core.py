"""Offline unit, oracle-parity, and binding-contract tests for L3 ``alfars-lab`` (ADR-020 Stage 3).

All market panels, factor scores, ledger trials, and ML bundles in this module are 100% synthetic
mathematical/contract fixtures with zero private lake reads, zero network calls (other than
loopback ``127.0.0.1`` / ``::1`` FactorBoard probes), and zero optional third-party dependencies
(strictly Python stdlib + ``numpy`` + ``alfars``).
"""

from __future__ import annotations

import importlib
import json
import math
import os
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import alfars as al
from tests.oracles import lab_orchestration_oracle as oracle

# ---------------------------------------------------------------------------
# Minimal Zero-Optional-Dep Synthetic Tabular Helpers (No pandas/polars/pyarrow)
# ---------------------------------------------------------------------------


class _SyntheticColumn:
    """Minimal duck-typed column exposing ``.tolist()`` for zero-dependency ``from_dataframe``."""

    def __init__(self, values: list[Any]) -> None:
        self._values = values

    def tolist(self) -> list[Any]:
        return list(self._values)


class _SyntheticFrame:
    """Minimal duck-typed synthetic table accepted by ``AlfarsLab.from_dataframe`` without pandas/polars."""

    def __init__(self, data: dict[str, list[Any]]) -> None:
        self._data = data
        self.columns = list(data.keys())

    def __getitem__(self, key: str) -> _SyntheticColumn:
        return _SyntheticColumn(self._data[key])

    def to_dict(self) -> dict[str, list[Any]]:
        return {k: list(v) for k, v in self._data.items()}


def _synthetic_trading_days(n_days: int = 30, start: date = date(2024, 1, 2)) -> list[str]:
    """Generate deterministic weekday-only ISO dates for synthetic mathematical fixtures."""
    out: list[str] = []
    cur = start
    while len(out) < n_days:
        if cur.weekday() < 5:
            out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def _synthetic_market_frame(
    *,
    n_days: int = 30,
    include_future_ipo: bool = False,
) -> tuple[_SyntheticFrame, list[str], list[str]]:
    """Build a deterministic synthetic OHLCV panel for 6 assets (plus optional late-IPO 7th asset)."""
    days = _synthetic_trading_days(n_days)
    base_codes = [f"SYN{idx:03d}.SZ" for idx in range(1, 7)]
    codes = [*base_codes, "SYN999.SZ"] if include_future_ipo else list(base_codes)
    ipo_day_idx = n_days // 2 + 2

    trade_date: list[str] = []
    ts_code: list[str] = []
    open_col: list[float] = []
    high_col: list[float] = []
    low_col: list[float] = []
    close_col: list[float] = []
    vwap_col: list[float] = []
    vol_col: list[float] = []
    amount_col: list[float] = []

    for ti, d in enumerate(days):
        for ci, code in enumerate(codes):
            if code == "SYN999.SZ" and ti < ipo_day_idx:
                continue
            drift = 0.002 * (ci - 2.5)
            wave = 0.015 * math.sin(0.35 * ti + 0.7 * ci)
            px = 10.0 + 2.0 * ci + 0.12 * ti * (1.0 + 0.1 * ci) + 0.5 * math.cos(0.25 * ti + ci)
            px_open = px * (1.0 - 0.003 + 0.2 * wave)
            px_close = px * (1.0 + drift + wave)
            px_high = max(px_open, px_close) * 1.01
            px_low = min(px_open, px_close) * 0.99
            px_vwap = 0.5 * (px_open + px_close)
            vol = 100_000.0 * (1.0 + 0.25 * ci + 0.1 * math.sin(ti + ci))
            amt = vol * px_vwap

            trade_date.append(d)
            ts_code.append(code)
            open_col.append(round(px_open, 6))
            high_col.append(round(px_high, 6))
            low_col.append(round(px_low, 6))
            close_col.append(round(px_close, 6))
            vwap_col.append(round(px_vwap, 6))
            vol_col.append(round(vol, 3))
            amount_col.append(round(amt, 3))

    frame = _SyntheticFrame(
        {
            "trade_date": trade_date,
            "ts_code": ts_code,
            "open": open_col,
            "high": high_col,
            "low": low_col,
            "close": close_col,
            "vwap": vwap_col,
            "volume": vol_col,
            "amount": amount_col,
        }
    )
    return frame, days, codes


def _make_synthetic_lab(
    *,
    n_days: int = 30,
    include_future_ipo: bool = False,
) -> tuple[al.AlfarsLab, list[str], list[str]]:
    frame, days, codes = _synthetic_market_frame(
        n_days=n_days,
        include_future_ipo=include_future_ipo,
    )
    lab = al.AlfarsLab.from_dataframe(
        frame,
        cutoff=days[-1],
        data_range=(days[0], days[-1]),
    )
    return lab, days, codes


# ---------------------------------------------------------------------------
# 1. Hermetic Stdlib-Only Isolation of ``lab_orchestration_oracle``
# ---------------------------------------------------------------------------


def test_lab_orchestration_oracle_hermetic_stdlib_only() -> None:
    """Verify ``lab_orchestration_oracle`` imports and executes all 4 families with Python stdlib ONLY."""
    blocked = {
        "numpy",
        "scipy",
        "statsmodels",
        "sklearn",
        "cvxpy",
        "clarabel",
        "lightgbm",
        "pandas",
        "polars",
        "pyarrow",
        "vectorbt",
        "alfars",
    }

    class _StrictBlocker:
        def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
            root = fullname.split(".", 1)[0]
            if root in blocked:
                raise ImportError(f"blocked dependency: {fullname}")
            return None

    blocker = _StrictBlocker()
    saved = sys.modules.pop("tests.oracles.lab_orchestration_oracle", None)
    sys.meta_path.insert(0, blocker)
    try:
        mod = importlib.import_module("tests.oracles.lab_orchestration_oracle")

        # Family 1: TrialLedger FDR, Jacobi N_eff, DSR & OOS firewall
        f_recs = [
            {
                "dataset_fingerprint": "ds1",
                "eval_window": ("2024-01-02", "2024-02-01"),
                "label_spec": "fwd_ret(vwap, 1)",
                "canonical_expr_ast_hash": "h1",
                "p_value": 0.01,
            },
            {
                "dataset_fingerprint": "ds1",
                "eval_window": ("2024-01-02", "2024-02-01"),
                "label_spec": "fwd_ret(vwap, 1)",
                "canonical_expr_ast_hash": "h2",
                "p_value": math.nan,
            },
        ]
        s_recs = [
            {
                "dataset_fingerprint": "ds1",
                "eval_window": ("2024-01-02", "2024-02-01"),
                "pipeline_fingerprint": "p1",
                "exec_fingerprint": "e1",
                "strategy_name": "s1",
                "sharpe_ann": 1.8,
                "daily_dates": ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
                "daily_returns": [0.01, -0.005, 0.012, 0.008],
            },
            {
                "dataset_fingerprint": "ds1",
                "eval_window": ("2024-01-02", "2024-02-01"),
                "pipeline_fingerprint": "p2",
                "exec_fingerprint": "e1",
                "strategy_name": "s2",
                "sharpe_ann": 0.6,
                "daily_dates": ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
                "daily_returns": [-0.008, 0.015, -0.004, 0.011],
            },
        ]
        res = mod.oracle_trial_ledger_fdr_dsr(f_recs, s_recs, is_val_max_date="2024-02-01")
        assert res["factor"]["m_cum"] == 2
        assert math.isclose(res["factor"]["bh_q"][0], 0.02, abs_tol=1e-12)
        assert math.isnan(res["factor"]["bh_q"][1])
        assert 1.0 <= res["strategy"]["n_eff"] <= 2.0

        # Family 2: FactorBoard Host allowlist, IPv6 normalization & request frame validation
        assert mod.oracle_format_factor_board_url("[::1]", 8765) == "http://[::1]:8765/"
        assert mod.oracle_format_factor_board_url("::1", 8765) == "http://[::1]:8765/"
        allowed = mod.oracle_compute_allowed_hosts("127.0.0.1", "127.0.0.1")
        assert allowed == {"127.0.0.1", "localhost", "[::1]"}
        assert (
            mod.oracle_validate_http_request_frame(
                b"GET /api/health HTTP/1.1\r\nHost: evil.example:8765\r\n\r\n",
                allowed_hosts=allowed,
                bound_port=8765,
            )["status"]
            == 403
        )
        assert (
            mod.oracle_validate_http_request_frame(
                b"GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:8765",
                allowed_hosts=allowed,
                bound_port=8765,
            )["status"]
            == 400
        )

        # Family 3: Desensitized ml_bundle bijection, CS transform & bundle_id digest
        bundle = mod.oracle_ml_bundle_desensitize_and_deanonymize(
            features=[[[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], [[2.0, 15.0], [4.0, 25.0], [6.0, 35.0]]],
            labels=[[0.01, 0.02, 0.03], [0.04, 0.05, 0.06]],
            mask=[[True, True, True], [True, True, True]],
            dates=["2024-01-02", "2024-01-03"],
            codes=["A", "B", "C"],
            feature_names=["f1", "f2"],
            cutoff="2024-01-03",
            purge_gap=1,
            transform="cs_rank_gauss",
            seed=42,
            predictions_permuted=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
        )
        assert len(bundle["bundle_id"]) == 32
        assert all(math.isnan(v) for v in bundle["labels_permuted"][-1])

        # Family 4: Budget-aware chunk planning, PipelineSpec hash, epoch stain & PIT truncation
        plan = mod.oracle_plan_budgeted_factor_chunks(
            [("k1", ["close"]), ("k2", ["close", "volume"]), ("k3", ["open"])],
            est_rows=100,
            est_cols=10,
            max_bytes=1 << 26,
        )
        assert sum(len(c) for c in plan["chunks"]) == 3
        assert len(mod.oracle_pipeline_spec_fingerprint({"b": 1, "a": 2})) == 16
        st = mod.oracle_epoch_state_machine(
            [
                {"op": "set_cutoff", "cutoff": "2024-06-30"},
                {"op": "accept_pseudo_prod", "eval_start": "2024-07-01", "eval_end": "2024-09-30"},
                {"op": "enter_prod", "replay_start": "2024-10-01", "replay_end": "2024-12-31"},
            ]
        )
        assert st.generation == 0 and st.prod_window == ("2024-10-01", "2024-12-31")
    finally:
        sys.meta_path.remove(blocker)
        if saved is not None:
            sys.modules["tests.oracles.lab_orchestration_oracle"] = saved


# ---------------------------------------------------------------------------
# 2. Repaired alfars-py Surface (__repr__, Docstrings, Dead run() Removal, Bounds)
# ---------------------------------------------------------------------------


def test_repaired_alfars_py_surface_repr_docstrings_and_bounds(tmp_path: Path) -> None:
    """Verify Stage 3 repairs: AlfarsLab.run removed, __repr__ & docstrings present, u32 bounds & warehouse config."""
    lab = al.AlfarsLab.from_env()
    try:
        # Dead B4 AlfarsLab.run() removed
        assert not hasattr(lab, "run")

        # AlfarsLab.__repr__ & epoch/cutoff docstrings
        assert repr(lab) == "AlfarsLab(cutoff=None)"
        assert al.AlfarsLab.__doc__ and "orchestrator" in al.AlfarsLab.__doc__.lower()
        assert al.AlfarsLab.epoch.__doc__ and "lab.epoch.cutoff" in al.AlfarsLab.epoch.__doc__
        assert al.AlfarsLab.set_cutoff.__doc__ and "generation" in al.AlfarsLab.set_cutoff.__doc__

        lab.set_cutoff("2024-06-30")
        assert repr(lab) == 'AlfarsLab(cutoff="2024-06-30", generation=0)'
        assert lab.epoch is not None and lab.epoch.cutoff == "2024-06-30" and lab.epoch.generation == 0
        lab.set_cutoff("2024-07-31")
        assert repr(lab) == 'AlfarsLab(cutoff="2024-07-31", generation=1)'

        # All 9 *NS namespace handles have concise deterministic __repr__ and non-empty __doc__
        expected_ns = {
            "universe": "UniverseNS()",
            "data": "DataNS()",
            "factor": "FactorNS()",
            "strat": "StratNS()",
            "opt": "OptNS()",
            "bundle": "BundleNS()",
            "cluster": "ClusterNS()",
            "mine": "MineNS()",
            "ml": "MlNS()",
        }
        for attr, expected_repr in expected_ns.items():
            ns_obj = getattr(lab, attr)
            assert repr(ns_obj) == expected_repr
            assert type(ns_obj).__doc__ and len(type(ns_obj).__doc__.strip()) > 10

        # Repaired DTO classes expose informative __repr__ & docstrings
        ds = al.DataSource("syn", "parquet", ["1d"], {"root": "synthetic"})
        assert "DataSource(" in repr(ds) and al.DataSource.__doc__
        env = al.DataEnv("research", [ds], "syn", None, "syn", "syn")
        assert "DataEnv(" in repr(env) and al.DataEnv.__doc__
        sync_cfg = al.DataSyncConfig("syn_1d", ("2024-01-02", "2024-01-31"), "incremental")
        assert "DataSyncConfig(" in repr(sync_cfg) and al.DataSyncConfig.__doc__
        fr_cfg = al.FactorRunConfig("f1", "cs_rank(close)", "CN")
        assert "FactorRunConfig(" in repr(fr_cfg) and al.FactorRunConfig.__doc__

        # All audited DataSpec / Book / Strat classes carry non-empty docstrings
        for cls_name in (
            "UniverseSpec",
            "TableSource",
            "TableJoin",
            "StaticJoin",
            "AsofJoin",
            "EventTriggerJoin",
            "EventCountJoin",
            "EventAggJoin",
            "IntervalJoin",
            "DateAsofJoin",
            "FundamentalAsofJoin",
            "EventStateJoin",
            "IntradayRollupJoin",
            "OptionSurfaceJoin",
            "ForeignAsset",
            "Book",
            "Factor",
            "Strat",
            "StratPreview",
            "StratLgbmResearch",
            "StratLinearResearch",
            "ResearchPackage",
            "ResearchBundleRoot",
            "ResearchBundleManifest",
            "ResearchBundleImportReceipt",
        ):
            cls = getattr(al, cls_name)
            assert cls.__doc__ and len(cls.__doc__.strip()) > 10, f"missing __doc__ on {cls_name}"

        # Checked u32 day bounds on refresh() / paper_session() (reject > u32::MAX cleanly)
        too_big = (1 << 32) + 5
        with pytest.raises(ValueError, match="u32"):
            lab.refresh("pf-1", (0, too_big))
        with pytest.raises(ValueError, match="u32"):
            lab.paper_session("plan-1", (too_big, too_big))

        # Deduplicated configure_factor_warehouse: path + overrides + clear(None)
        wh_dir = tmp_path / "wh_store"
        lab.configure_factor_warehouse(
            wh_dir,
            asset_class="synthetic_eq",
            is_val_max_date="2024-06-30",
            fdr_method="by",
            fdr_alpha=0.05,
        )
        cfg = lab.factor_warehouse_config
        assert cfg is not None
        assert cfg.asset_class == "synthetic_eq"
        assert cfg.fdr_method == "by"
        lab.configure_factor_warehouse(None)
        assert lab.factor_warehouse_config is None
    finally:
        lab.close()
    assert repr(lab) == "AlfarsLab(closed=True)"


# ---------------------------------------------------------------------------
# 3. Family 1: TrialLedger Sequential FDR, DSR / Effective Trials & OOS Firewall
# ---------------------------------------------------------------------------


def test_trial_ledger_fdr_dsr_and_oos_firewall_oracle_parity(tmp_path: Path) -> None:
    """Cross-check Rust TrialLedger BH/BY-FDR, Jacobi N_eff, DSR, OOS firewall & TestUnseal vs oracle."""
    ledger_dir = tmp_path / "trial_ledger_store"
    lab = al.AlfarsLab.from_env()
    try:
        lab.configure_trial_ledger(
            al.TrialLedgerConfig(
                store_dir=str(ledger_dir),
                asset_class="synthetic_cn",
                mode="record",
                is_val_max_date="2024-03-31",
            )
        )
        assert lab.trial_ledger_mode == "record"

        scope_win = ("2024-01-02", "2024-03-29")
        factor_inputs = [
            {
                "dataset_fingerprint": "syn-ds-v1",
                "eval_window": scope_win,
                "label_spec": "fwd_ret(vwap, 5)",
                "canonical_expr_ast_hash": "hash-alpha-1",
                "factor_name": "alpha_1",
                "mean_ic": 0.045,
                "hac_t": 2.9,
                "p_value": 0.004,
            },
            # Duplicate of alpha_1 -> must NOT increment m_cum
            {
                "dataset_fingerprint": "syn-ds-v1",
                "eval_window": scope_win,
                "label_spec": "fwd_ret(vwap, 5)",
                "canonical_expr_ast_hash": "hash-alpha-1",
                "factor_name": "alpha_1_dup",
                "mean_ic": 0.045,
                "hac_t": 2.9,
                "p_value": 0.004,
            },
            {
                "dataset_fingerprint": "syn-ds-v1",
                "eval_window": scope_win,
                "label_spec": "fwd_ret(vwap, 5)",
                "canonical_expr_ast_hash": "hash-alpha-2",
                "factor_name": "alpha_2",
                "mean_ic": 0.020,
                "hac_t": 1.6,
                "p_value": 0.11,
            },
            # Non-finite p_value -> MUST still count toward m_cum (conservative penalty)
            {
                "dataset_fingerprint": "syn-ds-v1",
                "eval_window": scope_win,
                "label_spec": "fwd_ret(vwap, 5)",
                "canonical_expr_ast_hash": "hash-alpha-nan",
                "factor_name": "alpha_nan",
                "mean_ic": float("nan"),
                "hac_t": float("nan"),
                "p_value": float("nan"),
            },
        ]
        inserted_flags = [
            lab.record_factor_trial(
                scope_window=r["eval_window"],
                label_spec=r["label_spec"],
                expr_hash=r["canonical_expr_ast_hash"],
                factor_name=r["factor_name"],
                mean_ic=r["mean_ic"],
                hac_t=r["hac_t"],
                p_value=r["p_value"],
                dataset_fingerprint=r["dataset_fingerprint"],
            )
            for r in factor_inputs
        ]

        # OOS firewall: eval_window end > is_val_max_date MUST raise LookaheadError
        with pytest.raises(al.LookaheadError):
            lab.record_factor_trial(
                scope_window=("2024-01-02", "2024-04-15"),
                label_spec="fwd_ret(vwap, 5)",
                expr_hash="hash-oos",
                factor_name="oos_leak",
                mean_ic=0.08,
                hac_t=4.0,
                p_value=0.0001,
                dataset_fingerprint="syn-ds-v1",
            )

        # Strategy trials (synthetic correlated + orthogonal curves)
        s_dates = _synthetic_trading_days(20, start=date(2024, 1, 2))
        r1 = [0.004 + 0.006 * math.sin(0.5 * i) for i in range(20)]
        r2 = [0.003 + 0.005 * math.sin(0.5 * i + 0.15) for i in range(20)]  # correlated with r1
        r3 = [0.002 + 0.007 * math.cos(0.9 * i) for i in range(20)]  # near-orthogonal
        strategy_inputs = [
            {
                "dataset_fingerprint": "syn-ds-v1",
                "eval_window": scope_win,
                "pipeline_fingerprint": "pipe-001",
                "exec_fingerprint": "exec-001",
                "strategy_name": "strat_a",
                "sharpe_ann": 2.1,
                "daily_dates": s_dates,
                "daily_returns": r1,
                "skewness": -0.2,
                "excess_kurtosis": 1.1,
            },
            {
                "dataset_fingerprint": "syn-ds-v1",
                "eval_window": scope_win,
                "pipeline_fingerprint": "pipe-002",
                "exec_fingerprint": "exec-001",
                "strategy_name": "strat_b",
                "sharpe_ann": 1.5,
                "daily_dates": s_dates,
                "daily_returns": r2,
                "skewness": 0.1,
                "excess_kurtosis": 0.5,
            },
            {
                "dataset_fingerprint": "syn-ds-v1",
                "eval_window": scope_win,
                "pipeline_fingerprint": "pipe-003",
                "exec_fingerprint": "exec-001",
                "strategy_name": "strat_c",
                "sharpe_ann": 0.9,
                "daily_dates": s_dates,
                "daily_returns": r3,
                "skewness": 0.0,
                "excess_kurtosis": 0.0,
            },
        ]
        s_inserted = [
            lab.record_strategy_trial(
                scope_window=r["eval_window"],
                pipeline_fingerprint=r["pipeline_fingerprint"],
                exec_fingerprint=r["exec_fingerprint"],
                strategy_name=r["strategy_name"],
                sharpe_ann=r["sharpe_ann"],
                daily_dates=r["daily_dates"],
                daily_returns=r["daily_returns"],
                skewness=r["skewness"],
                excess_kurtosis=r["excess_kurtosis"],
                dataset_fingerprint=r["dataset_fingerprint"],
            )
            for r in strategy_inputs
        ]

        # Test unseals are irreversible append-only (no dedup)
        u1 = lab.record_test_unseal(
            scope_window=("2024-04-01", "2024-06-28"),
            strategy_fingerprint="pipe-001",
            pre_registered_gate_meta="gate-v1",
        )
        u2 = lab.record_test_unseal(
            scope_window=("2024-04-01", "2024-06-28"),
            strategy_fingerprint="pipe-001",
            pre_registered_gate_meta="gate-v1",
        )
        assert (u1, u2) == (1, 2)

        # Query live Rust reports & cross-check against pure-stdlib oracle
        f_rep = lab.query_factor_ledger(scope_window=scope_win)
        s_rep = lab.query_strategy_ledger(scope_window=scope_win)
        u_rep = lab.query_test_unseals()

        exp = oracle.oracle_trial_ledger_fdr_dsr(
            factor_inputs,
            strategy_inputs,
            test_unseals=[{"strategy_fingerprint": "pipe-001"}, {"strategy_fingerprint": "pipe-001"}],
            is_val_max_date="2024-03-31",
        )

        assert inserted_flags == exp["factor"]["dedup_inserted"] == [True, False, True, True]
        assert f_rep["m_cum"] == exp["factor"]["m_cum"] == 3
        for idx, entry in enumerate(f_rep["entries"]):
            exp_bh = exp["factor"]["bh_q"][idx]
            exp_by = exp["factor"]["by_q"][idx]
            if math.isnan(exp_bh):
                assert math.isnan(entry["bh_q"])
                assert math.isnan(entry["by_q"])
            else:
                assert math.isclose(entry["bh_q"], exp_bh, abs_tol=1e-12)
                assert math.isclose(entry["by_q"], exp_by, abs_tol=1e-12)
                assert entry["bh_q"] <= entry["by_q"] + 1e-15

        assert s_inserted == exp["strategy"]["dedup_inserted"] == [True, True, True]
        assert s_rep["n_strategies"] == exp["strategy"]["n_strategies"] == 3
        assert math.isclose(s_rep["n_eff"], exp["strategy"]["n_eff"], abs_tol=1e-10)
        assert math.isclose(s_rep["n_eff_corr"], exp["strategy"]["n_eff_corr"], abs_tol=1e-10)
        assert math.isclose(s_rep["n_eff_eigen"], exp["strategy"]["n_eff_eigen"], abs_tol=1e-10)
        assert math.isclose(s_rep["sr_trials_std_ann"], exp["strategy"]["sr_trials_std_ann"], abs_tol=1e-12)
        for got_e, exp_e in zip(s_rep["entries"], exp["strategy"]["entries"], strict=True):
            assert got_e["strategy_name"] == exp_e["strategy_name"]
            assert math.isclose(got_e["cumulative_dsr"], exp_e["cumulative_dsr"], abs_tol=1e-10)
            assert math.isclose(got_e["sr_benchmark_ann"], exp_e["sr_benchmark_ann"], abs_tol=1e-10)

        assert u_rep["n_test_unseals"] == exp["test_unseals"]["n_test_unseals"] == 2
    finally:
        lab.close()


# ---------------------------------------------------------------------------
# 4. Family 2: FactorBoard HTTP/1.1 Security Matrix, DNS Rebinding & IPv6 URLs
# ---------------------------------------------------------------------------


def test_factor_board_http_security_matrix_and_ipv6_url_oracle_parity(tmp_path: Path) -> None:
    """Verify FactorBoardServer DNS-rebinding Host defense, framing bounds, clean stop & IPv6 URL."""
    store_dir = tmp_path / "board_store"
    store_dir.mkdir(parents=True, exist_ok=True)

    srv = al.FactorWarehouse.serve(
        store_dir,
        host="127.0.0.1",
        port=0,
        open_browser=False,
        background=True,
    )
    try:
        assert srv.is_running is True
        assert srv.url == oracle.oracle_format_factor_board_url("127.0.0.1", srv.port)
        assert "FactorBoardServer(" in repr(srv)

        probe_res = oracle.oracle_factor_board_http_security_matrix(
            "127.0.0.1",
            srv.port,
            valid_path="/api/health",
            slowloris_probe=False,
            stop_callback=srv.stop,
        )
        assert probe_res["valid_get"] == 200
        assert probe_res["missing_host"] == 400
        assert probe_res["duplicate_host"] == 400
        assert probe_res["dns_rebinding_host"] == 403
        assert probe_res["wrong_port_host"] == 403
        assert probe_res["premature_eof"] == 400
        assert probe_res["exact_16kib"] == 200
        assert probe_res["oversize_16kib_plus_1"] == 431
        assert probe_res["post_method"] == 405
        assert probe_res["post_stop_refused"] is True
        assert srv.is_running is False
    finally:
        srv.stop()

    # Pure oracle parity check on IPv6 bracket normalization & bounded header frame validator
    assert oracle.oracle_format_factor_board_url("[::1]", 8765) == "http://[::1]:8765/"
    assert oracle.oracle_format_factor_board_url("::1", 8765) == "http://[::1]:8765/"
    v6_allowed = oracle.oracle_compute_allowed_hosts("[::1]", "::1")
    assert v6_allowed == {"127.0.0.1", "localhost", "[::1]"}
    assert oracle.oracle_parse_host_header("[::1]:8765") == ("[::1]", 8765)
    with pytest.raises(ValueError):
        oracle.oracle_parse_host_header("evil.com/path")


# ---------------------------------------------------------------------------
# 5. Family 3: Desensitized ml_bundle Export, Permutation Bijection, 0o600 & O_NOFOLLOW
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("transform", ["cs_rank", "cs_rank_gauss", "cs_zscore"])
def test_ml_bundle_export_import_and_security_oracle_parity(
    tmp_path: Path, transform: str
) -> None:
    """Verify exact bundle_id, permutation bijection, purge_gap PIT guard, 0o600 & symlink rejection."""
    lab, days, codes = _make_synthetic_lab(n_days=24)
    try:
        f_mom = lab.factor.eval("ts_mean(close, 3) / close - 1.0")
        f_vol = lab.factor.eval("volume / ts_mean(volume, 5)")
        assert "Factor(" in repr(f_mom)

        bdir = tmp_path / f"bundle_{transform}"
        kpath = tmp_path / f"private_key_{transform}.json"

        # PIT guard: purge_gap < label_horizon + 1 (horizon=2 => requires >= 3) must fail closed
        with pytest.raises(al.LookaheadError):
            lab.ml.export_bundle(
                {"mom": f_mom, "vol": f_vol},
                bundle_dir=str(bdir),
                key_path=str(kpath),
                label="fwd_ret(vwap, 2)",
                purge_gap=2,
                transform=transform,
                seed=2024,
            )

        meta = lab.ml.export_bundle(
            {"mom": f_mom, "vol": f_vol},
            bundle_dir=str(bdir),
            key_path=str(kpath),
            label=None,
            purge_gap=3,
            transform=transform,
            seed=2024,
        )
        assert len(meta["bundle_id"]) == 32
        assert meta["shape"] == [len(days), len(codes), 2]
        assert meta["transform"] == transform
        assert meta["purge_gap"] == 3

        # Cross-check exact raw feature matrices and bundle_id against pure-stdlib oracle
        # Note: export_bundle consumes raw (unlagged or lagged) values stored in FactorValueRecord;
        # extract the exact exported inputs via factor.values (sorted codes) to verify 0-bit parity.
        v_mom = np.asarray(f_mom.values, dtype=np.float64)
        v_vol = np.asarray(f_vol.values, dtype=np.float64)
        t_dim, n_dim = v_mom.shape
        feat_3d = [
            [[float(v_mom[ti, ni]), float(v_vol[ti, ni])] for ni in range(n_dim)]
            for ti in range(t_dim)
        ]

        # Build synthetic lagged permuted predictions (row 0 all NaN per lag_sessions == 1 anti-lookahead guard)
        pred_perm = [
            [math.nan] * n_dim if ti == 0 else [float(0.01 * ti + 0.001 * pa) for pa in range(n_dim)]
            for ti in range(t_dim)
        ]
        oracle_out = oracle.oracle_ml_bundle_desensitize_and_deanonymize(
            features=feat_3d,
            labels=None,
            mask=None,
            dates=list(f_mom.date_strs),
            codes=list(f_mom.symbols),
            feature_names=["mom", "vol"],
            cutoff=days[-1],
            purge_gap=3,
            transform=transform,
            seed=2024,
            predictions_permuted=pred_perm,
            bundle_dir=bdir,
            key_path=kpath,
        )

        # Verify 0-bit parity on bundle_id, asset_perm, feature_perm, .npy files, zero PII & 0o600
        key_doc = json.loads(kpath.read_text(encoding="utf-8"))
        assert key_doc["asset_perm"] == oracle_out["asset_perm"]
        assert key_doc["feature_perm"] == oracle_out["feature_perm"]
        assert meta["bundle_id"] == oracle_out["bundle_id"]
        assert (bdir / "features.npy").read_bytes() == oracle_out["features_npy"]
        assert (bdir / "mask.npy").read_bytes() == oracle_out["mask_npy"]
        assert oracle_out["disk_checks"]["zero_pii"] is True
        assert oracle_out["disk_checks"]["key_outside_bundle"] is True
        if os.name == "posix":
            assert oracle_out["disk_checks"]["key_mode_octal"] == "0o600"

        # Reversible prediction import matches oracle inverse-scatter with tol = 0.0
        imp = lab.ml.import_predictions(
            np.asarray(pred_perm, dtype=np.float64),
            key_path=str(kpath),
            bundle_id=meta["bundle_id"],
            name="pred_alpha",
            already_lagged=True,
        )
        np.testing.assert_array_equal(
            np.asarray(imp.values, dtype=np.float64),
            np.asarray(oracle_out["restored_predictions"], dtype=np.float64),
        )

        # O_NOFOLLOW symlink & 0o644 permission rejection on private_key.json & bundle_dir (Unix)
        if os.name == "posix":
            sym_key = tmp_path / f"sym_key_{transform}.json"
            os.symlink(kpath, sym_key)
            with pytest.raises((RuntimeError, ValueError, OSError)):
                lab.ml.import_predictions(
                    np.asarray(pred_perm, dtype=np.float64),
                    key_path=str(sym_key),
                    bundle_id=meta["bundle_id"],
                    already_lagged=True,
                )

            world_key = tmp_path / f"world_key_{transform}.json"
            world_key.write_bytes(kpath.read_bytes())
            os.chmod(world_key, 0o644)
            with pytest.raises((RuntimeError, ValueError, OSError)):
                lab.ml.import_predictions(
                    np.asarray(pred_perm, dtype=np.float64),
                    key_path=str(world_key),
                    bundle_id=meta["bundle_id"],
                    already_lagged=True,
                )

            decoy = tmp_path / f"decoy_{transform}.npy"
            decoy.write_bytes((bdir / "mask.npy").read_bytes())
            sym_bdir = tmp_path / f"sym_bundle_{transform}"
            sym_bdir.mkdir()
            (sym_bdir / "manifest.json").write_bytes((bdir / "manifest.json").read_bytes())
            (sym_bdir / "features.npy").write_bytes((bdir / "features.npy").read_bytes())
            os.symlink(decoy, sym_bdir / "mask.npy")
            with pytest.raises((RuntimeError, ValueError, OSError)):
                lab.ml.submit_bundle(
                    str(sym_bdir),
                    backend=al.RemoteHttpBackend(url="https://127.0.0.1:9/unused"),
                    key_path=str(kpath),
                    bundle_id=meta["bundle_id"],
                    already_lagged=True,
                )
    finally:
        lab.close()


# ---------------------------------------------------------------------------
# 6. Family 4: Sidecar Attach, Budgeted Chunk Eval, Batch Pipelines, Parity & PIT Truncation
# ---------------------------------------------------------------------------


def test_stage2_absorbed_orchestration_and_pit_truncation_oracle_parity() -> None:
    """Verify attach_sidecar_table, eval_factors_chunked, run_pipelines_batch, audit_parity & audit_truncation (tol=0.0)."""
    lab, days, _codes = _make_synthetic_lab(n_days=30, include_future_ipo=True)
    try:
        # 1. attach_sidecar_table (in-memory zero-disk left join)
        base_panel = lab.panel(fields=["close"])
        panel_dates = base_panel["dates"]
        panel_codes = base_panel["codes"]
        side_d: list[str] = []
        side_c: list[str] = []
        side_v: list[float] = []
        for ti, d in enumerate(panel_dates):
            for ci, c in enumerate(panel_codes):
                side_d.append(d)
                side_c.append(c)
                side_v.append(float(10.0 + ti * 0.5 + ci))
        side_frame = _SyntheticFrame(
            {"trade_date": side_d, "ts_code": side_c, "ext_signal": side_v}
        )
        attached = lab.data.attach(
            side_frame,
            on=["trade_date", "ts_code"],
            fields=["ext_signal"],
        )
        assert attached == ["ext_signal"]

        # 2. eval_factors_chunked (budget-aware chunking + non-strict fault isolation)
        exprs = {
            "f_mom": "close / ts_delay(close, 3) - 1.0",
            "f_vol": "volume / ts_mean(volume, 5)",
            "f_side": "cs_rank(ext_signal)",
            "f_bad": "nonexistent_field_xyz + 1.0",
        }
        eval_res = lab.factor.eval_many(exprs, batch_size=2, strict=False)
        assert set(eval_res["factors"].keys()) == {"f_mom", "f_vol", "f_side"}
        assert "f_bad" in eval_res["failures"]
        assert eval_res["succeeded"] == 3
        assert eval_res["failed"] == 1
        assert eval_res["batches"] >= 2

        # Cross-check chunk planner math against independent stdlib oracle
        chunk_plan = oracle.oracle_plan_budgeted_factor_chunks(
            [
                ("f_mom", ["close"]),
                ("f_vol", ["volume"]),
                ("f_side", ["ext_signal"]),
                ("f_bad", []),
            ],
            est_rows=len(days),
            est_cols=len(panel_codes),
            max_bytes=1 << 28,
            batch_size=2,
        )
        assert chunk_plan["chunk_size"] == 2
        assert len(chunk_plan["chunks"]) == 2

        # 3. run_pipelines_batch (shared factor deduplication + bit-exact parity with standalone run)
        p1 = al.Pipeline(
            name="syn_pipe_a",
            factors={"mom": "cs_rank(close / ts_delay(close, 3) - 1.0)", "vol": "cs_rank(volume)"},
            blend=al.BlendSpec(method="equal_weight"),
            execution=al.ExecutionSpec(execution="vwap", fee=0.0, slippage=0.0, tradable=False),
        )
        p2 = al.Pipeline(
            name="syn_pipe_b",
            factors={"mom": "cs_rank(close / ts_delay(close, 3) - 1.0)", "side": "cs_rank(ext_signal)"},
            blend=al.BlendSpec(method="equal_weight"),
            execution=al.ExecutionSpec(execution="vwap", fee=0.0, slippage=0.0, tradable=False),
        )
        # Canonical PipelineSpec fingerprint parity with stdlib oracle
        spec_json = json.loads(p1.to_json())
        assert p1.fingerprint == oracle.oracle_pipeline_spec_fingerprint(spec_json)

        comp = lab.run_pipelines({"a": p1, "b": p2}, run_backtest=True)
        single_a = lab.run_pipeline(p1, run_backtest=True)
        batch_a = comp["a"]
        np.testing.assert_array_equal(
            np.asarray(batch_a.signal.values, dtype=np.float64),
            np.asarray(single_a.signal.values, dtype=np.float64),
        )

        # 4. audit_parity (matrix backtest vs chronological bar-mode pseudo-production)
        parity_exec = al.ExecutionSpec(
            execution="vwap",
            sizing="nav",
            fee=0.0,
            slippage=0.0,
            tradable=False,
        )
        p_nav = al.Pipeline(
            name="syn_pipe_nav",
            factors={"mom": "cs_rank(close / ts_delay(close, 3) - 1.0)"},
            blend=al.BlendSpec(method="equal_weight"),
            optimizer=al.BookSpec(mode="long_only", max_weight=0.5),
            execution=parity_exec,
        )
        parity = lab.audit_parity(
            p_nav,
            window=(days[8], days[-2]),
            initial_cash=1_000_000.0,
            execution=parity_exec,
        )
        assert parity["signal_max_abs_diff"] == 0.0
        assert parity["weight_max_abs_diff"] == 0.0
        assert parity["solver_status_match_rate"] == 1.0
        assert parity["nav_tracking_error"] < 1e-6

        # 5. audit_truncation (zero-disk clone_truncated_in_memory, tol=0.0, future-IPO symbol isolation)
        t_mid = days[14]  # strictly before SYN999.SZ IPO (ipo_day_idx = 17)
        trunc_rep = lab.audit_truncation(
            p1,
            trunc_dates=[t_mid, days[22]],
            tol=0.0,
        )
        assert trunc_rep.passed is True
        assert trunc_rep.max_abs_diff == 0.0
        assert trunc_rep.universe_mismatch_cells == 0

        # Independent oracle verification of zero future-symbol leakage on synthetic rows
        frame_obj, _, _ = _synthetic_market_frame(n_days=30, include_future_ipo=True)
        raw_dict = frame_obj.to_dict()
        row_dicts = [
            {"trade_date": d, "ts_code": c}
            for d, c in zip(raw_dict["trade_date"], raw_dict["ts_code"], strict=True)
        ]
        trunc_oracle = oracle.oracle_truncate_rows_in_memory(
            row_dicts, date_col="trade_date", symbol_col="ts_code", t_star=t_mid
        )
        assert "SYN999.SZ" not in trunc_oracle["symbols"]
        assert trunc_oracle["max_date"] == t_mid

        # Oracle detects synthetic future-symbol weight leakage cleanly
        leak_check = oracle.oracle_truncation_compare(
            full_dates=["2024-01-02", "2024-01-03"],
            full_codes=["A", "B", "FUTURE_IPO"],
            full_values=[[0.5, 0.5, 0.05], [0.5, 0.5, 0.0]],
            trunc_dates=["2024-01-02", "2024-01-03"],
            trunc_codes=["A", "B"],
            trunc_values=[[0.5, 0.5], [0.5, 0.5]],
            trunc_date="2024-01-03",
            tol=0.0,
            check_future_zero=True,
        )
        assert leak_check["passed"] is False
        assert leak_check["future_symbol_violations"] == 1
    finally:
        lab.close()
