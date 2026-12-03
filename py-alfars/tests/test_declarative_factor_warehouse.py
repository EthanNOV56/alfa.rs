"""Contract tests for AF-107: Declarative FactorWarehouse binding on from_data_spec
with tiered alpha/context roles, TrialLedger shared M_cum integration, OOS firewall,
and Polars / Markdown / HTML catalog exports.

Note: All market panels in this module are explicitly labeled mathematical fixtures
designed to test financial invariants, PIT truncation invariance (tol=0.0), and
BH/BY-FDR parity against SciPy.
"""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import alfars as al


def _build_fixture_panel(tmp_path: Path, n_days: int = 90, n_syms: int = 20) -> tuple[Path, list[str]]:
    """Build a deterministic synthetic market panel fixture (clearly labeled mathematical fixture).

    Constructs:
    - `close`, `open`, `vwap`, `volume`, `amount`: positive deterministic series.
    - `planted_alpha`: strictly causal feature positively correlated with next-day open/vwap return.
    - `noise_alpha`: zero-mean orthogonal deterministic pseudo-noise.
    - `regime_ctx`: non-monotonic cross-sectional volatility/regime state variable (role='context').
    - `u_flag`: tradable universe flag (`1.0` for all active rows).
    """
    rng = np.random.default_rng(20261201)
    start = dt.date(2022, 1, 3)
    dates: list[dt.date] = []
    cur = start
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += dt.timedelta(days=1)

    syms = [f"CB{i:04d}.SH" for i in range(1, n_syms + 1)]
    date_strs = [d.isoformat() for d in dates]

    # Pre-generate causal signal matrix (T x N) and forward-linked returns so `planted_alpha`
    # has a clean, strictly causal positive Rank IC and strong quantile monotonicity.
    planted = rng.normal(0.0, 1.0, size=(n_days, n_syms))
    noise = rng.normal(0.0, 1.0, size=(n_days, n_syms))
    # Non-monotonic regime/state variable: U-shaped in planted signal (zero linear IC, clean finite values)
    regime = np.abs(planted) + 0.25

    prices = np.full((n_days, n_syms), 100.0, dtype=np.float64)
    for t in range(1, n_days):
        # Strictly causal 1-session lag: signal observed at close of t-2 executes at t-1 open/vwap
        # and earns forward return from t-1 -> t.
        if t >= 2:
            sig_lag2 = planted[t - 2]
            ret = 0.012 * sig_lag2 + rng.normal(0.0, 0.006, size=n_syms)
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
    rows_planted: list[float] = []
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
            rows_planted.append(float(planted[t, i]))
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
            "planted_alpha": rows_planted,
            "noise_alpha": rows_noise,
            "regime_ctx": rows_regime,
            "u_flag": rows_uflag,
        }
    )
    parquet_path = tmp_path / "fixture_cb_panel.parquet"
    df.write_parquet(parquet_path)
    return parquet_path, date_strs


def _open_fixture_lab(parquet_path: Path, cutoff: str) -> al.AlfarsLab:
    spec = al.DataSpec(
        primary=al.TableSource(str(parquet_path), date_col="trade_date", key="ts_code"),
        allow_custom_fields=True,
        universes=[al.UniverseSpec("U_entry", "gt(u_flag, 0.5)")],
    )
    return al.AlfarsLab.from_data_spec(spec, cutoff=cutoff)


def test_af107_unbound_error_and_env_config_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parquet_path, dates = _build_fixture_panel(tmp_path)
    with _open_fixture_lab(parquet_path, cutoff=dates[-1]) as lab:
        # Unbound warehouse gives clear actionable error pointing to configure_factor_warehouse
        with pytest.raises(RuntimeError, match="configure_factor_warehouse"):
            lab.factor.list()
        with pytest.raises(RuntimeError, match="configure_factor_warehouse"):
            lab.factor.profile()

        # Without ALFARS_WAREHOUSE_DIR, store_dir=None raises ValueError
        monkeypatch.delenv("ALFARS_WAREHOUSE_DIR", raising=False)
        with pytest.raises(ValueError, match="ALFARS_WAREHOUSE_DIR"):
            al.FactorWarehouseConfig(store_dir=None, asset_class="cn_cb")

        # With ALFARS_WAREHOUSE_DIR set, store_dir=None resolves automatically
        env_dir = tmp_path / "env_wh"
        monkeypatch.setenv("ALFARS_WAREHOUSE_DIR", str(env_dir))
        cfg = al.FactorWarehouseConfig(store_dir=None, asset_class="cn_cb", is_val_max_date=dates[-1])
        assert cfg.store_dir == str(env_dir)
        assert cfg.asset_class == "cn_cb"
        assert cfg.is_val_max_date == dates[-1]

        lab.configure_factor_warehouse(cfg)
        assert lab.factor_warehouse_config is not None
        assert lab.factor_warehouse_config.asset_class == "cn_cb"
        assert lab.factor.profile().asset_class == "cn_cb"

        page = lab.factor.list()
        assert len(page) == 0
        assert page.m_cum == 0

        # Unbind cleanly via None
        lab.configure_factor_warehouse(None)
        assert lab.factor_warehouse_config is None
        with pytest.raises(RuntimeError, match="configure_factor_warehouse"):
            lab.factor.list()


def test_af107_factor_warehouse_from_data_spec_binding_and_roles(tmp_path: Path) -> None:
    parquet_path, dates = _build_fixture_panel(tmp_path, n_days=90, n_syms=20)
    wh_dir = tmp_path / "warehouse"
    ledger_dir = tmp_path / "ledger"
    train_end = dates[-1]

    with _open_fixture_lab(parquet_path, cutoff=train_end) as lab:
        # Quick declarative binding directly with store_dir path + kwargs
        lab.configure_factor_warehouse(
            wh_dir,
            asset_class="cn_cb",
            is_val_max_date=train_end,
            fdr_method="bh",
            fdr_alpha=0.10,
            minimum_effect=0.05,
            desired_power=0.50,
            min_monotonicity=0.50,
            groups=5,
            ic_horizon=1,
            execution="open",
        )
        # Bind TrialLedger to verify shared honest M_cum denominator
        lab.configure_trial_ledger(
            al.TrialLedgerConfig(
                ledger_dir,
                mode="record",
                asset_class="cn_cb",
                is_val_max_date=train_end,
            )
        )

        # Seed 1 prior external factor trial in TrialLedger so M_cum includes cross-channel history
        eval_win = (dates[5], train_end)
        lab.record_factor_trial(
            scope_window=eval_win,
            label_spec="fwd_ret(open,1)",
            expr_hash="external_prior_trial_hash_0001",
            factor_name="prior_external_trial",
            mean_ic=0.001,
            hac_t=0.1,
            p_value=0.92,
        )

        # 1. Verify AST synonym deduplication & role isolation on reserve()
        c_alpha_good = al.FactorCandidate(
            "planted_alpha_v1",
            "cs_rank(planted_alpha)",
            universe="U_entry",
            direction="long",
            tags=["value", "cb"],
            market="cn_cb",
            role="alpha",
        )
        c_alpha_alias = al.FactorCandidate(
            "planted_alpha_alias",
            "cs_rank( (planted_alpha) )",
            universe="U_entry",
            direction="long",
            tags=["alias"],
            market="cn_cb",
            role="alpha",
        )
        c_alpha_noise = al.FactorCandidate(
            "noise_alpha",
            "cs_rank(noise_alpha)",
            universe="U_entry",
            direction="long",
            market="cn_cb",
            role="alpha",
        )
        # Sparse/un-evaluable alpha: must NOT abort batch, must go to graveyard at p=1.0
        c_alpha_sparse = al.FactorCandidate(
            "sparse_broken",
            "cs_rank(where(gt(close, 1e12), close, nan))",
            universe="U_entry",
            direction="long",
            market="cn_cb",
            role="alpha",
        )
        # Non-monotonic regime state variable under role="context": must admit without monotonicity/IC gate
        c_ctx = al.FactorCandidate(
            "regime_vol_ctx",
            "regime_ctx",
            universe="U_entry",
            direction="long",
            tags=["regime"],
            market="cn_cb",
            role="context",
        )
        # Same expression as good alpha but under role="context" -> distinct release_id!
        r_alpha = lab.factor.reserve(c_alpha_good)
        r_alias = lab.factor.reserve(c_alpha_alias)
        assert not r_alpha.existing_definition_alias
        assert r_alias.existing_definition_alias
        assert r_alias.release_id == r_alpha.release_id
        assert len(lab.factor.aliases(r_alpha.release_id)) == 2

        r_ctx_same_expr = lab.factor.reserve(
            al.FactorCandidate("planted_as_ctx", "cs_rank(planted_alpha)", universe="U_entry", role="context")
        )
        assert r_ctx_same_expr.release_id != r_alpha.release_id

        # Lookahead operator must be rejected immediately
        with pytest.raises((RuntimeError, ValueError)):
            lab.factor.reserve(
                al.FactorCandidate("leak_op", "fwd_ret(close, 5)", universe="U_entry", role="alpha")
            )

        # 2. Run Train-only admission batch with alpha + alias + noise + sparse + context
        report = lab.factor.test_batch(
            [c_alpha_good, c_alpha_alias, c_alpha_noise, c_alpha_sparse, c_ctx],
            window=eval_win,
            train_end=train_end,
            reason="initial cb screening batch",
        )
        assert report.trigger == "cohort"
        assert report.eval_window == eval_win
        # 1 external prior trial + 3 distinct alpha candidates (good, noise, sparse) = 4;
        # alias & context do NOT inflate alpha M_cum!
        assert report.m_cum == 4

        by_name = {e.display_name: e for e in report.entries}
        good_rec = by_name["planted_alpha_v1"]
        noise_rec = by_name["noise_alpha"]
        sparse_rec = by_name["sparse_broken"]
        ctx_rec = by_name["regime_vol_ctx"]

        # Strong planted alpha admitted cleanly with tol=0.0 truncation invariance
        assert good_rec.role == "alpha"
        assert good_rec.lifecycle == "registered"
        assert good_rec.freshness == "valid"
        assert good_rec.admission_rejections == []
        assert good_rec.out_of_sample_verdict == "fresh"
        assert good_rec.truncation_max_diff == 0.0
        assert good_rec.mean_ic is not None and good_rec.mean_ic > 0.10
        assert good_rec.monotonicity is not None and good_rec.monotonicity >= 0.50
        assert good_rec.adjusted_q_value is not None and good_rec.adjusted_q_value <= 0.10

        # Noise & sparse factors persisted in graveyard (never dropped)
        assert noise_rec.lifecycle == "rejected"
        assert len(noise_rec.admission_rejections) > 0
        assert sparse_rec.lifecycle == "rejected"
        assert "evaluation_failed" in sparse_rec.admission_rejections
        assert sparse_rec.effective_p_value == 1.0

        # Context feature admitted on PIT + coverage + finite hygiene despite zero linear IC
        assert ctx_rec.role == "context"
        assert ctx_rec.lifecycle == "registered"
        assert ctx_rec.freshness == "valid"
        assert ctx_rec.truncation_max_diff == 0.0
        assert ctx_rec.admission_rejections == []

        # Intra-batch alias reported as exact_alias
        assert len(report.aliases) == 1

        # 3. Verify TrialLedger received all 3 alpha candidates (including sparse at p=1.0)
        ledger_summary = lab.query_factor_ledger(scope_window=eval_win)
        assert ledger_summary["m_cum"] == 4

        # Cross-check BH-FDR q-values against SciPy oracle when installed
        try:
            from scipy.stats import false_discovery_control
        except ImportError:
            false_discovery_control = None
        if false_discovery_control is not None:
            p_map = {e["canonical_expr_ast_hash"]: e["p_value"] for e in ledger_summary["entries"]}
            hashes = sorted(p_map.keys())
            p_vec = np.array([p_map[h] for h in hashes], dtype=np.float64)
            q_scipy = dict(zip(hashes, false_discovery_control(p_vec, method="bh"), strict=True))
            for rec in (good_rec, noise_rec, sparse_rec):
                assert rec.adjusted_q_value is not None
                assert math.isclose(
                    rec.adjusted_q_value,
                    float(q_scipy[rec.canonical_ast_hash]),
                    abs_tol=1e-10,
                )

        # 4. Verify list(role=...) filtering, Polars / summary_table, and Markdown / HTML exports
        alpha_page = lab.factor.list(status="registered", freshness="valid", role="alpha")
        ctx_page = lab.factor.list(status="registered", freshness="valid", role="context")
        grave_page = lab.factor.list(status="rejected", freshness="any")
        assert [r.display_name for r in alpha_page.records] == ["planted_alpha_v1"]
        assert [r.display_name for r in ctx_page.records] == ["regime_vol_ctx"]
        assert {r.display_name for r in grave_page.records} == {"noise_alpha", "sparse_broken"}

        df_page = alpha_page.to_polars()
        assert isinstance(df_page, pl.DataFrame)
        assert df_page.height == 1
        assert df_page["role"].to_list() == ["alpha"]

        df_report = report.summary_table()
        assert isinstance(df_report, pl.DataFrame)
        assert df_report.height == len(report.entries)

        md_path = tmp_path / "catalog.md"
        md_text = lab.factor.export_catalog(format="markdown", path=md_path)
        assert md_path.is_file()
        assert "Admitted Alpha Factors" in md_text
        assert "Admitted Context Features" in md_text
        assert "Falsified Graveyard" in md_text
        assert "planted_alpha_v1" in md_text
        assert "regime_vol_ctx" in md_text
        assert "sparse_broken" in md_text

        html_text = lab.factor.export_catalog(format="html")
        assert "<!doctype html>" in html_text
        assert "planted_alpha_v1" in html_text

        # 5. Anti-snooping: re-testing exact same factor on same window flags holdout_not_fresh ("reused")
        retest = lab.factor.test_batch([c_alpha_good], window=eval_win, train_end=train_end)
        retest_rec = retest.entries[0]
        assert retest_rec.out_of_sample_verdict == "reused"
        assert "holdout_not_fresh" in retest_rec.admission_rejections
        assert retest_rec.freshness == "due"

        # 6. Policy revision without re-evaluating market data
        rev = lab.factor.revise_policy(
            report.family_id,
            fdr_method="by",
            fdr_alpha=0.001,
            minimum_effect=0.95,
            desired_power=0.90,
            actor="pm_review",
            reason="tighten minimum_effect to stress lifecycle transition",
        )
        assert rev.trigger == "policy_revision"
        assert rev.policy_id != report.policy_id
        # B1: revise_policy must preserve external TrialLedger trials in M_cum (never shrink to 3)
        assert rev.m_cum == 4
        assert len(rev.lifecycle_updates) >= 1
        hist = lab.factor.history(good_rec.release_id)
        assert len(hist) >= 3  # reserve -> register -> mark_due (retest) -> policy revision
        assert isinstance(hist.to_polars(), pl.DataFrame)

        # Minor 5: to_dict() exposes all record getters including lineage & audit IDs
        rec_dict = good_rec.to_dict()
        for key in (
            "cohort_id",
            "attempt_id",
            "warehouse_batch_id",
            "decision_event_id",
            "at_micros",
        ):
            assert key in rec_dict

    # 7. Cross-session persistence check on a fresh Lab
    with _open_fixture_lab(parquet_path, cutoff=train_end) as lab2:
        lab2.configure_factor_warehouse(wh_dir, asset_class="cn_cb", is_val_max_date=train_end)
        reloaded = lab2.factor.get(good_rec.release_id)
        assert reloaded.display_name == "planted_alpha_v1"
        assert reloaded.role == "alpha"
        # Persisted external_ledger_trials keep M_cum == 4 across sessions even without live TrialLedger
        assert lab2.factor.list(status="any", freshness="any").m_cum == 4


def test_af107_oos_firewall_blocks_post_cutoff_and_post_val_max_date(tmp_path: Path) -> None:
    parquet_path, dates = _build_fixture_panel(tmp_path, n_days=40, n_syms=10)
    wh_dir = tmp_path / "wh_firewall"
    mid_date = dates[20]
    late_date = dates[-1]

    # Case A: lab.cutoff > is_val_max_date must fail closed with LookaheadError
    with _open_fixture_lab(parquet_path, cutoff=late_date) as lab:
        lab.configure_factor_warehouse(wh_dir, asset_class="cn_cb", is_val_max_date=mid_date)
        cand = al.FactorCandidate("f_oos", "cs_rank(close)", universe="U_entry", role="alpha")
        with pytest.raises(al.LookaheadError):
            lab.factor.test_batch([cand], window=(dates[2], mid_date))

    # Case B: window[1] > train_end must fail closed with LookaheadError
    with _open_fixture_lab(parquet_path, cutoff=mid_date) as lab:
        lab.configure_factor_warehouse(wh_dir, asset_class="cn_cb", is_val_max_date=mid_date)
        cand = al.FactorCandidate("f_train_bound", "cs_rank(close)", universe="U_entry", role="alpha")
        with pytest.raises(al.LookaheadError):
            lab.factor.test_batch([cand], window=(dates[2], mid_date), train_end=dates[10])


def test_af107_adversarial_invariants(tmp_path: Path) -> None:
    """Regression tests for AF-107 adversarial review invariants (B2, B3, B5, interval overlap)."""
    parquet_path, dates = _build_fixture_panel(tmp_path, n_days=60, n_syms=16)
    wh_dir = tmp_path / "wh_adv"
    cutoff_date = dates[-1]

    with _open_fixture_lab(parquet_path, cutoff=cutoff_date) as lab:
        lab.configure_factor_warehouse(
            wh_dir,
            asset_class="cn_cb",
            is_val_max_date=cutoff_date,
            fdr_alpha=0.10,
            minimum_effect=0.02,
            desired_power=0.50,
            min_monotonicity=0.50,
            ic_horizon=1,
            execution="open",
        )

        # B5: FactorCandidate with default universe="default" inherits mask="U_entry"
        cand_default_u = al.FactorCandidate("planted_default_u", "cs_rank(planted_alpha)")
        assert cand_default_u.universe == "default"
        w1 = (dates[5], dates[40])
        rep1 = lab.factor.test_batch([cand_default_u], window=w1, mask="U_entry")
        assert rep1.entries[0].universe == "U_entry"
        assert rep1.entries[0].out_of_sample_verdict == "fresh"
        # B3: lab.cutoff & lab.data_range must be cleanly restored after clamping to window[1] < cutoff
        eval_after = lab.factor.eval_raw("close")
        assert eval_after["dates"][-1] == cutoff_date

        # Minor 1: 1-day-shifted overlapping window on same definition must be flagged "reused"
        w_overlap = (dates[6], dates[41])
        rep_overlap = lab.factor.test_batch([cand_default_u], window=w_overlap, mask="U_entry")
        assert rep_overlap.entries[0].out_of_sample_verdict == "reused"
        assert "holdout_not_fresh" in rep_overlap.entries[0].admission_rejections

        # B2: Dict candidate cannot self-certify truncation_max_diff=0.0 to bypass audit;
        # on a degenerate 1-day window where internal truncation check cannot verify invariance,
        # the forged 0.0 is ignored and truncation_audit_failed is recorded.
        forged = {
            "name": "forged_trunc_ctx",
            "expression": "regime_ctx",
            "role": "context",
            "truncation_max_diff": 0.0,
        }
        rep_forged = lab.factor.test_batch(
            [forged],
            window=(dates[10], dates[10]),
            mask="U_entry",
        )
        rec_forged = rep_forged.entries[0]
        assert rec_forged.lifecycle == "rejected"
        assert "truncation_audit_failed" in rec_forged.admission_rejections


def test_af107_runtime_docstrings_present() -> None:
    for obj in (
        al.FactorWarehouseConfig,
        al.DeclarativeFactorRecord,
        al.DeclarativeFactorPage,
        al.DeclarativeFactorHistory,
        al.DeclarativeFactorBatchReport,
        al.AlfarsLab.configure_factor_warehouse,
    ):
        assert (getattr(obj, "__doc__", None) or "").strip(), f"Missing __doc__ on {obj}"


def _build_fixture_panel_with_start(
    tmp_path: Path,
    start: dt.date,
    n_days: int = 80,
    n_syms: int = 16,
    filename: str = "fixture_af110_panel.parquet",
) -> tuple[Path, list[str]]:
    """Build a deterministic synthetic market panel fixture starting on `start`."""
    rng = np.random.default_rng(20261202)
    dates: list[dt.date] = []
    cur = start
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += dt.timedelta(days=1)

    syms = [f"CB{i:04d}.SH" for i in range(1, n_syms + 1)]
    date_strs = [d.isoformat() for d in dates]

    planted = rng.normal(0.0, 1.0, size=(n_days, n_syms))
    regime = np.abs(planted) + 0.25
    prices = np.full((n_days, n_syms), 100.0, dtype=np.float64)
    for t in range(1, n_days):
        if t >= 2:
            ret = 0.014 * planted[t - 2] + rng.normal(0.0, 0.005, size=n_syms)
        else:
            ret = rng.normal(0.0, 0.005, size=n_syms)
        prices[t] = prices[t - 1] * np.exp(ret)

    rows = []
    for t, d in enumerate(dates):
        for i, s in enumerate(syms):
            c = float(prices[t, i])
            rows.append(
                {
                    "trade_date": d,
                    "ts_code": s,
                    "open": c,
                    "high": c * 1.01,
                    "low": c * 0.99,
                    "close": c,
                    "vwap": c,
                    "volume": 100_000.0,
                    "amount": 100_000.0 * c,
                    "planted_alpha": float(planted[t, i]),
                    "regime_ctx": float(regime[t, i]),
                    "u_flag": 1.0,
                }
            )
    parquet_path = tmp_path / filename
    pl.DataFrame(rows).write_parquet(parquet_path)
    return parquet_path, date_strs


def test_af110_factor_warehouse_test_batch_weekend_window_end(tmp_path: Path) -> None:
    """AF-110: weekend/holiday window[1] <= lab.cutoff snaps downward to last trading session
    and matches Friday parity identically while keeping fail-closed LookaheadError when window[1] > cutoff."""
    # 1. Exact AF-110 minimal repro: 2022-12-26 (Mon) .. 2022-12-30 (Fri); 2022-12-31 is Saturday
    repro_dates = ["20221226", "20221227", "20221228", "20221229", "20221230"]
    repro_rows = [
        {
            "trade_date": d,
            "ts_code": f"110{j:03d}.SH",
            "open": 100.0 + 0.2 * t + j,
            "high": 101.0 + 0.2 * t + j,
            "low": 99.0 + 0.2 * t + j,
            "close": 100.1 + 0.2 * t + j,
            "vwap": 100.0 + 0.2 * t + j,
            "volume": 1e5,
            "amount": (100.0 + 0.2 * t + j) * 1e5,
        }
        for t, d in enumerate(repro_dates)
        for j in range(10)
    ]
    repro_spec = al.DataSpec(
        primary=al.TableSource(pl.DataFrame(repro_rows), key="ts_code", date_col="trade_date")
    )
    with al.AlfarsLab.from_data_spec(
        repro_spec, cutoff="2022-12-31", data_range=("2022-12-26", "2022-12-31")
    ) as lab_repro:
        lab_repro.configure_factor_warehouse(
            tmp_path / "wh_repro",
            asset_class="syn_cb",
            is_val_max_date="2022-12-31",
            require_truncation_audit=False,
        )
        res_repro = lab_repro.factor.test_batch(
            [{"name": "ctx_close", "expression": "close", "role": "context"}],
            window=("2022-12-26", "2022-12-31"),
        )
        assert res_repro.eval_window == ("2022-12-26", "2022-12-30")
        assert res_repro.entries[0].lifecycle == "registered"
        assert res_repro.entries[0].admission_rejections == []

    # 2. Full alpha + context + TrialLedger parity: Saturday 2022-12-31 vs Friday 2022-12-30
    parquet_path, dates = _build_fixture_panel_with_start(
        tmp_path, start=dt.date(2022, 9, 12), n_days=80, n_syms=16
    )
    assert dates[-1] == "2022-12-30"
    win_start = dates[4]
    candidates = [
        al.FactorCandidate(
            "planted_alpha_af110",
            "cs_rank(planted_alpha)",
            universe="U_entry",
            direction="long",
            market="cn_cb",
            role="alpha",
        ),
        al.FactorCandidate(
            "regime_ctx_af110",
            "regime_ctx",
            universe="U_entry",
            direction="long",
            market="cn_cb",
            role="context",
        ),
    ]

    def _run_case(tag: str, win_end: str) -> tuple[al.DeclarativeFactorBatchReport, dict]:
        with _open_fixture_lab(parquet_path, cutoff="2022-12-31") as lab:
            lab.configure_factor_warehouse(
                tmp_path / f"wh_{tag}",
                asset_class="cn_cb",
                is_val_max_date="2022-12-31",
                fdr_method="bh",
                fdr_alpha=0.10,
                minimum_effect=0.05,
                desired_power=0.50,
                min_monotonicity=0.50,
                groups=4,
                ic_horizon=1,
                execution="open",
            )
            lab.configure_trial_ledger(
                al.TrialLedgerConfig(
                    tmp_path / f"ledger_{tag}",
                    mode="record",
                    asset_class="cn_cb",
                    is_val_max_date="2022-12-31",
                )
            )
            rep = lab.factor.test_batch(candidates, window=(win_start, win_end))
            ledger = lab.query_factor_ledger()
            return rep, dict(ledger)

    rep_sat, ledger_sat = _run_case("sat", "2022-12-31")
    rep_fri, ledger_fri = _run_case("fri", "2022-12-30")

    assert rep_sat.eval_window == (win_start, "2022-12-30")
    assert rep_sat.eval_window == rep_fri.eval_window
    assert rep_sat.m_cum == 1
    assert rep_fri.m_cum == 1
    assert ledger_sat["m_cum"] == 1
    assert ledger_fri["m_cum"] == 1
    assert ledger_sat["entries"][0]["p_value"] < 0.05

    by_sat = {e.display_name: e for e in rep_sat.entries}
    by_fri = {e.display_name: e for e in rep_fri.entries}
    for name in ("planted_alpha_af110", "regime_ctx_af110"):
        s_rec, f_rec = by_sat[name], by_fri[name]
        assert s_rec.lifecycle == "registered"
        assert s_rec.admission_rejections == []
        assert s_rec.lifecycle == f_rec.lifecycle
        assert s_rec.freshness == f_rec.freshness
        assert s_rec.admission_rejections == f_rec.admission_rejections
        assert s_rec.mean_ic == f_rec.mean_ic
        assert s_rec.hac_t == f_rec.hac_t
        assert s_rec.raw_p_value == f_rec.raw_p_value
        assert s_rec.effective_p_value == f_rec.effective_p_value
        assert s_rec.adjusted_q_value == f_rec.adjusted_q_value
        assert s_rec.monotonicity == f_rec.monotonicity
        assert s_rec.coverage == f_rec.coverage
        assert s_rec.finite_ratio == f_rec.finite_ratio
        assert s_rec.truncation_max_diff == f_rec.truncation_max_diff
        assert s_rec.paper_return_ann == f_rec.paper_return_ann
        assert s_rec.live_return_ann == f_rec.live_return_ann

    # 3. Weekend-only window with zero trading sessions fails cleanly (not LookaheadError)
    with _open_fixture_lab(parquet_path, cutoff="2022-12-31") as lab_empty:
        lab_empty.configure_factor_warehouse(
            tmp_path / "wh_empty", asset_class="cn_cb", is_val_max_date="2022-12-31"
        )
        with pytest.raises((RuntimeError, ValueError)) as exc_info:
            lab_empty.factor.test_batch(candidates[:1], window=("2022-12-31", "2022-12-31"))
        assert not isinstance(exc_info.value, al.LookaheadError)

    # 4. Fail-closed OOS firewall: weekend window[1] > lab.cutoff or > is_val_max_date or > train_end raises LookaheadError
    with _open_fixture_lab(parquet_path, cutoff="2022-12-30") as lab_cut:
        lab_cut.configure_factor_warehouse(
            tmp_path / "wh_cut", asset_class="cn_cb", is_val_max_date="2022-12-31"
        )
        with pytest.raises(al.LookaheadError):
            lab_cut.factor.test_batch(candidates[:1], window=(win_start, "2022-12-31"))

    with _open_fixture_lab(parquet_path, cutoff="2022-12-31") as lab_val:
        lab_val.configure_factor_warehouse(
            tmp_path / "wh_val", asset_class="cn_cb", is_val_max_date="2022-12-30"
        )
        with pytest.raises(al.LookaheadError):
            lab_val.factor.test_batch(candidates[:1], window=(win_start, "2022-12-31"))

    with _open_fixture_lab(parquet_path, cutoff="2022-12-31") as lab_te:
        lab_te.configure_factor_warehouse(
            tmp_path / "wh_te", asset_class="cn_cb", is_val_max_date="2022-12-31"
        )
        with pytest.raises(al.LookaheadError):
            lab_te.factor.test_batch(
                candidates[:1], window=(win_start, "2022-12-31"), train_end="2022-12-30"
            )
