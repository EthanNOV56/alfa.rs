"""Comprehensive regression & mathematical verification suite for opt-portfolio-v1 (AF-020..AF-025).

All fixtures in this test module are explicitly synthetic mathematical/regression fixtures
constructed in temporary directories. Real-market CB U2_q85 parity against `cb_opt_v2.py`
is verified separately against the sibling research repository's cached validation panel.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import alfars as al


def _build_synthetic_lab(
    tmp_path: Path,
    *,
    n_days: int = 60,
    n_assets: int = 20,
    start_date: str = "2024-01-02",
    seed: int = 7,
    mutate_after_day: int | None = None,
    limit_down_cell: tuple[int, int] | None = None,
) -> tuple[al.AlfarsLab, list[str], list[str]]:
    """Build a deterministic synthetic CB-like panel Lab in `tmp_path`."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range(start_date, periods=n_days)
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]
    cal_df = pd.DataFrame({"trade_date": date_strs, "is_open": 1})
    cal_df.to_parquet(tmp_path / "cal.parquet", index=False)

    syms = [f"110{i:03d}.SH" for i in range(n_assets)]
    rng = np.random.default_rng(seed)
    prices = np.full(n_assets, 100.0)
    rows = []
    for t, ds in enumerate(date_strs):
        rets = rng.normal(0.0005, 0.015, size=n_assets)
        if mutate_after_day is not None and t > mutate_after_day:
            # Extreme future perturbation to verify strict causality (zero lookahead)
            rets = np.where(np.arange(n_assets) % 2 == 0, 0.12, -0.11)
        prev = prices.copy()
        prices = prices * (1.0 + rets)
        for i, s in enumerate(syms):
            px_close = float(prices[i])
            px_high = float(max(prev[i], prices[i]) * 1.005)
            px_low = float(min(prev[i], prices[i]) * 0.995)
            px_vwap = float((prev[i] + prices[i]) * 0.5)
            if limit_down_cell is not None and (t, i) == limit_down_cell:
                # One-line -20% CB limit-down lock: high == low == close <= 0.802 * prev_close
                locked_px = float(prev[i] * 0.80)
                px_close = locked_px
                px_high = locked_px
                px_low = locked_px
                px_vwap = locked_px
                prices[i] = locked_px
            rows.append(
                {
                    "ts_code": s,
                    "trade_date": ds,
                    "open": float(prev[i]),
                    "high": px_high,
                    "low": px_low,
                    "close": px_close,
                    "vwap": px_vwap,
                    "pre_close": float(prev[i]),
                    "volume": float(10_000 + i * 500),
                    "amount": float(1_000_000.0 + i * 50_000.0),
                    "adv20": float(500.0 + i * 100.0),
                    "ind_code": float(i % 4),
                    "style_size": float((i - (n_assets - 1) / 2.0) / 5.0),
                    "style_mom": float(rets[i] * 10.0),
                    "in_u": float(1.0 if i < int(n_assets * 0.8) else 0.0),
                }
            )
    pd.DataFrame(rows).to_parquet(tmp_path / "panel.parquet", index=False)

    cfg_toml = f"""
version = 1
[env]
scope = "research"
[instrument]
symbols = {syms!r}
[data]
calendar_source = "cal_src"
[data.routes]
"1d" = "cb_ds"
[[data.sources]]
name = "cal_src"
kind = "parquet"
transport = "FileScan"
[data.sources.params]
root = "{tmp_path / 'cal.parquet'}"
layout = "calendar_file"
[[data.sources]]
name = "cb_src"
kind = "parquet"
transport = "FileScan"
[data.sources.params]
root = "{tmp_path / 'panel.parquet'}"
layout = "1d_panel"
allow_custom_fields = "true"
[data.sources.rename]
ts_code = "symbol"
trade_date = "trade_date"
open = "open"
high = "high"
low = "low"
close = "close"
vwap = "vwap"
pre_close = "prev_close"
volume = "volume"
amount = "amount"
adv20 = "adv20"
ind_code = "ind_code"
style_size = "style_size"
style_mom = "style_mom"
in_u = "in_u"
[[data.datasets]]
name = "cb_ds"
source = "cb_src"
frequency = "1d"
partition_keys = []
"""
    cfg_path = tmp_path / "lab.toml"
    cfg_path.write_text(cfg_toml)
    lab = al.AlfarsLab.from_config(cfg_path)
    lab.set_cutoff("2025-01-01")
    lab.set_data_range(date_strs[0], date_strs[-1])
    return lab, date_strs, syms


# ---------------------------------------------------------------------------
# AF-020: Explicit all-zero target row liquidates to 100% cash
# ---------------------------------------------------------------------------


def test_af020_all_zero_target_liquidates_daily_and_sparse(tmp_path: Path):
    lab, date_strs, syms = _build_synthetic_lab(tmp_path, n_days=40, n_assets=10)
    W = np.zeros((len(date_strs), len(syms)), dtype=np.float64)
    W[5:15, :5] = 0.2
    # rows 15..25 are all-zero target weight rows -> must liquidate to 100% cash
    W[25:35, 5:10] = 0.2

    r2 = lab.backtest(
        W,
        dates=date_strs,
        codes=syms,
        tier="t2",
        execution="close",
        allow_cash=True,
        buy_fee=0.0,
        sell_fee=0.0,
        buy_slippage=0.0,
        sell_slippage=0.0,
        tradable=False,
    )
    rets = np.asarray(r2["returns"])
    to = np.asarray(r2["turnover"])
    assert to[15] > 0.9, f"Expected full liquidation turnover at t=15, got {to[15]}"
    assert np.allclose(rets[16:25], 0.0, atol=1e-12), (
        f"AF-020 regression: non-zero return during 100% cash window: {rets[16:25]}"
    )


def test_af020_all_zero_respects_limit_down_lock(tmp_path: Path):
    # Asset 0 hits one-line -20% limit-down on t=15 (the cash-exit day)
    lab, date_strs, syms = _build_synthetic_lab(
        tmp_path, n_days=30, n_assets=10, limit_down_cell=(15, 0)
    )
    W = np.zeros((len(date_strs), len(syms)), dtype=np.float64)
    W[5:15, :5] = 0.2

    r2 = lab.backtest(
        W,
        dates=date_strs,
        codes=syms,
        tier="t2",
        execution="vwap",
        allow_cash=True,
        buy_fee=0.0,
        sell_fee=0.0,
        buy_slippage=0.0,
        sell_slippage=0.0,
        tradable=True,
        limit_rule="cn_cb_pit",
    )
    rets = np.asarray(r2["returns"])
    to = np.asarray(r2["turnover"])
    # On t=15, assets 1..4 liquidate (~0.8 turnover), while asset 0 is limit-down locked!
    assert 0.5 < to[15] < 0.95, f"Expected partial liquidation respecting lock at t=15, got {to[15]}"
    # On t=16, asset 0 unlocks and liquidates, so by t=17..29 portfolio is 100% cash
    assert to[16] > 0.1, f"Expected locked asset 0 to liquidate at t=16, got {to[16]}"
    assert np.allclose(rets[17:], 0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# AF-021: OptimizeConfig date parsing, relaxed validation, daily_styles error
# ---------------------------------------------------------------------------


def test_af021_optimize_config_dates_and_relaxed_validation():
    fps = []
    for d_arg in (
        dt.date(2023, 4, 10),
        "2023-04-10",
        20230410,
        dt.datetime(2023, 4, 10, 0, 0, tzinfo=dt.UTC),
    ):
        cfg = al.OptimizeConfig(
            "a" * 64,
            d_arg,
            None,
            "hs300",
            "stock_1d",
            al.ChinaStyleExposureSet([]),
            al.LedoitWolfDeclaration(60, 20),
            al.NeutralObjectiveDeclaration(1.0, 1.0, 0.5),
            al.ClarabelSolverDeclaration(1e-8, 500),
            al.NeutralConstraintDeclaration(0.05, False, False),
            256 * 1024 * 1024,
        )
        fps.append(cfg.request_fingerprint)
        spec = cfg.to_spec()
        assert spec.id.startswith("opt-")
    assert len(set(fps)) == 1


def test_af021_daily_styles_actionable_error_on_field_universe(tmp_path: Path):
    lab, date_strs, _ = _build_synthetic_lab(tmp_path, n_days=20, n_assets=8)
    u_cb = lab.universe.from_field("u_cb", "in_u")
    with pytest.raises(ValueError, match="dynamic field universe"):
        lab.opt.daily_styles(u_cb, date_strs[5])
    with pytest.raises(ValueError, match="dynamic field universe"):
        lab.opt.pure_style_portfolios(u_cb, date_strs[5])


# ---------------------------------------------------------------------------
# AF-022: Native Rust KKT optimizer + causality
# ---------------------------------------------------------------------------


def test_af022_solve_kkt_invariants_and_deadzone():
    rng = np.random.default_rng(123)
    n = 50
    alpha = rng.normal(0.0, 1.0, size=n)
    h_prev = rng.dirichlet(np.ones(n))
    lb = np.zeros(n)
    ub = np.full(n, 0.06)
    gids = np.arange(n, dtype=np.int64) % 5

    # Huge L1 turnover penalty keeps portfolio frozen at h_prev
    opt_ns = al.AlfarsLab.from_env().opt
    w_frozen = opt_ns.solve_kkt(
        alpha, h_prev, lb, np.maximum(ub, h_prev), gamma=10.0, turnover_l1=1e4, target_sum=1.0
    )
    assert np.allclose(w_frozen, h_prev, atol=1e-10)

    # Group cap + hard 1-way turnover cap + dust cleanup
    w = opt_ns.solve_kkt(
        alpha,
        h_prev,
        lb,
        ub,
        gamma=10.0,
        turnover_l1=0.25,
        group_ids=gids,
        max_group_weight=0.25,
        max_turnover_1way=0.15,
        min_pos_weight=0.005,
        target_sum=1.0,
    )
    assert abs(float(w.sum()) - 1.0) < 1e-8
    assert np.all(w >= -1e-10) and np.all(w <= ub + 1e-10)
    to_1way = 0.5 * float(np.sum(np.abs(w - h_prev)))
    assert to_1way <= 0.15 + 1e-3
    for g in range(5):
        assert float(w[gids == g].sum()) <= 0.25 + 1e-2


def test_af022_kkt_physical_future_truncation_causality(tmp_path: Path):
    k = 30
    lab_a, dates_a, _ = _build_synthetic_lab(tmp_path / "a", n_days=50, n_assets=15, seed=11)
    lab_b, dates_b, _ = _build_synthetic_lab(
        tmp_path / "b", n_days=50, n_assets=15, seed=11, mutate_after_day=k
    )
    assert dates_a == dates_b
    sig_a = lab_a.factor.eval("cs_zscore(ts_mean(close, 5) / close - 1.0)")
    sig_b = lab_b.factor.eval("cs_zscore(ts_mean(close, 5) / close - 1.0)")

    spec = al.BookSpec(
        solver="kkt",
        mask="in_u",
        alpha_transform="zscore_clip",
        gamma=10.0,
        turnover_l1=0.45,
        max_weight=0.15,
        group="ind_code",
        max_group_weight=0.40,
        max_turnover_1way=0.15,
        ramp_daily_deploy=0.25,
    )
    wa = lab_a.opt.optimize(sig_a, spec=spec).values
    wb = lab_b.opt.optimize(sig_b, spec=spec).values
    # Strictly causal: rows <= k+1 depend only on data <= k, so bit-identical (atol=0.0)!
    assert np.array_equal(wa[: k + 2], wb[: k + 2])


# ---------------------------------------------------------------------------
# AF-023: Decoupled Clarabel Convex QP + KKT equivalence + Ledoit-Wolf causality
# ---------------------------------------------------------------------------


def test_af023_kkt_qp_equivalence_and_market_neutral(tmp_path: Path):
    lab, _date_strs, _syms = _build_synthetic_lab(tmp_path, n_days=55, n_assets=20, seed=19)
    sig = lab.factor.eval("cs_zscore(ts_mean(close, 5) / close - 1.0)")

    res_kkt = lab.opt.optimize(
        sig,
        solver="kkt",
        mode="long_only",
        mask="in_u",
        alpha_transform="zscore_clip",
        gamma=10.0,
        turnover_l1=0.45,
        max_weight=0.15,
        ramp_daily_deploy=1.0,
    )
    res_qp = lab.opt.optimize(
        sig,
        solver="qp",
        mode="long_only",
        mask="in_u",
        covariance="none",
        alpha_transform="zscore_clip",
        regularization_l2=10.0,
        turnover_l1=0.45,
        turnover_l2=0.0,
        max_weight=0.15,
        ramp_daily_deploy=1.0,
    )
    max_diff = float(np.max(np.abs(res_kkt.values - res_qp.values)))
    assert max_diff <= 1e-5, f"KKT vs QP mismatch: {max_diff}"

    # Market-neutral QP with Ledoit-Wolf covariance, group neutrality, and asset-agnostic styles
    f_style = lab.factor.eval("style_size")
    res_mn = lab.opt.optimize(
        sig,
        solver="qp",
        mode="market_neutral",
        mask="in_u",
        covariance="ledoit_wolf",
        cov_lookback=20,
        cov_min_obs=15,
        risk_aversion=2.0,
        regularization_l2=1e-3,
        turnover_l1=0.002,
        max_weight=0.15,
        gross_limit=2.0,
        group="ind_code",
        group_neutral=True,
        styles=[f_style, "style_mom"],
        style_bounds=0.05,
    )
    # Initial warmup_cov days cleanly produce 0 weights; post-warmup days solve accurately
    assert res_mn.diagnostics["solver_status"][2] == "warmup_cov"
    assert res_mn.diagnostics["solver_status"][-1] in ("solved", "almost_solved")
    w_last = res_mn.values[-1]
    assert abs(float(w_last.sum())) < 1e-4
    assert float(np.sum(np.abs(w_last))) <= 2.0 + 1e-4
    # Group neutrality check aligned by OptResult.symbols order
    gids = np.array([int(s[3:6]) % 4 for s in res_mn.symbols])
    for g in range(4):
        assert abs(float(w_last[gids == g].sum())) < 1e-4


def test_af023_qp_ledoit_wolf_causality_and_lookahead_guard(tmp_path: Path):
    k = 32
    lab_a, dates_a, _ = _build_synthetic_lab(tmp_path / "a", n_days=45, n_assets=14, seed=23)
    lab_b, _, _ = _build_synthetic_lab(
        tmp_path / "b", n_days=45, n_assets=14, seed=23, mutate_after_day=k
    )
    sig_a = lab_a.factor.eval("cs_zscore(ts_mean(close, 5) / close - 1.0)")
    sig_b = lab_b.factor.eval("cs_zscore(ts_mean(close, 5) / close - 1.0)")

    spec = al.BookSpec(
        solver="qp",
        mode="long_only",
        mask="in_u",
        covariance="ledoit_wolf",
        cov_lookback=15,
        cov_min_obs=10,
        risk_aversion=1.5,
        regularization_l2=1.0,
        turnover_l1=0.01,
        max_weight=0.20,
    )
    wa = lab_a.opt.optimize(sig_a, spec=spec).values
    wb = lab_b.opt.optimize(sig_b, spec=spec).values
    assert np.allclose(wa[: k + 2], wb[: k + 2], atol=1e-12)

    # Strict cutoff LookaheadError
    with pytest.raises(al.LookaheadError):
        lab_a.opt.optimize(sig_a, spec=spec, cutoff=dates_a[10])


# ---------------------------------------------------------------------------
# AF-024 & AF-025: Explicit NAV compounding, lot_size, sqrt_impact, BookSpec/OptResult
# ---------------------------------------------------------------------------


def test_af024_nav_compounding_exact_100_200_400(tmp_path: Path):
    dates = pd.bdate_range("2024-01-02", periods=5)
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]
    pd.DataFrame({"trade_date": date_strs, "is_open": 1}).to_parquet(
        tmp_path / "cal.parquet", index=False
    )
    px_path = [100.0, 100.0, 200.0, 400.0, 400.0]
    rows = []
    for t, ds in enumerate(date_strs):
        prev = px_path[max(t - 1, 0)]
        px = px_path[t]
        rows.append(
            {
                "ts_code": "110001.SH",
                "trade_date": ds,
                "open": px,
                "high": px,
                "low": px,
                "close": px,
                "vwap": px,
                "pre_close": prev,
                "volume": 10000.0,
                "amount": 1000000.0,
            }
        )
    pd.DataFrame(rows).to_parquet(tmp_path / "panel.parquet", index=False)
    cfg = f"""
version = 1
[env]
scope = "research"
[instrument]
symbols = ["110001.SH"]
[data]
calendar_source = "cal_src"
[data.routes]
"1d" = "cb_ds"
[[data.sources]]
name = "cal_src"
kind = "parquet"
transport = "FileScan"
[data.sources.params]
root = "{tmp_path / 'cal.parquet'}"
layout = "calendar_file"
[[data.sources]]
name = "cb_src"
kind = "parquet"
transport = "FileScan"
[data.sources.params]
root = "{tmp_path / 'panel.parquet'}"
layout = "1d_panel"
[data.sources.rename]
ts_code = "symbol"
trade_date = "trade_date"
open = "open"
high = "high"
low = "low"
close = "close"
vwap = "vwap"
pre_close = "prev_close"
volume = "volume"
amount = "amount"
[[data.datasets]]
name = "cb_ds"
source = "cb_src"
frequency = "1d"
partition_keys = []
"""
    (tmp_path / "lab.toml").write_text(cfg)
    lab = al.AlfarsLab.from_config(tmp_path / "lab.toml")
    lab.set_cutoff("2025-01-01")
    lab.set_data_range(date_strs[0], date_strs[-1])

    W = np.ones((5, 1), dtype=np.float64)
    W[0, 0] = 0.0
    res = lab.backtest(
        W,
        dates=date_strs,
        codes=["110001.SH"],
        sizing="nav",
        execution="vwap",
        buy_fee=0.0,
        sell_fee=0.0,
        buy_slippage=0.0,
        sell_slippage=0.0,
        tradable=False,
    )
    assert np.allclose(res["nav"], [1.0, 1.0, 2.0, 4.0, 4.0], atol=1e-12)
    assert np.allclose(res["turnover"], [0.0, 1.0, 0.0, 0.0, 0.0], atol=1e-12)


def test_af024_af025_closed_loop_interop_lot_size_sqrt_impact_and_docstrings(tmp_path: Path):
    # AF-025: non-empty docstrings on all opt classes
    for name in (
        "OptimizeConfig",
        "OptRun",
        "BookSpec",
        "OptResult",
        "NeutralConstraintDeclaration",
        "NeutralObjectiveDeclaration",
        "ChinaStyleExposureDimension",
        "ChinaStyleExposureSet",
        "ExposurePreprocessDeclaration",
        "LedoitWolfDeclaration",
        "ClarabelSolverDeclaration",
        "DailyStyleDeclaration",
        "DailyStyleReport",
        "PureStylePortfolioReport",
    ):
        cls = getattr(al, name)
        assert cls.__doc__ and len(cls.__doc__.strip()) > 10, f"Missing docstring on {name}"

    lab, date_strs, syms = _build_synthetic_lab(tmp_path, n_days=45, n_assets=16, seed=31)
    sig = lab.factor.eval("cs_zscore(ts_mean(close, 5) / close - 1.0)")
    spec = al.BookSpec(
        solver="kkt",
        mask="in_u",
        alpha_transform="zscore_clip",
        gamma=10.0,
        turnover_l1=0.45,
        max_weight=0.15,
        max_turnover_1way=0.15,
        ramp_daily_deploy=0.25,
    )

    # OptResult surface + Polars/Pandas exports + windowed OptResult backtest interop
    opt_res = lab.opt.optimize(sig, spec=spec, window=(date_strs[10], date_strs[-1]))
    n_win = len(date_strs) - 10
    assert opt_res.values.shape == (n_win, len(syms))
    df_pl = opt_res.to_polars()
    df_pd = opt_res.to_pandas()
    assert df_pl.shape == (n_win * len(syms), 3)
    assert df_pd.shape == (n_win * len(syms), 3)
    assert opt_res.to_polars(non_zero_only=True).shape[0] < df_pl.shape[0]
    assert len(opt_res.fingerprint) == 64
    bt_from_res = lab.backtest(opt_res, buy_fee=1e-4, sell_fee=1e-4)
    assert len(bt_from_res["nav"]) == n_win
    # Because OptResult is pre_lagged, row 0 enters immediately instead of skipping warmup
    assert bt_from_res["turnover"][0] > 0.0

    # Closed-loop object-driven dispatch: lab.backtest(sig, optimizer=spec) == lab.opt.backtest(sig, spec=spec)
    bt_closed = lab.backtest(
        sig,
        optimizer=spec,
        buy_fee=1e-4,
        sell_fee=1e-4,
        buy_slippage=9e-4,
        sell_slippage=9e-4,
    )
    bt_opt = lab.opt.backtest(
        sig,
        spec=spec,
        buy_fee=1e-4,
        sell_fee=1e-4,
        buy_slippage=9e-4,
        sell_slippage=9e-4,
    )
    assert np.allclose(bt_closed["returns"], bt_opt["returns"], atol=1e-12)
    assert "opt_diagnostics" in bt_closed and "opt_summary" in bt_closed

    # StratPreview interop in lab.opt.backtest (AF-021)
    sig2 = lab.factor.eval("cs_zscore(ts_mean(close, 3) / close - 1.0)")
    sp = lab.strat.preview([sig, sig2], weights=[0.6, 0.4])
    bt_sp = lab.opt.backtest(sp, spec=spec)
    assert len(bt_sp["returns"]) == len(date_strs)

    # lot_size + sqrt_impact monotonicity check (higher impact_bps -> lower NAV)
    bt_low_imp = lab.backtest(
        sig,
        optimizer=spec,
        booksize=2e7,
        lot_size=10,
        slippage_model="sqrt_impact",
        impact_bps=5.0,
        adv_floor=1e6,
        adv_field="amount",
    )
    bt_high_imp = lab.backtest(
        sig,
        optimizer=spec,
        booksize=2e7,
        lot_size=10,
        slippage_model="sqrt_impact",
        impact_bps=50.0,
        adv_floor=1e6,
        adv_field="amount",
    )
    assert bt_high_imp["nav"][-1] < bt_low_imp["nav"][-1]
