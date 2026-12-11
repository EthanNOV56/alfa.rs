"""Offline unit and surface tests for L2 `alfars-diag` Python bindings (ADR-016 Stage 3).

All fixtures in this module are 100% synthetic in-memory contract fixtures with zero private
lake reads, zero network calls, and zero optional third-party ML/solver/stats dependencies
(`scipy`, `statsmodels`, `sklearn`, `cvxpy`, `clarabel`, `lightgbm`).
"""

from __future__ import annotations

import importlib
import math
import sys
from collections.abc import Mapping
from datetime import date, timedelta
from typing import Any

import numpy as np
import pytest

import alfars as al


def _synthetic_dates(n: int, start: date = date(2024, 1, 2)) -> list[str]:
    out: list[str] = []
    cur = start
    while len(out) < n:
        if cur.weekday() < 5:
            out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def _make_backtest_result(
    dates: list[str],
    returns: np.ndarray,
    *,
    name: str = "strat",
    turnover: np.ndarray | None = None,
    cash_ratio: np.ndarray | None = None,
    n_holdings: np.ndarray | None = None,
) -> al.BacktestResult:
    rets = np.asarray(returns, dtype=np.float64)
    nav = np.cumprod(1.0 + rets)
    pnl = np.empty_like(rets)
    pnl[0] = nav[0] - 1.0
    if rets.size > 1:
        pnl[1:] = nav[1:] - nav[:-1]
    to = np.full(rets.size, 0.10, dtype=np.float64) if turnover is None else np.asarray(turnover, dtype=np.float64)
    data: dict[str, Any] = {
        "dates": list(dates),
        "returns": rets.tolist(),
        "nav": nav.tolist(),
        "pnl": pnl.tolist(),
        "turnover": to.tolist(),
    }
    if cash_ratio is not None:
        data["cash_ratio"] = np.asarray(cash_ratio, dtype=np.float64).tolist()
    if n_holdings is not None:
        data["n_holdings"] = np.asarray(n_holdings, dtype=np.float64).tolist()
    return al.BacktestResult(data, name=name)


class _CustomDateMapping(Mapping[Any, float]):
    """Minimal non-dict `collections.abc.Mapping` to test duck-typed `rf` mapping alignment."""

    def __init__(self, inner: dict[Any, float]) -> None:
        self._inner = inner

    def __getitem__(self, key: Any) -> float:
        return self._inner[key]

    def __iter__(self):
        return iter(self._inner)

    def __len__(self) -> int:
        return len(self._inner)


# ---------------------------------------------------------------------------
# 1. Stateless `alfars.evaluate_rank_ic`
# ---------------------------------------------------------------------------


def test_evaluate_rank_ic_2d_1d_signed_zero_nan_masks_and_oos_split() -> None:
    """Verify 2D/1D inputs, `-0.0` tie invariance, NaN masks, rank autocorr, and IS/OOS splits."""
    # 1. `-0.0` vs `+0.0` tie invariance on a 1D single cross-section.
    f_neg = np.array([-1.0, -0.0, 0.0, 1.0, 2.0], dtype=np.float64)
    f_pos = np.array([-1.0, 0.0, 0.0, 1.0, 2.0], dtype=np.float64)
    fwd_1d = np.array([-0.02, -0.005, 0.005, 0.01, 0.03], dtype=np.float64)
    r_neg = al.evaluate_rank_ic(f_neg, fwd_1d)
    r_pos = al.evaluate_rank_ic(f_pos, fwd_1d)

    expected_keys = {
        "daily_ic",
        "mean_ic",
        "std_ic",
        "icir",
        "ann_icir",
        "t_stat",
        "t_stat_hac",
        "hac_se",
        "hac_p_value",
        "hac_failure",
        "scored_days",
        "pos_rate",
        "rank_autocorr_lag1",
    }
    assert set(r_neg.keys()) == expected_keys
    assert r_neg["scored_days"] == 1
    assert r_neg["daily_ic"].shape == (1,)
    assert r_neg["mean_ic"] == r_pos["mean_ic"]
    assert r_neg["hac_failure"] == "InsufficientObservations"
    assert math.isnan(r_neg["std_ic"]) and math.isnan(r_neg["rank_autocorr_lag1"])

    # 2. Exact closed-form 14-point rational Bartlett HAC check via constructed +/-1 Rank ICs.
    # Series: [1, 1, -1, 1, 1, 1, -1, 1, 1, 1, 1, -1, 1, -1]
    signs = [1, 1, -1, 1, 1, 1, -1, 1, 1, 1, 1, -1, 1, -1]
    base_x = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    fac_2d = np.tile(base_x, (len(signs), 1))
    ret_2d = np.array([s * base_x * 0.01 for s in signs], dtype=np.float64)
    res_hac = al.evaluate_rank_ic(fac_2d, ret_2d, lag=1, horizon=5)
    assert res_hac["scored_days"] == 14
    assert res_hac["hac_failure"] is None
    assert res_hac["mean_ic"] == pytest.approx(3.0 / 7.0, abs=1e-14)
    assert res_hac["hac_se"] == pytest.approx(math.sqrt(94.0) / 49.0, abs=1e-14)
    assert res_hac["t_stat_hac"] == pytest.approx(21.0 / math.sqrt(94.0), abs=1e-13)
    assert res_hac["hac_p_value"] == pytest.approx(0.030_312_362_447_326_924, abs=1e-13)
    assert res_hac["pos_rate"] == pytest.approx(10.0 / 14.0, abs=1e-14)
    # Constant factor across days -> lag-1 rank autocorrelation == 1.0
    assert res_hac["rank_autocorr_lag1"] == pytest.approx(1.0, abs=1e-14)

    # 3. NaN masks + nested Python list input + IS/OOS split with dates.
    dates = _synthetic_dates(6)
    f_list = [
        [1.0, 2.0, 3.0, float("nan")],
        [float("nan"), float("nan"), 1.0, 2.0],
        [float("nan"), float("nan"), float("nan"), 1.0],  # < 2 finite pairs -> NaN daily_ic
        [4.0, 3.0, 2.0, 1.0],
        [1.0, 3.0, 2.0, 4.0],
        [1.0, 2.0, 3.0, 4.0],
    ]
    r_list = [
        [0.01, 0.02, 0.03, 0.04],
        [0.01, 0.02, 0.03, 0.04],
        [0.01, 0.02, 0.03, 0.04],
        [0.01, 0.02, 0.03, 0.04],
        [0.01, 0.03, 0.02, 0.04],
        [0.01, 0.02, 0.03, 0.04],
    ]
    res_oos = al.evaluate_rank_ic(f_list, r_list, lag=1, horizon=2, oos_start=dates[3], dates=dates)
    assert res_oos["scored_days"] == 5
    assert math.isnan(res_oos["daily_ic"][2])
    assert res_oos["is_summary"]["days"] == 2
    assert res_oos["oos_summary"]["days"] == 3
    assert res_oos["is_summary"]["mean_rank_ic"] == pytest.approx(1.0, abs=1e-14)

    # 4. Constant IC series -> asymptotic HAC fails closed with ZeroStandardError.
    const_fac = np.tile(base_x, (5, 1))
    const_ret = np.tile(base_x * 0.01, (5, 1))
    res_zero_se = al.evaluate_rank_ic(const_fac, const_ret, lag=1)
    assert res_zero_se["hac_failure"] == "ZeroStandardError"
    assert math.isnan(res_zero_se["hac_se"]) and math.isnan(res_zero_se["t_stat_hac"])


def test_evaluate_rank_ic_fail_closed_validation() -> None:
    """Reject bad shapes, negative lag, non-positive horizon, missing dates for oos_start."""
    f = np.arange(12, dtype=np.float64).reshape(3, 4)
    r = np.arange(12, dtype=np.float64).reshape(3, 4)

    with pytest.raises(ValueError, match="lag"):
        al.evaluate_rank_ic(f, r, lag=-1)
    with pytest.raises(ValueError, match="horizon"):
        al.evaluate_rank_ic(f, r, horizon=0)
    with pytest.raises(ValueError, match="does not match"):
        al.evaluate_rank_ic(f, np.ones((3, 5)))
    with pytest.raises(ValueError, match="does not match"):
        al.evaluate_rank_ic(f[0], r)
    with pytest.raises(ValueError, match="N >= 2"):
        al.evaluate_rank_ic([[1.0], [2.0]], [[0.1], [0.2]])
    with pytest.raises(ValueError, match="T >= 1"):
        al.evaluate_rank_ic(np.empty((0, 3)), np.empty((0, 3)))
    with pytest.raises(ValueError, match="1D or 2D"):
        al.evaluate_rank_ic(np.ones((2, 2, 2)), np.ones((2, 2, 2)))
    with pytest.raises(ValueError, match="oos_start requires dates"):
        al.evaluate_rank_ic(f, r, oos_start="2024-01-03")
    with pytest.raises(ValueError, match="dates length"):
        al.evaluate_rank_ic(f, r, dates=["2024-01-02", "2024-01-03"])


# ---------------------------------------------------------------------------
# 2. Stateless `alfars.evaluate_multiple_testing`
# ---------------------------------------------------------------------------


def test_evaluate_multiple_testing_fdr_dsr_pbo_and_combined() -> None:
    """Exercise BH/BY FDR, DSR, CSCV-PBO, and combined invocation."""
    # 1. BH & BY FDR with NaN/Inf preservation and domination p <= q_bh <= q_by <= 1.
    pvals = [0.001, float("nan"), 0.04, 0.03, 0.5, float("inf")]
    bh = al.evaluate_multiple_testing(pvalues=pvals, method="bh")
    by = al.evaluate_multiple_testing(pvalues=pvals, method="by")
    assert bh["fdr_method"] == "bh" and by["fdr_method"] == "by"
    q_bh = bh["qvalues"]
    q_by = by["qvalues"]
    assert q_bh.dtype == np.float64 and q_bh.shape == (6,)
    assert math.isnan(q_bh[1]) and math.isnan(q_bh[5])
    assert math.isnan(q_by[1]) and math.isnan(q_by[5])
    assert q_bh[0] == pytest.approx(0.004, abs=1e-14)
    assert q_bh[2] == pytest.approx(0.04 * 4.0 / 3.0, abs=1e-14)
    assert q_bh[3] == pytest.approx(0.04 * 4.0 / 3.0, abs=1e-14)
    assert q_bh[4] == pytest.approx(0.5, abs=1e-14)
    for idx in (0, 2, 3, 4):
        assert pvals[idx] <= q_bh[idx] <= q_by[idx] <= 1.0

    # 2. DSR monotonicity in n_trials & non-normal skewness sensitivity.
    rng = np.random.default_rng(20261216)
    rets = rng.normal(0.0012, 0.01, size=120)
    dsr_1 = al.evaluate_multiple_testing(returns=rets, n_trials=1, periods_per_year=252.0)["dsr"]
    dsr_20 = al.evaluate_multiple_testing(returns=rets, n_trials=20, sr_trials_std_ann=0.8)["dsr"]
    assert dsr_1["n_obs"] == 120 and dsr_1["n_trials"] == 1
    assert dsr_1["sr_benchmark_ann"] == pytest.approx(0.0, abs=1e-15)
    assert dsr_20["sr_benchmark_ann"] > 0.0
    assert 0.0 <= dsr_20["dsr"] < dsr_1["dsr"] <= 1.0

    # 3. CSCV-PBO: dominant genuine alpha strategy yields PBO == 0.0; deterministic across seed.
    t_len = 64
    strat_rets = np.column_stack(
        [
            rng.normal(0.004, 0.005, size=t_len),  # strong alpha
            rng.normal(-0.001, 0.012, size=t_len),
            rng.normal(0.0, 0.012, size=t_len),
            rng.normal(-0.002, 0.012, size=t_len),
        ]
    )
    pbo_a = al.evaluate_multiple_testing(
        strategy_returns=strat_rets, n_subperiods=8, max_combos=200, seed=7
    )["pbo"]
    pbo_b = al.evaluate_multiple_testing(
        strategy_returns=strat_rets, n_subperiods=8, max_combos=200, seed=7
    )["pbo"]
    assert pbo_a == pbo_b
    assert pbo_a["n_combos"] == 70  # C(8, 4)
    assert pbo_a["n_subperiods"] == 8
    assert pbo_a["n_strategies"] == 4
    assert pbo_a["pbo"] == 0.0

    # 4. Combined invocation returns all three sections in one dict.
    comb = al.evaluate_multiple_testing(
        pvalues=[0.01, 0.20],
        method="by",
        returns=rets,
        n_trials=5,
        strategy_returns=strat_rets,
        n_subperiods=4,
        max_combos=50,
        seed=3,
    )
    assert {"fdr_method", "qvalues", "dsr", "pbo"} == set(comb.keys())


def test_evaluate_multiple_testing_fail_closed_validation() -> None:
    """Reject missing inputs and invalid FDR, DSR, or CSCV-PBO parameters."""
    mat = np.zeros((32, 3), dtype=np.float64)
    with pytest.raises(ValueError, match="at least one"):
        al.evaluate_multiple_testing()
    with pytest.raises(ValueError, match="method"):
        al.evaluate_multiple_testing(pvalues=[0.05], method="holm")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
        al.evaluate_multiple_testing(pvalues=[-0.01, 0.5])
    with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
        al.evaluate_multiple_testing(pvalues=[0.2, 1.05])
    with pytest.raises(ValueError, match="n_trials"):
        al.evaluate_multiple_testing(returns=[0.01, 0.02, -0.01], n_trials=0)
    with pytest.raises(ValueError, match="sr_trials_std_ann"):
        al.evaluate_multiple_testing(returns=[0.01, 0.02, -0.01], sr_trials_std_ann=-0.1)
    with pytest.raises(ValueError, match="periods_per_year"):
        al.evaluate_multiple_testing(returns=[0.01, 0.02, -0.01], periods_per_year=0.0)
    with pytest.raises(ValueError, match="periods_per_year"):
        al.evaluate_multiple_testing(returns=[0.01, 0.02, -0.01], periods_per_year=float("nan"))
    with pytest.raises(ValueError, match="n_subperiods"):
        al.evaluate_multiple_testing(strategy_returns=mat, n_subperiods=3)
    with pytest.raises(ValueError, match="n_subperiods"):
        al.evaluate_multiple_testing(strategy_returns=mat, n_subperiods=0)
    with pytest.raises(ValueError, match="max_combos"):
        al.evaluate_multiple_testing(strategy_returns=mat, n_subperiods=4, max_combos=0)
    with pytest.raises(ValueError, match="seed"):
        al.evaluate_multiple_testing(strategy_returns=mat, n_subperiods=4, seed=-1)
    with pytest.raises(ValueError, match="N >= 2"):
        al.evaluate_multiple_testing(strategy_returns=np.zeros((16, 1)), n_subperiods=4)
    with pytest.raises(ValueError, match="2 \\* n_subperiods"):
        al.evaluate_multiple_testing(strategy_returns=np.zeros((10, 3)), n_subperiods=8)


# ---------------------------------------------------------------------------
# 3. Repaired Diagnostic Python Classes, `rf` Mapping Alignment, `__repr__` & Docs
# ---------------------------------------------------------------------------


def test_repaired_diag_config_validation_repr_and_docs() -> None:
    """DiagConfig validates inference_lag in 1..=2520 (ValueError on <=0) and exposes __repr__/doc."""
    fr = al.FactorRunConfig("1", "x = close; x", "CN")
    bt = al.FactorBacktestConfig(
        factor_run=fr,
        bins=2,
        booksize=1_000_000.0,
        capacity_booksize=1_000_000.0,
        folds=[(("2024-06-03", "2024-06-04"), ("2024-06-07", "2024-06-11"))],
        final_holdout=("2024-06-14", "2024-06-17"),
        max_task_allocation_bytes=1_000_000,
    )
    cfg = al.DiagConfig(fr, bt, inference_lag=5)
    assert cfg.inference_lag == 5
    assert "DiagConfig(" in repr(cfg) and "inference_lag=5" in repr(cfg)
    assert al.DiagConfig.__doc__ and al.DiagConfig.to_spec.__doc__

    for bad_lag in (-5, 0, 2521):
        with pytest.raises(ValueError, match="inference_lag"):
            al.DiagConfig(fr, bt, inference_lag=bad_lag)


def test_repaired_backtest_result_periodic_w_rf_mapping_and_validation() -> None:
    """Verify periodic_table('W'), date-aligned `rf` Mapping fix, and fail-closed validation."""
    rng = np.random.default_rng(20261217)
    dates = _synthetic_dates(65)
    rets = rng.normal(0.0008, 0.011, size=len(dates))
    bm_rets = rng.normal(0.0003, 0.010, size=len(dates))
    bt = _make_backtest_result(
        dates,
        rets,
        name="alpha",
        cash_ratio=np.linspace(0.05, 0.25, len(dates)),
        n_holdings=np.full(len(dates), 20.0),
    )
    bm = _make_backtest_result(dates, bm_rets, name="bench")

    # 1. periodic_table accepts "M", "W", "Y" and rejects "Q" + invalid periods_per_year.
    pt_w = bt.periodic_table("W", benchmark=bm)
    assert len(pt_w) >= 10 and "period" in pt_w.columns
    assert all("-W" in str(p) for p in pt_w["period"])
    with pytest.raises(ValueError, match="periodic_table freq"):
        bt.periodic_table("Q")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="periods_per_year"):
        bt.periodic_table("M", periods_per_year=0.0)
    with pytest.raises(ValueError, match="periods_per_year"):
        bt.periodic_table("M", periods_per_year=float("nan"))

    # 2. `rf` dict and custom Mapping align values by canonical date key (not dict keys!).
    rf_ann = 0.03
    rf_daily = rf_ann / 252.0
    rf_dict_str = {d: rf_daily for d in reversed(dates)}  # shuffled order to prove key alignment
    rf_dict_int = {int(d.replace("-", "")): rf_daily for d in dates}
    rf_custom = _CustomDateMapping({date.fromisoformat(d): rf_daily for d in dates})

    ts_scalar = bt.tearsheet(benchmark=bm, rf=rf_ann, rolling_window=20)
    ts_dict_str = bt.tearsheet(benchmark=bm, rf=rf_dict_str, rolling_window=20)
    ts_dict_int = bt.tearsheet(benchmark=bm, rf=rf_dict_int, rolling_window=20)
    ts_custom = bt.tearsheet(benchmark=bm, rf=rf_custom, rolling_window=20)

    for key in ("sortino", "ex_best_n_sharpe", "beta", "jensen_alpha_ann", "rolling_sharpe_median"):
        assert ts_dict_str[key] == pytest.approx(ts_scalar[key], abs=1e-12)
        assert ts_dict_int[key] == pytest.approx(ts_scalar[key], abs=1e-12)
        assert ts_custom[key] == pytest.approx(ts_scalar[key], abs=1e-12)

    roll_scalar = bt.rolling_metrics(window=20, benchmark=bm, rf=rf_ann)
    roll_dict = bt.rolling_metrics(window=20, benchmark=bm, rf=rf_dict_str)
    np.testing.assert_allclose(
        roll_dict["sharpe"].dropna().to_numpy(),
        roll_scalar["sharpe"].dropna().to_numpy(),
        atol=1e-12,
    )

    # Non-constant `rf` mapping changes Sharpe vs zero-rf cleanly.
    rf_varying = {d: 0.0005 * (1 + (i % 3)) for i, d in enumerate(dates)}
    ts_zero = bt.tearsheet(rf=0.0, rolling_window=20)
    ts_var = bt.tearsheet(rf=rf_varying, rolling_window=20)
    assert ts_var["sortino"] < ts_zero["sortino"]

    # Reject non-finite rf values, bool rf, mismatched sequence length, bad window/ppy.
    with pytest.raises(ValueError, match="finite"):
        bt.tearsheet(rf={dates[0]: float("nan")}, rolling_window=20)
    with pytest.raises(TypeError, match="rf"):
        bt.tearsheet(rf=True, rolling_window=20)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="length"):
        bt.rolling_metrics(window=20, rf=[0.0001, 0.0002])
    with pytest.raises(ValueError, match="window"):
        bt.rolling_metrics(window=1)
    with pytest.raises(ValueError, match="rolling_window"):
        bt.tearsheet(rolling_window=1)
    with pytest.raises(ValueError, match="ex_best_days"):
        bt.tearsheet(ex_best_days=-1)
    with pytest.raises(ValueError, match="periods_per_year"):
        bt.tearsheet(periods_per_year=-252.0)


def test_repaired_backtest_comparison_pbo_validation_repr_and_all_docstrings() -> None:
    """Verify BacktestComparison.pbo validation, rf mapping, __repr__, and docstrings across diag classes."""
    rng = np.random.default_rng(20261218)
    dates = _synthetic_dates(64)
    bt1 = _make_backtest_result(dates, rng.normal(0.002, 0.01, len(dates)), name="s1")
    bt2 = _make_backtest_result(dates, rng.normal(0.0005, 0.01, len(dates)), name="s2")
    bt3 = _make_backtest_result(dates, rng.normal(-0.0005, 0.01, len(dates)), name="s3")

    cmp_single = al.BacktestComparison.from_results({"s1": bt1})
    with pytest.raises(ValueError, match="at least 2 strategies"):
        cmp_single.pbo(n_subperiods=4)

    cmp = al.BacktestComparison.from_results({"s1": bt1, "s2": bt2, "s3": bt3}, benchmark=bt2)
    assert "BacktestComparison(" in repr(cmp) and "n_strategies=3" in repr(cmp)
    rf_map = {d: 0.02 / 252.0 for d in dates}
    pbo_scalar = cmp.pbo(n_subperiods=8, max_combos=200, seed=42, rf=0.02)
    pbo_map = cmp.pbo(n_subperiods=8, max_combos=200, seed=42, rf=rf_map)
    assert pbo_map["pbo"] == pytest.approx(pbo_scalar["pbo"], abs=1e-12)
    assert pbo_map["logit_mean"] == pytest.approx(pbo_scalar["logit_mean"], abs=1e-12)

    with pytest.raises(ValueError, match="n_subperiods"):
        cmp.pbo(n_subperiods=3)
    with pytest.raises(ValueError, match="max_combos"):
        cmp.pbo(n_subperiods=4, max_combos=0)
    with pytest.raises(ValueError, match="periods_per_year"):
        cmp.pbo(n_subperiods=4, periods_per_year=0.0)

    # Verify __repr__ on diagnostic report containers.
    qr = al.QuantileReport({"execution": "vwap"}, oos_start="2024-03-01")
    assert "QuantileReport(" in repr(qr) and "vwap" in repr(qr)
    qrc = al.QuantileReportCollection()
    assert "QuantileReportCollection(" in repr(qrc) and "n_factors=0" in repr(qrc)
    ts = al.Tearsheet("<svg/>")
    assert "Tearsheet(" in repr(ts)

    # Verify non-empty docstrings across all repaired diagnostic classes and standalone functions.
    for obj in (
        al.DiagConfig,
        al.FactorTestReport,
        al.StratBenchmarkComparison,
        al.Tearsheet,
        al.QuantileReport,
        al.QuantileReportCollection,
        al.BacktestResult,
        al.BacktestComparison,
        al.TrialLedgerConfig,
        al.FactorLedgerReport,
        al.StrategyLedgerReport,
        al.evaluate_rank_ic,
        al.evaluate_multiple_testing,
    ):
        assert getattr(obj, "__doc__", None), f"{obj} missing docstring"


def test_diag_stats_oracle_hermetic_isolation_under_import_blocker() -> None:
    """Verify `tests.oracles.diag_stats_oracle` imports and runs with zero optional/alfars deps."""
    blocked = {
        "scipy",
        "statsmodels",
        "sklearn",
        "cvxpy",
        "clarabel",
        "lightgbm",
        "pandas",
        "polars",
        "alfars",
    }

    class _StrictBlocker:
        def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
            root = fullname.split(".", 1)[0]
            if root in blocked:
                raise ImportError(f"blocked optional/runtime dependency: {fullname}")
            return None

    blocker = _StrictBlocker()
    saved = sys.modules.pop("tests.oracles.diag_stats_oracle", None)
    sys.meta_path.insert(0, blocker)
    try:
        mod = importlib.import_module("tests.oracles.diag_stats_oracle")
        # Smoke-test every oracle family under the blocker.
        q = mod.oracle_fdr_bh_by([0.01, float("nan"), 0.05], method="by")
        assert math.isnan(q[1]) and 0.0 < q[0] <= 1.0
        assert abs(mod.oracle_inv_norm_cdf(0.975) - 1.959963984540054) < 1e-13
    finally:
        sys.meta_path.remove(blocker)
        if saved is not None:
            sys.modules["tests.oracles.diag_stats_oracle"] = saved
