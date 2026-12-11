"""Offline unit and surface tests for L2 `alfars-executor` Python bindings (ADR-015 Stage 3).

All fixtures in this module are 100% synthetic in-memory contract fixtures with zero private
lake reads, zero network calls, and zero optional third-party ML/solver/dataframe dependencies.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import alfars as al

# ---------------------------------------------------------------------------
# 1. Stateless `alfars.evaluate_t1_nav`
# ---------------------------------------------------------------------------


def test_evaluate_t1_nav_compound_additive_and_nested_sequences() -> None:
    """Verify compound vs. additive NAV, nested sequence coercion, and sided costs."""
    weights = [[0.5, 0.5], [0.5, 0.5], [0.0, 1.0]]
    exec_px = [[10.0, 20.0], [10.0, 20.0], [11.0, 22.0]]
    close_px = [[10.0, 20.0], [11.0, 22.0], [12.1, 24.2]]

    comp = al.evaluate_t1_nav(
        weights,
        exec_px,
        close_px,
        nav_mode="compound",
        capital=100.0,
        buy_fee=0.0005,
        sell_fee=0.0015,
        buy_slippage=0.001,
        sell_slippage=0.001,
    )
    add = al.evaluate_t1_nav(
        np.asarray(weights, dtype=np.float64),
        np.asarray(exec_px, dtype=np.float64),
        np.asarray(close_px, dtype=np.float64),
        nav_mode="additive",
        capital=100.0,
        buy_fee=0.0005,
        sell_fee=0.0015,
        buy_slippage=0.001,
        sell_slippage=0.001,
    )

    assert set(comp.keys()) == {"ret", "nav", "turnover", "freeze_events"}
    assert comp["ret"].dtype == np.float64 and comp["ret"].shape == (3,)
    assert comp["nav"].dtype == np.float64 and comp["nav"].shape == (4,)
    assert comp["turnover"].dtype == np.float64 and comp["turnover"].shape == (3,)
    assert comp["freeze_events"] == []

    # Exact closed-form day-by-day check:
    # t=0: buy [0.5, 0.5] at exec==close -> trading gain 0, buy cost = 1.0 * 0.0015 = 0.0015
    # t=1: hold [0.5, 0.5], both close +10% -> ret = +0.10, turnover = 0.0
    # t=2: hold [0.5, 0.5] (+10% close/prev_close = +0.10), sell 0.5 asset0 & buy 0.5 asset1
    #      at exec=prev_close while close=+10% => trading leg = (-0.5 + 0.5)*0.10 = 0.0,
    #      cost = 0.5*0.0025 + 0.5*0.0015 = 0.0020 => ret = 0.098, turnover = 1.0
    expected_ret = np.array([-0.0015, 0.10, 0.098], dtype=np.float64)
    np.testing.assert_allclose(comp["ret"], expected_ret, atol=1e-12)
    np.testing.assert_allclose(add["ret"], expected_ret, atol=1e-12)
    np.testing.assert_allclose(comp["turnover"], [1.0, 0.0, 1.0], atol=1e-12)

    expected_comp_nav = np.array(
        [100.0, 100.0 * (1.0 - 0.0015), 100.0 * (1.0 - 0.0015) * 1.1, 100.0 * (1.0 - 0.0015) * 1.1 * 1.098]
    )
    expected_add_nav = 100.0 * (1.0 + np.concatenate(([0.0], np.cumsum(expected_ret))))
    np.testing.assert_allclose(comp["nav"], expected_comp_nav, atol=1e-12)
    np.testing.assert_allclose(add["nav"], expected_add_nav, atol=1e-12)


def test_evaluate_t1_nav_suspension_freeze_closed_and_unclosed_spans() -> None:
    """Suspension freeze carries holdings at 0% synthetic return, resumes cleanly, and tracks spans."""
    # Asset 0: bought at t=0 (w=0.6), tries to exit at t=1..2 while suspended (NaN exec),
    #          resumes at t=3 and exits cleanly -> closed span (start=1, end=2, days=2).
    # Asset 1: tries to enter at t=2..3 while suspended -> stays in cash, unclosed span (start=2, end=None, days=2).
    weights = np.array(
        [
            [0.6, 0.0],
            [0.0, 0.0],
            [0.0, 0.4],
            [0.0, 0.4],
        ],
        dtype=np.float64,
    )
    exec_px = np.array(
        [
            [10.0, 20.0],
            [np.nan, 20.0],
            [np.nan, np.nan],
            [12.0, np.nan],
        ],
        dtype=np.float64,
    )
    close_px = np.array(
        [
            [10.0, 20.0],
            [np.nan, 20.0],
            [np.nan, 20.0],
            [12.0, 20.0],
        ],
        dtype=np.float64,
    )

    out = al.evaluate_t1_nav(
        weights,
        exec_px,
        close_px,
        buy_fee=0.0,
        sell_fee=0.0,
        buy_slippage=0.0,
        sell_slippage=0.0,
    )
    assert out["freeze_events"] == [
        {"instrument": 0, "start": 1, "end": 2, "days": 2},
        {"instrument": 1, "start": 2, "end": None, "days": 2},
    ]
    # t=1,2: asset 0 frozen (0 return, 0 turnover); t=3: asset 0 resumes +20% gap (0.6*0.2=0.12) & sells 0.6 at close=exec=12.
    np.testing.assert_allclose(out["ret"], [0.0, 0.0, 0.0, 0.12], atol=1e-12)
    np.testing.assert_allclose(out["turnover"], [0.6, 0.0, 0.0, 0.6], atol=1e-12)
    np.testing.assert_allclose(out["nav"], [1.0, 1.0, 1.0, 1.0, 1.12], atol=1e-12)


def test_evaluate_t1_nav_fail_closed_validation() -> None:
    """Reject bad shapes, non-finite weights, bad nav_mode, non-positive capital, negative costs, bad close."""
    w = np.ones((2, 2), dtype=np.float64) * 0.5
    px = np.ones((2, 2), dtype=np.float64) * 10.0

    with pytest.raises(ValueError, match="2D"):
        al.evaluate_t1_nav([0.5, 0.5], px, px)
    with pytest.raises(ValueError, match="positive 2D shape"):
        al.evaluate_t1_nav(np.empty((0, 2)), np.empty((0, 2)), np.empty((0, 2)))
    with pytest.raises(ValueError, match="does not match"):
        al.evaluate_t1_nav(w, np.ones((2, 3)), px)
    with pytest.raises(ValueError, match="does not match"):
        al.evaluate_t1_nav(w, px, np.ones((3, 2)))
    with pytest.raises(ValueError, match="finite"):
        al.evaluate_t1_nav([[0.5, float("nan")], [0.5, 0.5]], px, px)
    with pytest.raises(ValueError, match="nav_mode"):
        al.evaluate_t1_nav(w, px, px, nav_mode="Compound")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="capital"):
        al.evaluate_t1_nav(w, px, px, capital=0.0)
    with pytest.raises(ValueError, match="capital"):
        al.evaluate_t1_nav(w, px, px, capital=float("nan"))
    with pytest.raises(ValueError, match="buy_fee"):
        al.evaluate_t1_nav(w, px, px, buy_fee=-1e-4)
    with pytest.raises(ValueError, match="sell_slippage"):
        al.evaluate_t1_nav(w, px, px, sell_slippage=float("inf"))
    # Invalid close when traded fails closed inside `t1_nav_flat_core`.
    with pytest.raises(ValueError, match="close must be finite positive"):
        al.evaluate_t1_nav(w, px, [[10.0, float("nan")], [10.0, 10.0]])


# ---------------------------------------------------------------------------
# 2. Stateless `alfars.simulate_nav_backtest`
# ---------------------------------------------------------------------------


def test_simulate_nav_backtest_continuous_sell_before_buy_and_tradability() -> None:
    """Exercise continuous NAV, sell_before_buy True vs. False, limit-locks, and skip_rebalance."""
    weights = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ],
        dtype=np.float64,
    )
    px = np.array(
        [
            [10.0, 10.0],
            [10.0, 10.0],
            [10.0, 12.0],
        ],
        dtype=np.float64,
    )

    # sell_before_buy=True: day 1 sells asset 0 to fund buying asset 1 -> captures +20% on day 2.
    sbb_true = al.simulate_nav_backtest(
        weights,
        px,
        px,
        booksize=10_000.0,
        buy_fee=0.0,
        sell_fee=0.0,
        buy_slippage=0.0,
        sell_slippage=0.0,
        sell_before_buy=True,
    )
    assert set(sbb_true.keys()) == {
        "nav",
        "ret",
        "pnl",
        "turnover",
        "cost",
        "cash_ratio",
        "realized_weights",
        "active_holdings",
    }
    assert sbb_true["realized_weights"].shape == (3, 2)
    assert sbb_true["active_holdings"].dtype == np.int64
    np.testing.assert_allclose(sbb_true["nav"], [10_000.0, 10_000.0, 12_000.0], atol=1e-10)
    np.testing.assert_array_equal(sbb_true["active_holdings"], [1, 1, 1])

    # sell_before_buy=False: day 1 has 0 pre-existing cash, so buy of asset 1 cannot execute until day 2.
    sbb_false = al.simulate_nav_backtest(
        weights,
        px,
        px,
        booksize=10_000.0,
        buy_fee=0.0,
        sell_fee=0.0,
        buy_slippage=0.0,
        sell_slippage=0.0,
        sell_before_buy=False,
    )
    assert sbb_false["cash_ratio"][1] == pytest.approx(1.0, abs=1e-12)
    assert sbb_false["active_holdings"][1] == 0
    # Day 2 buys asset 1 at 12.0 with settled cash (no +20% gain from day 1->2).
    assert sbb_false["nav"][2] == pytest.approx(10_000.0, abs=1e-10)

    # Limit-up block (`can_buy=False` on asset 1 on day 1) prevents entry on day 1.
    can_buy = np.array([[True, True], [True, False], [True, True]], dtype=bool)
    blocked = al.simulate_nav_backtest(
        weights,
        px,
        px,
        booksize=10_000.0,
        buy_fee=0.0,
        sell_fee=0.0,
        buy_slippage=0.0,
        sell_slippage=0.0,
        can_buy=can_buy,
    )
    assert blocked["cash_ratio"][1] == pytest.approx(1.0, abs=1e-12)
    assert blocked["active_holdings"][1] == 0

    # skip_rebalance=[False, True, True] holds day-0 asset 0 through days 1 and 2.
    skipped = al.simulate_nav_backtest(
        weights,
        px,
        px,
        booksize=10_000.0,
        buy_fee=0.0,
        sell_fee=0.0,
        buy_slippage=0.0,
        sell_slippage=0.0,
        skip_rebalance=[False, True, True],
    )
    np.testing.assert_allclose(skipped["turnover"], [1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(skipped["realized_weights"][2], [1.0, 0.0], atol=1e-12)


def test_simulate_nav_backtest_greedy_topup_min_comm_sqrt_impact_and_short_multipliers() -> None:
    """Exercise GreedyTopup cash deployment, min_commission, SqrtImpact, allow_short, and multipliers."""
    # 1. GreedyTopup deploys idle cash left by Floor lot rounding.
    w4 = np.full((2, 4), 0.25, dtype=np.float64)
    px4 = np.full((2, 4), 120.0, dtype=np.float64)
    out_floor = al.simulate_nav_backtest(
        w4,
        px4,
        px4,
        booksize=10_000.0,
        buy_fee=0.0,
        sell_fee=0.0,
        buy_slippage=0.0,
        sell_slippage=0.0,
        lot_size=10,
        lot_rounding="floor",
    )
    out_topup = al.simulate_nav_backtest(
        w4,
        px4,
        px4,
        booksize=10_000.0,
        buy_fee=0.0,
        sell_fee=0.0,
        buy_slippage=0.0,
        sell_slippage=0.0,
        lot_size=10,
        lot_rounding="greedy_topup",
    )
    # 4 * 20 * 120 = 9600 (cash=400); Floor leaves 4% cash; with 1200 lot_val > 400 cash,
    # try booksize=11_000 so Floor leaves 1400 cash (> 1200) and GreedyTopup adds 1 lot!
    out_floor2 = al.simulate_nav_backtest(
        w4,
        px4,
        px4,
        booksize=11_000.0,
        buy_fee=0.0,
        sell_fee=0.0,
        buy_slippage=0.0,
        sell_slippage=0.0,
        lot_size=10,
        lot_rounding="floor",
    )
    out_topup2 = al.simulate_nav_backtest(
        w4,
        px4,
        px4,
        booksize=11_000.0,
        buy_fee=0.0,
        sell_fee=0.0,
        buy_slippage=0.0,
        sell_slippage=0.0,
        lot_size=10,
        lot_rounding="greedy_topup",
    )
    assert out_floor["cash_ratio"][0] == pytest.approx(400.0 / 10_000.0, abs=1e-12)
    assert out_topup["cash_ratio"][0] == pytest.approx(400.0 / 10_000.0, abs=1e-12)
    assert out_floor2["cash_ratio"][0] == pytest.approx(1_400.0 / 11_000.0, abs=1e-12)
    assert out_topup2["cash_ratio"][0] == pytest.approx(200.0 / 11_000.0, abs=1e-12)

    # 2. SqrtImpact + min_commission strictly raises cost above flat zero-floor baseline.
    adv4 = np.full((2, 4), 25_000.0, dtype=np.float64)
    out_flat = al.simulate_nav_backtest(
        w4,
        px4,
        px4,
        booksize=10_000.0,
        buy_fee=0.0002,
        sell_fee=0.0002,
        buy_slippage=0.0005,
        sell_slippage=0.0005,
        slippage_model="flat",
        min_commission=0.0,
    )
    out_imp_mc = al.simulate_nav_backtest(
        w4,
        px4,
        px4,
        booksize=10_000.0,
        buy_fee=0.0002,
        sell_fee=0.0002,
        buy_slippage=0.0005,
        sell_slippage=0.0005,
        slippage_model="sqrt_impact",
        impact_bps=25.0,
        adv_floor=1_000.0,
        adv=adv4,
        min_commission=5.0,
    )
    assert out_imp_mc["cost"][0] > out_flat["cost"][0] + 15.0 / 10_000.0
    assert float(np.min(out_imp_mc["cash_ratio"])) >= -1e-12

    # 3. Signed allow_short + contract_multipliers + bankruptcy floor.
    w_short = np.array([[0.5, -0.5], [0.5, -0.5]], dtype=np.float64)
    px_short = np.array([[100.0, 100.0], [110.0, 90.0]], dtype=np.float64)
    res_short = al.simulate_nav_backtest(
        w_short,
        px_short,
        px_short,
        booksize=100_000.0,
        buy_fee=0.0,
        sell_fee=0.0,
        buy_slippage=0.0,
        sell_slippage=0.0,
        allow_short=True,
        contract_multipliers=[10.0, 5.0],
        lot_size=1,
        lot_rounding="floor",
    )
    # Asset 0: long 50_000 / (100*10) = +50 contracts -> +10% => +5_000
    # Asset 1: short -50_000 / (100*5) = -100 contracts -> -10% => +5_000 -> NAV = 110_000
    assert res_short["nav"][0] == pytest.approx(100_000.0, abs=1e-10)
    assert res_short["nav"][1] == pytest.approx(110_000.0, abs=1e-10)
    assert res_short["ret"][1] == pytest.approx(0.10, abs=1e-12)


def test_simulate_nav_backtest_fail_closed_validation() -> None:
    """Reject invalid shapes, rates, enums, bool lot_size, negative warmup, bad multipliers."""
    w = np.full((2, 2), 0.5, dtype=np.float64)
    px = np.full((2, 2), 10.0, dtype=np.float64)

    with pytest.raises(ValueError, match="booksize"):
        al.simulate_nav_backtest(w, px, px, booksize=0.0)
    with pytest.raises(TypeError, match="lot_size"):
        al.simulate_nav_backtest(w, px, px, lot_size=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="lot_size"):
        al.simulate_nav_backtest(w, px, px, lot_size=0)
    with pytest.raises(ValueError, match="lot_rounding"):
        al.simulate_nav_backtest(w, px, px, lot_rounding="ceil")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="slippage_model"):
        al.simulate_nav_backtest(w, px, px, slippage_model="cubic")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="impact_bps"):
        al.simulate_nav_backtest(w, px, px, impact_bps=-1.0)
    with pytest.raises(ValueError, match="adv_floor"):
        al.simulate_nav_backtest(w, px, px, adv_floor=0.0)
    with pytest.raises(ValueError, match="min_trade_delta"):
        al.simulate_nav_backtest(w, px, px, min_trade_delta=-0.01)
    with pytest.raises(ValueError, match="min_commission"):
        al.simulate_nav_backtest(w, px, px, min_commission=-5.0)
    with pytest.raises(ValueError, match="warmup_days"):
        al.simulate_nav_backtest(w, px, px, warmup_days=-1)
    with pytest.raises(ValueError, match="contract_multipliers"):
        al.simulate_nav_backtest(w, px, px, contract_multipliers=[1.0, 0.0])
    with pytest.raises(ValueError, match="contract_multipliers length"):
        al.simulate_nav_backtest(w, px, px, contract_multipliers=[1.0])
    with pytest.raises(ValueError, match="can_buy shape"):
        al.simulate_nav_backtest(w, px, px, can_buy=[[True]])
    with pytest.raises(ValueError, match="can_sell shape"):
        al.simulate_nav_backtest(w, px, px, can_sell=[[True, True, True], [True, True, True]])
    with pytest.raises(ValueError, match="skip_rebalance length"):
        al.simulate_nav_backtest(w, px, px, skip_rebalance=[False])
    with pytest.raises(ValueError, match="adv shape"):
        al.simulate_nav_backtest(w, px, px, adv=[[1e6]])


# ---------------------------------------------------------------------------
# 3. Repaired Python Execution Classes (Validation, `__repr__`, Docstrings)
# ---------------------------------------------------------------------------


def test_repaired_exec_config_and_reconcile_config() -> None:
    """Verify construction validation, properties, `__repr__`, and docstrings."""
    ec = al.ExecConfig(100_000.0, "matrix_screen")
    assert ec.capital == 100_000.0
    assert ec.bar_form == "matrix_screen"
    assert json.loads(ec.to_json()) == {"capital": 100_000.0, "bar_form": "MatrixScreen"}
    assert "ExecConfig(" in repr(ec) and "matrix_screen" in repr(ec)
    assert al.ExecConfig.__doc__

    for bad_cap in (0.0, -10.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="capital"):
            al.ExecConfig(bad_cap, "faithful")
    with pytest.raises(ValueError, match="bar_form"):
        al.ExecConfig(1.0, "invalid")  # type: ignore[arg-type]

    rc = al.ReconcileConfig("plan-42")
    assert rc.plan_id == "plan-42"
    assert "ReconcileConfig(" in repr(rc) and "plan-42" in repr(rc)
    assert al.ReconcileConfig.__doc__
    for bad_plan in ("", "   ", "\t\n"):
        with pytest.raises(ValueError, match="plan_id"):
            al.ReconcileConfig(bad_plan)


def test_repaired_execution_spec_validation_across_new_replace_and_from_dict() -> None:
    """ExecutionSpec rejects invalid enums/numerics in new(), replace(), and from_dict()."""
    spec = al.ExecutionSpec(
        tier="t2",
        sizing="nav",
        execution="open",
        fee=0.0002,
        slippage=0.0005,
        fee_schedule="cn_ashare_pit",
        booksize=500_000.0,
        limit_rule="cn_ashare_pit",
        lot_size=100,
        lot_rounding="greedy_topup",
        slippage_model="sqrt_impact",
        impact_bps=12.0,
        adv_floor=10_000.0,
        min_trade_delta=0.01,
        min_commission=5.0,
    )
    assert "ExecutionSpec(" in repr(spec)
    assert al.ExecutionSpec.from_dict(spec.to_dict()) == spec
    assert al.ExecutionSpec.__doc__

    invalid_kwargs: list[tuple[dict[str, object], type[Exception], str]] = [
        ({"tier": "t3"}, ValueError, "tier"),
        ({"sizing": "dollar"}, ValueError, "sizing"),
        ({"execution": "twap"}, ValueError, "execution"),
        ({"fee_schedule": "us_sec"}, ValueError, "fee_schedule"),
        ({"limit_rule": "unlimited"}, ValueError, "limit_rule"),
        ({"slippage_model": "linear"}, ValueError, "slippage_model"),
        ({"lot_rounding": "ceil"}, ValueError, "lot_rounding"),
        ({"booksize": 0.0}, ValueError, "booksize"),
        ({"booksize": float("nan")}, ValueError, "booksize"),
        ({"lot_size": 0}, ValueError, "lot_size"),
        ({"lot_size": -10}, ValueError, "lot_size"),
        ({"lot_size": True}, TypeError, "lot_size"),
        ({"fee": -0.001}, ValueError, "fee"),
        ({"buy_fee": float("inf")}, ValueError, "buy_fee"),
        ({"sell_slippage": -1e-5}, ValueError, "sell_slippage"),
        ({"impact_bps": -2.0}, ValueError, "impact_bps"),
        ({"adv_floor": 0.0}, ValueError, "adv_floor"),
        ({"min_trade_delta": -0.1}, ValueError, "min_trade_delta"),
        ({"min_commission": -1.0}, ValueError, "min_commission"),
    ]
    for bad_kw, exc_type, match in invalid_kwargs:
        with pytest.raises(exc_type, match=match):
            al.ExecutionSpec(**bad_kw)  # type: ignore[arg-type]
        with pytest.raises(exc_type, match=match):
            spec.replace(**bad_kw)
        payload = spec.to_dict()
        payload.update(bad_kw)
        with pytest.raises(exc_type, match=match):
            al.ExecutionSpec.from_dict(payload)


def test_execution_classes_expose_docstrings_and_accurate_factor_screen_doc() -> None:
    """All repaired execution classes expose non-empty docstrings and accurate FactorScreenConfig docs."""
    classes = [
        al.ExecConfig,
        al.ReconcileConfig,
        al.BacktestConfig,
        al.FactorScreenConfig,
        al.ExecutionSpec,
        al.BacktestRunRecord,
        al.BacktestFill,
        al.BacktestDailySnapshot,
        al.BacktestResidual,
        al.ExecutionReconcileReport,
        al.PaperSession,
        al.PaperReport,
        al.Fill,
        al.FactorBacktestConfig,
        al.FactorBacktestReport,
        al.FactorScreenReport,
        al.BacktestReport,
        al.LayerReport,
        al.LegReport,
        al.LongShortReport,
    ]
    for cls in classes:
        assert cls.__doc__, f"{cls.__name__} missing class docstring"

    # FactorScreenConfig docstring no longer falsely claims construction-time empty-layer checks.
    doc = (al.FactorScreenConfig.__doc__ or "") + (al.FactorScreenConfig.__init__.__doc__ or "")
    assert "construction-time ValueError naming" not in doc
    assert al.evaluate_t1_nav.__doc__
    assert al.simulate_nav_backtest.__doc__
