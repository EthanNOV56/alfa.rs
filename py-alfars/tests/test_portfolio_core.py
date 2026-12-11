"""Offline unit and surface tests for L2 `alfars-portfolio` Python bindings (ADR-014 Stage 3).

All fixtures in this module are 100% synthetic in-memory contract fixtures with zero private
lake reads, zero network calls, and zero optional third-party ML/solver dependencies.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pytest

import alfars as al

# ---------------------------------------------------------------------------
# 1. Stateless `alfars.blend_sleeves`
# ---------------------------------------------------------------------------


def test_blend_sleeves_equal_and_fixed_allocations_and_carry_forward() -> None:
    """Equal (S=3 exact closing remainder) & fixed allocations with staggered carry-forward."""
    d1 = datetime(2025, 3, 3, 14, 0, tzinfo=UTC)
    d2 = datetime(2025, 3, 4, 14, 0, tzinfo=UTC)
    d3 = datetime(2025, 3, 5, 14, 0, tzinfo=UTC)

    sleeve_a = [
        (d1, [101, 202], [0.6, 0.4]),
        (d2, [101, 202], [0.2, 0.8]),
    ]
    sleeve_b = [
        (d1, np.array([202, 303], dtype=np.uint64), np.array([0.5, 0.5])),
        (d3, [101, 303], [0.7, 0.3]),
    ]
    sleeve_c = [
        (d1, [101, 303], [1.0, 0.0]),
    ]

    # Equal S=3: allocation weights sum exactly to 1.0 despite repeating 1/3.
    eq = al.blend_sleeves([sleeve_a, sleeve_b, sleeve_c], allocation="equal")
    assert eq["dates"] == [d1, d2, d3]
    np.testing.assert_array_equal(eq["instruments"], np.array([101, 202, 303], dtype=np.uint64))
    assert eq["weights"].shape == (3, 3)
    assert eq["weights"].dtype == np.float64
    assert eq["active_book_indices"].dtype == np.int64
    np.testing.assert_array_equal(
        eq["active_book_indices"],
        np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]], dtype=np.int64),
    )
    assert abs(float(np.sum(eq["allocation_weights"])) - 1.0) <= 1e-15
    np.testing.assert_allclose(np.sum(eq["weights"], axis=1), 1.0, atol=1e-12)

    # Fixed 2-sleeve blend with explicit weights & numerical-zero `-1e-12` bridge.
    dust_sleeve = [
        (d1, [101, 202], [-1e-12, 1.0]),
        (d2, [101, 202], [0.25, 0.75]),
    ]
    fx = al.blend_sleeves(
        [dust_sleeve, sleeve_b],
        allocation=[0.4, 0.6],
        market_tz="UTC",
    )
    np.testing.assert_allclose(fx["allocation_weights"], [0.4, 0.6], atol=1e-15)
    # Row 0: 0.4 * [0.0, 1.0, 0.0] + 0.6 * [0.0, 0.5, 0.5] = [0.0, 0.7, 0.3]
    # Row 1: 0.4 * [0.25, 0.75, 0.0] + 0.6 * [0.0, 0.5, 0.5] = [0.1, 0.6, 0.3]
    # Row 2: 0.4 * [0.25, 0.75, 0.0] + 0.6 * [0.7, 0.0, 0.3] = [0.52, 0.3, 0.18]
    expected = np.array(
        [[0.0, 0.7, 0.3], [0.1, 0.6, 0.3], [0.52, 0.3, 0.18]],
        dtype=np.float64,
    )
    np.testing.assert_allclose(fx["weights"], expected, atol=1e-14)
    assert not np.signbit(fx["weights"][0, 0])


def test_blend_sleeves_multi_timezone_market_agnostic_windowing() -> None:
    """Verify explicit MarketTz window boundaries across Asia/Shanghai, UTC, and non-CN offsets."""
    # 2025-06-09 22:00 UTC:
    # - UTC civil date:           2025-06-09
    # - Asia/Shanghai (+08:00):   2025-06-10 06:00 -> civil date 2025-06-10
    # - New York EDT (-04:00):    2025-06-09 18:00 -> civil date 2025-06-09
    t1 = datetime(2025, 6, 9, 22, 0, tzinfo=UTC)
    # 2025-06-10 02:00 UTC:
    # - UTC civil date:           2025-06-10
    # - Asia/Shanghai (+08:00):   2025-06-10 10:00 -> civil date 2025-06-10
    # - New York EDT (-04:00):    2025-06-09 22:00 -> civil date 2025-06-09
    t2 = datetime(2025, 6, 10, 2, 0, tzinfo=UTC)
    t3 = datetime(2025, 6, 10, 15, 0, tzinfo=UTC)

    s0 = [
        (t1, [10, 20], [0.8, 0.2]),
        (t2, [10, 20], [0.3, 0.7]),
    ]
    s1 = [
        (t1, [20, 30], [0.5, 0.5]),
        (t3, [20, 30], [0.1, 0.9]),
    ]

    # In Asia/Shanghai (+08:00), all three timestamps fall on civil date 2025-06-10.
    cn = al.blend_sleeves(
        [s0, s1],
        market_tz="Asia/Shanghai",
        window=("2025-06-10", "2025-06-10"),
    )
    assert cn["dates"] == [t1, t2, t3]

    # In UTC, t1 is 2025-06-09 (pre-window carryover) so [2025-06-10, 2025-06-10] emits [t2, t3].
    utc = al.blend_sleeves(
        [s0, s1],
        market_tz="UTC",
        window=(date(2025, 6, 10), 20250610),
    )
    assert utc["dates"] == [t2, t3]
    np.testing.assert_array_equal(
        utc["active_book_indices"],
        np.array([[1, 0], [1, 1]], dtype=np.int64),
    )

    # In New York (-04:00), only t3 falls on 2025-06-10 while s0 carries forward t2.
    ny = al.blend_sleeves(
        [s0, s1],
        market_tz="-04:00",
        window=("2025-06-10", "2025-06-10"),
    )
    assert ny["dates"] == [t3]
    np.testing.assert_array_equal(ny["active_book_indices"], np.array([[1, 1]], dtype=np.int64))
    np.testing.assert_allclose(ny["weights"], [[0.15, 0.40, 0.45]], atol=1e-14)


def test_blend_sleeves_fail_closed_errors() -> None:
    d1 = "2025-01-02"
    d2 = "2025-01-03"
    valid_sleeve = [(d1, [1, 2], [0.5, 0.5]), (d2, [1, 2], [0.4, 0.6])]

    with pytest.raises(ValueError, match="at least one sleeve"):
        al.blend_sleeves([])
    with pytest.raises(ValueError, match="no rebalance books"):
        al.blend_sleeves([[]])
    with pytest.raises(ValueError, match="same first rebalance instant"):
        al.blend_sleeves([valid_sleeve, [(d2, [1, 2], [0.5, 0.5])]])
    with pytest.raises(ValueError, match="strictly increasing"):
        al.blend_sleeves([[(d2, [1], [1.0]), (d1, [1], [1.0])]])
    with pytest.raises(ValueError, match="duplicate instrument"):
        al.blend_sleeves([[(d1, [1, 1], [0.5, 0.5])]])
    with pytest.raises(ValueError, match="strictly ascending"):
        al.blend_sleeves([[(d1, [2, 1], [0.5, 0.5])]])
    with pytest.raises(ValueError, match="numerical-zero bridge"):
        al.blend_sleeves([[(d1, [1, 2], [-1e-6, 1.0 + 1e-6])]])
    with pytest.raises(ValueError, match="aggregate projected negative mass"):
        al.blend_sleeves([[(d1, [1, 2, 3], [-6e-13, -6e-13, 1.0])]])
    with pytest.raises(ValueError, match="not fully invested"):
        al.blend_sleeves([[(d1, [1, 2], [0.3, 0.3])]])
    with pytest.raises(ValueError, match="allocation string"):
        al.blend_sleeves([valid_sleeve], allocation="inverse_vol")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="invalid market_tz"):
        al.blend_sleeves([valid_sleeve], market_tz="Mars/Olympus")
    with pytest.raises(ValueError, match="window start"):
        al.blend_sleeves([valid_sleeve], window=(d2, d1))
    with pytest.raises(MemoryError, match="date count"):
        al.blend_sleeves([valid_sleeve], max_rebalance_dates=1)
    with pytest.raises(MemoryError, match="asset count"):
        al.blend_sleeves([valid_sleeve], max_assets=1)
    with pytest.raises(MemoryError, match="cell count"):
        al.blend_sleeves([valid_sleeve], max_target_cells=3)


# ---------------------------------------------------------------------------
# 2. Stateless `alfars.plan_portfolio_rebalance`
# ---------------------------------------------------------------------------


def test_plan_portfolio_rebalance_mtm_deadzone_caps_odd_lot_and_sells_first() -> None:
    """Exercise MTM multipliers, fallback prices, deadzone + 1e-12 exit, caps, odd-lot, sells-first."""
    # NAV = 100_000:
    # 0: 0 shares, target 0.30 (30_000), capped at 15_000, px=10 -> Buy 1500
    # 1: 137 shares (cur_w=0.0137 < dz=0.03), target 0.0 -> mandatory full exit Sell 137
    # 2: 200 shares (px=10, mult=10 -> val=20_000, cur_w=0.20), target 0.21 (< dz=0.03),
    #    exec_price=11 != val_price=10 -> suppressed, ZERO spurious order!
    # 3: 200 shares, val_px=NaN -> fallback_px=25 (val=5_000), exec_px=NaN -> suspended Hold
    # 4: 500 shares (px=100 -> val=50_000, cur_w=0.50), target 0.20 (20_000) -> Sell 300
    # 5: 100 shares (px=10 -> val=1_000, cur_w=0.01), target 5e-10 (in (1e-12, 1e-9)) ->
    #    unified FULL_EXIT_WEIGHT_EPS=1e-12 suppresses rather than forcing liquidation!
    res = al.plan_portfolio_rebalance(
        22_630.0,
        [0.0, 137.0, 200.0, 200.0, 500.0, 100.0],
        [0.30, 0.0, 0.21, 0.15, 0.20, 5e-10],
        [10.0, 10.0, 10.0, float("nan"), 100.0, 10.0],
        exec_prices=[10.0, 10.0, 11.0, float("nan"), 100.0, 10.0],
        fallback_prices=[10.0, 10.0, 10.0, 25.0, 100.0, 10.0],
        contract_multipliers=[1.0, 1.0, 10.0, 1.0, 1.0, 1.0],
        min_trade_delta=0.03,
        lot_size=100.0,
        lot_rounding="floor",
        max_position_values=[15_000.0, float("inf"), float("inf"), float("inf"), float("inf"), float("inf")],
        min_trade_notional=100.0,
        allow_short=False,
        allow_odd_lot_full_exit=True,
    )
    assert res["nav"] == pytest.approx(100_000.0, abs=1e-12)
    assert res["holdings_value"] == pytest.approx(77_370.0, abs=1e-12)
    assert res["active_holdings"] == 5
    assert res["cash_ratio"] + float(np.sum(res["drifted_weights"])) == pytest.approx(1.0, abs=1e-12)
    assert res["any_trade"] is True
    assert res["suppressed_count"] == 2  # assets 2 and 5
    assert res["full_exit_count"] == 1  # asset 1
    assert res["target_values"][2] == res["position_values"][2]
    assert res["target_values"][3] == res["position_values"][3]
    assert res["target_values"][5] == res["position_values"][5]

    intents = res["intents"]
    assert [(o["asset_index"], o["side"], o["quantity"], o["is_full_close"]) for o in intents] == [
        (1, "sell", 137.0, True),
        (4, "sell", 300.0, False),
        (0, "buy", 1500.0, False),
    ]
    assert intents[2]["effective_target_value"] == pytest.approx(15_000.0, abs=1e-12)

    # Disabling odd-lot full exit floors asset 1's sell to 100 shares (not full close).
    no_odd = al.plan_portfolio_rebalance(
        22_630.0,
        [0.0, 137.0, 200.0, 200.0, 500.0, 100.0],
        [0.30, 0.0, 0.21, 0.15, 0.20, 5e-10],
        [10.0, 10.0, 10.0, float("nan"), 100.0, 10.0],
        exec_prices=[10.0, 10.0, 11.0, float("nan"), 100.0, 10.0],
        fallback_prices=[10.0, 10.0, 10.0, 25.0, 100.0, 10.0],
        contract_multipliers=[1.0, 1.0, 10.0, 1.0, 1.0, 1.0],
        min_trade_delta=0.03,
        lot_size=100.0,
        lot_rounding="floor",
        max_position_values=[15_000.0, float("inf"), float("inf"), float("inf"), float("inf"), float("inf")],
        min_trade_notional=100.0,
        allow_short=False,
        allow_odd_lot_full_exit=False,
    )
    assert no_odd["intents"][0]["quantity"] == 100.0
    assert no_odd["intents"][0]["is_full_close"] is False


def test_plan_portfolio_rebalance_rounding_policies_exact_caps_and_shorts() -> None:
    """Verify Floor/Nearest/GreedyTopup ties, exact-multiple caps, min_trade_notional, and shorts."""
    # Half-lot tie: 2500 / 10 = 250 shares = 2.5 lots -> Floor/GreedyTopup=200, Nearest=300 (half-away-from-zero).
    for policy, expected_qty in [("floor", 200.0), ("greedy_topup", 200.0), ("nearest", 300.0)]:
        out = al.plan_portfolio_rebalance(
            10_000.0,
            np.array([0.0]),
            np.array([0.25]),
            np.array([10.0]),
            lot_size=100.0,
            lot_rounding=policy,  # type: ignore[arg-type]
        )
        assert len(out["intents"]) == 1
        assert out["intents"][0]["quantity"] == expected_qty

    # Exact-multiple caps on tricky floating-point boundaries (`0.03 * 100_000` at px=0.3, `30.0` at px=0.1+0.2).
    exact_cap = al.plan_portfolio_rebalance(
        100_000.0,
        [0.0, 100.0, 0.0],
        [0.50, 0.50, 0.05],
        [0.3, 10.1, 0.1 + 0.2],
        lot_size=100.0,
        lot_rounding="floor",
        max_position_values=[0.03 * 100_000.0, 3_030.0, 30.0],
    )
    assert [(o["asset_index"], o["quantity"]) for o in exact_cap["intents"]] == [
        (0, 10_000.0),  # 100 lots * 100 shares * 0.3 = 3000.0
        (1, 200.0),  # 2 additional lots -> (100 + 200) * 10.1 = 3030.0
        (2, 100.0),  # 1 lot despite 0.1 + 0.2 binary rounding drift
    ]

    # Short selling: cover odd-lot short (-137 -> 0), open new short (0 -> -0.25 of 100_000 = -25_000 -> -200 Floor / -300 Nearest).
    short_out = al.plan_portfolio_rebalance(
        101_370.0,
        [-137.0, 0.0],
        [0.0, -0.25],
        [10.0, 100.0],
        lot_size=100.0,
        lot_rounding="nearest",
        allow_short=True,
        allow_odd_lot_full_exit=True,
    )
    assert short_out["nav"] == pytest.approx(100_000.0, abs=1e-12)
    assert [(o["asset_index"], o["side"], o["quantity"], o["is_full_close"]) for o in short_out["intents"]] == [
        (1, "sell", 300.0, False),  # -25_000 / 100 = -250 = -2.5 lots -> Nearest half-away-from-zero = -300
        (0, "buy", 137.0, True),  # odd-lot short cover
    ]

    # min_trade_notional suppresses small trades while keeping larger ones.
    min_notional = al.plan_portfolio_rebalance(
        10_000.0,
        [0.0, 0.0],
        [0.04, 0.20],
        [10.0, 10.0],
        min_trade_notional=500.0,
    )
    assert [(o["asset_index"], o["quantity"]) for o in min_notional["intents"]] == [(1, 200.0)]

    # Insolvent / negative NAV emits empty intents safely without raising.
    insolvent = al.plan_portfolio_rebalance(
        500.0, [-10.0], [0.5], [100.0], allow_short=True
    )
    assert insolvent["nav"] == pytest.approx(-500.0, abs=1e-12)
    assert insolvent["cash_ratio"] == 0.0
    assert insolvent["any_trade"] is False
    assert insolvent["intents"] == []


def test_plan_portfolio_rebalance_fail_closed_errors() -> None:
    with pytest.raises(ValueError, match="unknown lot_rounding"):
        al.plan_portfolio_rebalance(1_000.0, [0.0], [0.5], [10.0], lot_rounding="ceil")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="lot_size"):
        al.plan_portfolio_rebalance(1_000.0, [0.0], [0.5], [10.0], lot_size=0.0)
    with pytest.raises(ValueError, match="min_trade_delta"):
        al.plan_portfolio_rebalance(1_000.0, [0.0], [0.5], [10.0], min_trade_delta=-0.01)
    with pytest.raises(ValueError, match="min_trade_notional"):
        al.plan_portfolio_rebalance(1_000.0, [0.0], [0.5], [10.0], min_trade_notional=-1.0)
    with pytest.raises(ValueError, match="length mismatch"):
        al.plan_portfolio_rebalance(1_000.0, [0.0, 0.0], [0.5], [10.0, 10.0])
    with pytest.raises(ValueError, match="max_position_values"):
        al.plan_portfolio_rebalance(
            1_000.0, [0.0], [0.5], [10.0], max_position_values=[float("nan")]
        )
    with pytest.raises(ValueError, match="contract_multipliers"):
        al.plan_portfolio_rebalance(1_000.0, [0.0], [0.5], [10.0], contract_multipliers=[0.0])
    with pytest.raises(ValueError, match="cash must be finite"):
        al.plan_portfolio_rebalance(float("nan"), [0.0], [0.5], [10.0])


# ---------------------------------------------------------------------------
# 3. All 8 `Portfolio*` Python Classes: Docstrings, `__repr__` & Cutoff Parity
# ---------------------------------------------------------------------------


def test_portfolio_classes_docstrings_repr_and_yyyymmdd_cutoff_parity() -> None:
    """Verify runtime docstrings, `__repr__`, and `YYYYMMDD` cutoff parsing on all 8 classes."""
    portfolio_classes = [
        al.PortfolioSleeve,
        al.PortfolioReconstructionSegment,
        al.PortfolioMatchingConfig,
        al.PortfolioConfig,
        al.PortfolioOrder,
        al.PortfolioFill,
        al.PortfolioDailySnapshot,
        al.Portfolio,
    ]
    for cls in portfolio_classes:
        assert isinstance(cls.__doc__, str) and cls.__doc__.strip(), (
            f"{cls.__name__}.__doc__ must be non-empty"
        )
        assert "__repr__" in cls.__dict__, f"{cls.__name__} must define custom __repr__"

    for fn in (al.blend_sleeves, al.plan_portfolio_rebalance):
        assert isinstance(fn.__doc__, str) and fn.__doc__.strip()

    # Constructible T4 config classes accept `str`, `date`, and `int` (YYYYMMDD) windows + emit informative repr.
    seg_str = al.PortfolioReconstructionSegment(("2024-05-20", "2024-05-21"), "depth_snapshot_10")
    seg_int = al.PortfolioReconstructionSegment((20240520, date(2024, 5, 21)), "incremental_l2")
    assert repr(seg_str) == (
        "PortfolioReconstructionSegment(window=('2024-05-20', '2024-05-21'), mode='depth_snapshot_10')"
    )
    assert repr(seg_int) == (
        "PortfolioReconstructionSegment(window=('2024-05-20', '2024-05-21'), mode='incremental_l2')"
    )

    sessions = [
        (9 * 3_600_000 + 30 * 60_000, 11 * 3_600_000 + 30 * 60_000),
        (13 * 3_600_000, 15 * 3_600_000),
    ]
    matching = al.PortfolioMatchingConfig(
        participation_ratio=0.1,
        deadline_policy="carry",
        auction_phases=["open"],
        continuous_sessions=sessions,
    )
    assert repr(matching) == (
        "PortfolioMatchingConfig(participation_ratio=0.1, deadline_policy='carry', n_sessions=2)"
    )

    # `PortfolioConfig` research_cutoff rejects bool & invalid YYYYMMDD int before sleeve checks,
    # and treats valid YYYYMMDD int, ISO str, and datetime.date symmetrically.
    base_kwargs = {
        "allocation": "equal",
        "window": ("2024-05-20", "2024-05-20"),
        "market_dataset": "stock_1d",
        "tick_dataset": "portfolio_tick",
        "rule_catalog": "cn_cash_equity_v1",
        "reconstruction_segments": [seg_str],
        "matching": matching,
        "execution_benchmark": "canonical_daily_vwap",
        "sizing_policy": "fixed_at_decision",
        "sizing_source": "previous_session_close_v1",
        "benchmark_window": None,
        "initial_cash": 1_000_000.0,
        "commission_rate": 0.0003,
        "minimum_commission": 5.0,
        "fixed_fee_per_order": 0.0,
        "sell_stamp_rate": 0.0005,
        "max_sleeves": 2,
        "max_input_books": 2,
        "max_rebalance_dates": 1,
        "max_assets": 64,
        "max_target_cells": 64,
        "max_reconstruction_segments": 1,
        "max_market_events": 2_000_000,
        "max_event_chunks": 256,
        "max_events_per_chunk": 10_000,
        "max_book_levels": 100,
        "max_reconciliation_snapshots": 1,
        "max_mark_sessions": 1,
        "max_mark_cells": 64,
        "max_release_schedule_cells": 160_000,
        "max_orders": 100_000,
        "max_fills": 100_000,
        "max_dependency_edges": 64,
        "max_artifact_bytes": 512 * 1024**2,
        "max_task_allocation_bytes": 2 * 1024**3,
    }
    with pytest.raises(TypeError, match="bool is not a valid date"):
        al.PortfolioConfig([], research_cutoff=True, **base_kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative"):
        al.PortfolioConfig([], research_cutoff=-1, **base_kwargs)
    with pytest.raises(ValueError, match="invalid YYYYMMDD"):
        al.PortfolioConfig([], research_cutoff=20240230, **base_kwargs)
    for symmetric_cutoff in (20240520, "2024-05-20", date(2024, 5, 20)):
        with pytest.raises(ValueError, match="sleeve count exceeds"):
            al.PortfolioConfig([], research_cutoff=symmetric_cutoff, **base_kwargs)
