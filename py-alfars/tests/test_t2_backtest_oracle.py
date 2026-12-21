"""Synthetic daily panels only. Fixed-book T2 contracts and public Rust parity."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import alfars as al
from tests.oracles.t2_backtest_oracle import oracle_t2_backtest


def close_enough(actual, expected, atol=1e-12):
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=atol, equal_nan=False)


def synthetic_panel(close, opens, vwap, **columns):
    n, m = close.shape
    dates = np.busday_offset("2024-01-02", np.arange(n)).astype(str).tolist()
    codes = [f"SYN{i}" for i in range(m)]
    panel = pl.DataFrame(
        {
            "trade_date": np.repeat(dates, m),
            "ts_code": np.tile(codes, n),
            "open": opens.ravel(),
            "vwap": vwap.ravel(),
            "close": close.ravel(),
            **columns,
        }
    )
    return panel, dates, codes


def test_open_vwap_hand_calculation_shared_with_rust():
    path = Path(__file__).resolve().parents[2] / "crates/alfars-executor/tests/t2_open_vwap.json"
    case = json.loads(path.read_text())
    expected = case.pop("expected")
    out = oracle_t2_backtest(**case)
    # Buy 50 and 10. Next sell 30 and buy 15. Hold across a skipped
    # zero target, then liquidate 20 and 25 at 16 and 19 respectively.
    close_enough(out["position"], expected["position"])
    close_enough(out["holding_pnl"] + out["trade_pnl"], expected["gross_pnl"])
    close_enough(out["pnl"], expected["net_pnl"])
    close_enough(out["turnover"], [0, 0.74, 0.705, 0, 0.795])
    close_enough(out["commission"], [0, 0.37, 0.7425, 0, 1.1925])
    close_enough(out["slippage"], [0, 0.74, 0.705, 0, 0.795])
    close_enough(out["nav"], case["booksize"] + np.cumsum(expected["net_pnl"]), 1e-10)
    close_enough(out["ret"], np.array(expected["net_pnl"]) / case["booksize"])


PRICE_CASES = [
    ("prev_close", "open", 11, 11),
    ("prev_close", "vwap", 11, 12),
    ("prev_close", "close", 11, 13),
    ("open", "vwap", 10, 12),
    ("open", "close", 10, 13),
    ("continuous", "vwap", 110 / 12, 12),
]


@pytest.mark.parametrize("sizing,execution,shares,fill", PRICE_CASES)
def test_price_roles(sizing, execution, shares, fill):
    out = oracle_t2_backtest(
        [[0], [1]],
        [[10], [13]],
        open_prices=[[10], [11]],
        vwap=[[10], [12]],
        booksize=110,
        sizing_price=sizing,
        execution=execution,
    )
    close_enough(out["delta"][1, 0], shares)
    close_enough(out["pnl"][1], (13 - fill) * shares)
    close_enough(out["cash"][1], 110 - fill * shares)


@pytest.mark.parametrize("sizing,execution", [case[:2] for case in PRICE_CASES])
def test_cash_and_inventory_match_two_leg_pnl_on_mixed_states(sizing, execution):
    rng = np.random.default_rng(11)
    shape = (128, 25)
    states = rng.choice(
        ["normal", "limit_up", "limit_down", "suspended"], shape, p=[0.76, 0.08, 0.08, 0.08]
    )
    states[0] = "normal"
    weights = rng.uniform(-0.05, 0.05, shape)
    weights[[0, -1]] = 0
    skip = rng.random(shape[0]) < 0.2
    close = 30 * np.exp(rng.normal(0, 0.012, shape).cumsum(0))
    opens = close * np.exp(rng.normal(0, 0.01, shape))
    vwap = close * np.exp(rng.normal(0, 0.006, shape))
    for price in (close, opens, vwap):
        price[states == "suspended"] = np.nan
    out = oracle_t2_backtest(
        weights,
        close,
        open_prices=opens,
        vwap=vwap,
        states=states,
        sizing_price=sizing,
        execution=execution,
        booksize=1000,
        skip_rebalance=skip,
        buy_fee=0.001,
        sell_fee=0.002,
        buy_slippage=0.0003,
        sell_slippage=0.0002,
    )
    gross = out["holding_pnl"] + out["trade_pnl"]
    close_enough(out["pnl"], gross - out["commission"] - out["slippage"], 1e-10)
    close_enough(out["nav"], 1000 + np.cumsum(out["pnl"]), 1e-10)
    delta = out["delta"]
    assert (delta[states == "limit_up"] <= 0).all()
    assert (delta[states == "limit_down"] >= 0).all()
    assert (delta[states == "suspended"] == 0).all()
    assert (delta[skip] == 0).all()


def test_flat_round_trip_charges_each_side_on_notional():
    x = [[10], [10], [10]]
    out = oracle_t2_backtest(
        [[0], [1], [0]],
        x,
        vwap=x,
        sizing_price="continuous",
        booksize=100,
        buy_fee=0.0005,
        sell_fee=0.0015,
        buy_slippage=0.001,
        sell_slippage=0.001,
    )
    close_enough(out["ret"], [0, -0.0015, -0.0025])
    close_enough(out["nav"], [100, 99.85, 99.60])


def test_gap_exit():
    # Enter at 10, exit at 11. After the sale the 12.1 close cannot add PnL.
    out = oracle_t2_backtest(
        [[0], [1], [0]],
        [[10], [10], [12.1]],
        open_prices=[[10], [10], [11]],
        execution="open",
        sizing_price="prev_close",
        booksize=100,
        buy_fee=0.0005,
        sell_fee=0.0015,
        buy_slippage=0.001,
        sell_slippage=0.001,
    )
    close_enough(out["holding_pnl"], [0, 0, 21])
    close_enough(out["trade_pnl"], [0, 0, -11])
    close_enough(out["pnl"], [0, -0.15, 10 - 0.275])


def test_suspension_freezes_both_quantity_and_mark_until_resumption():
    # A fabricated finite mark during suspension must have no effect either.
    x = [[10], [10], [np.nan], [np.nan], [11]]
    out = oracle_t2_backtest(
        [[0], [1], [0], [0], [0]],
        [[10], [10], [np.nan], [99], [12]],
        open_prices=x,
        execution="open",
        sizing_price="prev_close",
        states=[["normal"], ["normal"], ["suspended"], ["suspended"], ["normal"]],
    )
    close_enough(out["position"][:, 0], [0, 0.1, 0.1, 0.1, 0])
    close_enough(out["turnover"], [0, 1, 0, 0, 1.1])
    close_enough(out["ret"], [0, 0, 0, 0, 0.1])


def test_limits_lock_direction_and_redistribute_within_each_side():
    x = np.full((4, 4), 10.0)
    out = oracle_t2_backtest(
        [[0] * 4, [0.6, 0.4, -0.3, -0.7], [0, 1, 0, -1], [0] * 4],
        x,
        vwap=x,
        sizing_price="continuous",
        booksize=100,
        states=[
            ["normal"] * 4,
            ["normal"] * 4,
            ["limit_down", "normal", "limit_up", "normal"],
            ["limit_up", "normal", "limit_down", "normal"],
        ],
    )
    close_enough(out["position"][2], [6, 4, -3, -7])
    close_enough(out["turnover"], [0, 2, 0, 2])


def test_pinned_long_can_exhaust_budget_and_force_other_exit():
    # The locked 6 shares alone exceed the reduced long target of 50. The
    # second name gains 10% the next day, after its 4 shares should be sold.
    x = np.full((4, 2), 10.0)
    x[-1, 1] = 11.0
    weights = np.array([[0, 0], [0.6, 0.4], [0, 0.5], [0, 0]])
    states = [["normal", "normal"] for _ in range(4)]
    states[2][0] = "limit_down"
    out = oracle_t2_backtest(
        weights, x, vwap=x, sizing_price="continuous", booksize=100, states=states
    )
    close_enough(out["position"][2], [6, 0])
    close_enough(out["turnover"], [0, 1, 0.4, 0.6])
    close_enough(out["nav"], [100] * 4)
    panel, dates, codes = synthetic_panel(
        x, x, x, down_limit=[9.0, 9.0, 9.0, 9.0, 10.0, 9.0, 9.0, 9.0]
    )
    with al.AlfarsLab.from_dataframe(
        panel, data_range=(dates[0], dates[-1]), cutoff=dates[-1]
    ) as lab:
        bt = lab.backtest(
            weights,
            dates=dates,
            codes=codes,
            mode="signed",
            sizing="booksize",
            execution="vwap",
            booksize=100.0,
            tradable=True,
            limit_rule="columns_only",
            fee=0.0,
            slippage=0.0,
        )
    close_enough(bt["turnover"], out["turnover"])
    close_enough(bt["nav"], out["nav"], 1e-10)


def test_open_orders_are_invariant_to_later_prices_and_future_shorts():
    x = [[10, 20], [11, 19], [12, 18]]
    base = oracle_t2_backtest([[0, 0], [0.5, 0.5]], x[:2], open_prices=x[:2], vwap=x[:2])
    changed = oracle_t2_backtest(
        [[0, 0], [0.5, 0.5], [1, -1]],
        [[10, 20], [12, 17], [13, 19]],
        open_prices=x,
        vwap=[[10, 20], [11.5, 18.5], [12, 18]],
    )
    np.testing.assert_array_equal(base["delta"], changed["delta"][:2])
    assert base["nav"][1] != changed["nav"][1]
    prefix = oracle_t2_backtest(
        [[0, 0], [0.5, 0.5]],
        [[10, 20], [12, 17]],
        open_prices=x[:2],
        vwap=[[10, 20], [11.5, 18.5]],
    )
    for key in prefix:
        np.testing.assert_array_equal(prefix[key], changed[key][:2])


@pytest.mark.parametrize(
    "override,reason",
    [
        ({"weights": [[1], [0]]}, "lag row"),
        ({"weights": [[0], [np.nan]]}, "finite"),
        ({"execution": "open"}, "auction"),
        ({"sizing_price": "continuous", "execution": "close"}, "VWAP"),
        ({"open_prices": [[10], [np.nan]]}, "sizing price"),
        ({"vwap": [[10], [0]]}, "execution price"),
        ({"close": [[10], [np.nan]]}, "close"),
        ({"states": [["normal"], ["unknown"]]}, "states"),
        ({"skip_rebalance": [False]}, "skip_rebalance"),
        ({"sell_fee": -1}, "fees"),
    ],
)
def test_invalid_inputs_do_not_fall_back_to_the_close(override, reason):
    x = [[10], [11]]
    kwargs = {"weights": [[0], [1]], "close": x, "open_prices": x, "vwap": x}
    with pytest.raises(ValueError, match=reason):
        oracle_t2_backtest(**(kwargs | override))


@pytest.mark.parametrize(
    "sizing,execution", [("prev_close", "open"), ("prev_close", "close"), ("continuous", "vwap")]
)
def test_long_only_partial_investment_parity_with_rust(sizing, execution):
    weights = np.array([[0, 0], [0.5, 0.2], [0.25, 0.5], [0, 0]])
    opens = np.array([[10, 20], [11, 20], [11, 19], [13, 19]], dtype=float)
    vwap = np.array([[10, 20], [11, 19], [12, 21], [12, 19]], dtype=float)
    close = np.array([[10, 20], [12, 18], [14, 22], [13, 18]], dtype=float)
    panel, dates, codes = synthetic_panel(close, opens, vwap)
    args = {"execution": execution, "booksize": 1000.0, "buy_fee": 0.0005, "sell_fee": 0.0015}
    ref = oracle_t2_backtest(
        weights, close, open_prices=opens, vwap=vwap, sizing_price=sizing, **args
    )
    with al.AlfarsLab.from_dataframe(
        panel, data_range=(dates[0], dates[-1]), cutoff=dates[-1]
    ) as lab:
        bt = lab.backtest(
            weights,
            dates=dates,
            codes=codes,
            mode="long_only",
            sizing="booksize",
            allow_cash=True,
            tradable=False,
            **args,
        )
    # The long-only report divides returns by invested capital. Compare currency.
    close_enough(bt["pnl"], ref["pnl"], 1e-10)
    close_enough(bt["nav"], ref["nav"], 1e-10)


def test_signed_daily_and_sparse_quantile_parity_with_rust():
    # Distinct synthetic scores avoid any dependency on the engine's tie breaker.
    rng = np.random.default_rng(42)
    n, m = 24, 6
    score = rng.normal(size=(n, m))
    close = 10 * np.exp(rng.normal(0, 0.03, size=score.shape).cumsum(axis=0))
    vwap = close * np.exp(rng.normal(0, 0.01, size=score.shape))
    panel, dates, codes = synthetic_panel(close, vwap, vwap, sig=score.ravel())
    weights = np.zeros_like(score)
    for t, row in enumerate(score[:-1], start=1):
        order = np.argsort(row)
        weights[t, order[-2:]] = 0.5
        weights[t, order[:2]] = -0.5
    costs = {"buy_fee": 0.0003, "sell_fee": 0.0008, "buy_slippage": 0.0001, "sell_slippage": 0.0002}
    book = 1000.0
    with al.AlfarsLab.from_dataframe(
        panel, data_range=(dates[0], dates[-1]), cutoff=dates[-1]
    ) as lab:
        bt = lab.backtest(
            weights,
            dates=dates,
            codes=codes,
            mode="signed",
            sizing="booksize",
            execution="vwap",
            booksize=book,
            **costs,
        )
        q = lab.backtest_quantiles(
            lab.factor.eval("sig"),
            groups=3,
            rebalance_every=3,
            execution="vwap",
            booksize=book,
            return_series=True,
            **costs,
        )
    args = {"sizing_price": "continuous", "vwap": vwap, "booksize": book, **costs}
    ref = oracle_t2_backtest(weights, close, **args)
    close_enough(bt["returns"], ref["ret"])
    close_enough(bt["turnover"], ref["turnover"])
    close_enough(bt["pnl"], ref["pnl"], 1e-10)
    close_enough(bt["nav"], ref["nav"], 1e-10)
    skip = (np.arange(n) - 1) % 3 != 0
    sparse = oracle_t2_backtest(weights, close, skip_rebalance=skip, **args)
    # This report excludes warmup and normalizes NAV to unit wealth.
    close_enough(q["top_minus_bottom_net"]["nav"], sparse["nav"][1:] / book)
