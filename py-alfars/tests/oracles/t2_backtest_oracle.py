"""Fixed-notional, fractional-share T2 research reference. Only NumPy is required.

All panels have shape (sessions, instruments) and share a price basis. Weights are
already aligned to execution dates. Shift close-derived decisions once upstream.
The cash balance records financing, including negative balances. It never limits
orders or changes the next target budget. No lots, borrow costs or corporate actions.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike


def _require_price(prices: np.ndarray, needed: np.ndarray, role: str, t: int) -> None:
    bad = needed & (~np.isfinite(prices) | (prices <= 0))
    if bad.any():
        raise ValueError(f"missing or invalid {role} at t={t}, i={np.flatnonzero(bad)[0]}")


def _rebalance(
    old: np.ndarray,
    weights: np.ndarray,
    budget: float,
    sizing: np.ndarray,
    last_mark: np.ndarray,
    state: np.ndarray,
    t: int,
) -> np.ndarray:
    """Pin blocked shares and allocate the remaining budget separately on each side."""
    halted = state == "suspended"
    valued = (old != 0) | ((weights != 0) & ~halted)
    price = np.where(halted, last_mark, sizing)
    _require_price(price, valued, "sizing price", t)
    target = budget * weights
    current = np.zeros_like(old)
    current[valued] = old[valued] * price[valued]
    no_buy = state == "limit_up"
    no_sell = state == "limit_down"
    pinned = halted | (no_buy & (target > current)) | (no_sell & (target < current))
    shares = np.where(pinned, old, 0.0)
    for side in (1, -1):
        requested = side * target > 0
        free = requested & ~pinned
        if not free.any():
            continue
        reserved = side * current[pinned & (side * current > 0)].sum()
        remaining = max(0.0, side * target[requested].sum() - reserved)
        fraction = target[free] / target[free].sum()
        shares[free] = side * remaining * fraction / price[free]

    # Redistribution can reverse a proposed trade. Recheck its final direction.
    shares[no_buy] = np.minimum(shares[no_buy], old[no_buy])
    shares[no_sell] = np.maximum(shares[no_sell], old[no_sell])
    return shares


def oracle_t2_backtest(
    weights: ArrayLike,
    close: ArrayLike,
    *,
    open_prices: ArrayLike | None = None,
    vwap: ArrayLike | None = None,
    sizing_price: Literal["prev_close", "open", "continuous"] = "open",
    execution: Literal["open", "vwap", "close"] = "vwap",
    booksize: float = 1.0,
    buy_fee: float = 0.0,
    sell_fee: float = 0.0,
    buy_slippage: float = 0.0,
    sell_slippage: float = 0.0,
    states: ArrayLike | None = None,
    skip_rebalance: ArrayLike | None = None,
) -> dict[str, np.ndarray]:
    """Replay signed or long-only fractions of a fixed book, with an initial flat row.

    'open' fixes shares after observing the open. Supply a subsequent VWAP for a
    tradable window. 'continuous' idealizes exact notional execution at VWAP.
    'prev_close' uses the preceding mark, retained across explicit suspensions.
    Normal, suspended, limit_up and limit_down states are supplied in lower case.
    A skipped session keeps shares and still marks holdings. A zero target exits.

    Positions and deltas are T x N shares. Other outputs are length T. Cash,
    costs, PnL and NAV are in currency. Returns and gross two-sided turnover are
    fractions of booksize. Slippage is charged on executed notional like a fee.
    """
    w = np.asarray(weights, dtype=float)
    if w.ndim != 2 or len(w) < 2 or w.shape[1] == 0 or not np.isfinite(w).all():
        raise ValueError("weights must be a finite T x N matrix with T >= 2 and N >= 1")
    if w[0].any():
        raise ValueError("execution weights must start with a zero lag row")
    if not np.isfinite(booksize) or booksize <= 0:
        raise ValueError("booksize must be finite and positive")
    rates = np.asarray([buy_fee, sell_fee, buy_slippage, sell_slippage], dtype=float)
    if not np.isfinite(rates).all() or (rates < 0).any():
        raise ValueError("fees and slippage must be finite and non-negative")
    if sizing_price not in ("prev_close", "open", "continuous"):
        raise ValueError(f"unknown sizing_price {sizing_price!r}")
    if execution not in ("open", "vwap", "close"):
        raise ValueError(f"unknown execution {execution!r}")
    if execution == "open" and sizing_price != "prev_close":
        raise ValueError("opening auction orders require prev_close sizing")
    if sizing_price == "continuous" and execution != "vwap":
        raise ValueError("continuous sizing requires VWAP execution")

    prices = {"close": np.asarray(close, dtype=float)}
    for name, values in (("open", open_prices), ("vwap", vwap)):
        if values is not None:
            prices[name] = np.asarray(values, dtype=float)
    for name, panel in prices.items():
        if panel.shape != w.shape:
            raise ValueError(f"{name} must match the weights shape")
    if execution not in prices or (sizing_price == "open" and "open" not in prices):
        raise ValueError("required price panel missing for sizing_price or execution")

    n, m = w.shape
    state = np.asarray(states) if states is not None else np.broadcast_to("normal", w.shape)
    if (
        state.shape != w.shape
        or not np.isin(state, ["normal", "suspended", "limit_up", "limit_down"]).all()
    ):
        raise ValueError("states must be a T x N matrix of known trading states")
    skip = np.zeros(n, dtype=bool) if skip_rebalance is None else np.asarray(skip_rebalance)
    if skip.shape != (n,) or skip.dtype != np.bool_:
        raise ValueError("skip_rebalance must be a boolean vector of length T")

    position = np.zeros_like(w)
    delta = np.zeros_like(w)
    out = {
        k: np.zeros(n)
        for k in (
            "cash",
            "nav",
            "pnl",
            "ret",
            "turnover",
            "commission",
            "slippage",
            "holding_pnl",
            "trade_pnl",
        )
    }
    cash = float(booksize)
    last = np.zeros(m)
    old = np.zeros(m)
    for t in range(n):
        fill = prices[execution][t]
        if skip[t] or t == 0:
            new = old
        else:
            if sizing_price == "prev_close":
                sizing = last
            elif sizing_price == "open":
                sizing = prices["open"][t]
            else:
                sizing = fill
            new = _rebalance(old, w[t], booksize, sizing, last, state[t], t)
        position[t] = new
        delta[t] = new - old
        traded = delta[t] != 0
        _require_price(fill, traded, "execution price", t)
        flow = delta[t, traded] * fill[traded]
        buys = flow[flow > 0].sum()
        sells = -flow[flow < 0].sum()
        out["turnover"][t] = (buys + sells) / booksize
        out["commission"][t] = buys * buy_fee + sells * sell_fee
        out["slippage"][t] = buys * buy_slippage + sells * sell_slippage
        cost = out["commission"][t] + out["slippage"][t]

        # Price visibility boundary. Today's closing mark cannot influence orders.
        mark = np.where(state[t] == "suspended", last, prices["close"][t])
        _require_price(mark, (old != 0) | (new != 0), "close", t)
        mark = np.where(np.isfinite(mark) & (mark > 0), mark, 0.0)
        out["holding_pnl"][t] = old @ (mark - last)
        out["trade_pnl"][t] = delta[t, traded] @ (mark[traded] - fill[traded])

        # Independent cash-flow ledger. Compute PnL from the change in inventory
        # value and cash, so the two-leg identity can be tested independently.
        cash_change = sells - buys - cost
        cash += cash_change
        inventory = new @ mark
        out["cash"][t] = cash
        out["nav"][t] = cash + inventory
        out["pnl"][t] = cash_change + (inventory - old @ last)
        out["ret"][t] = out["pnl"][t] / booksize
        old, last = new, mark
    return {**out, "position": position, "delta": delta}
