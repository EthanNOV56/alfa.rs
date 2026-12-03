"""Conservation and official-ratio checks on genuine CR-169 Data exports.

This accounting reference uses closing asset value minus external trade cash,
not the executor's holding/trading PnL decomposition. Its code is an internal
regression anchor; event notices and the Data observations supply provenance.
"""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np


def verify(owner: dict) -> dict:
    symbols, days = owner["symbols"], owner["dates"]
    n, m = len(days), len(symbols)
    result = owner["result"]
    trace = result["trace"]

    def plane(values):
        return np.asarray(values, dtype=float).reshape(n, m)

    close = plane(owner["close"])
    execution = plane(owner["execution"])
    scales = plane(owner["scales"])
    states = np.asarray(owner["states"]).reshape(n, m)
    positions = plane(trace["positions"])
    delta = plane(trace["deltas"])
    adjustments = plane(result["adjustments"])
    pending = plane(result["pending"])
    (resolution,) = result["resolutions"]
    old, new = resolution["predecessor"], resolution["successor"]
    conversion, release = resolution["conversion_row"], resolution["release_row"]
    published = {
        "000562.SZ": ("2.049382716", "2015-01-23", "2015-01-26"),
        "000024.SZ": ("1.6008", "2015-12-29", "2015-12-30"),
        "601299.SH": ("1.1", "2015-05-20", "2015-06-04"),
    }
    ratio, conversion_date, release_date = published[symbols[old]]
    assert str(date(1970, 1, 1) + timedelta(days=days[conversion])) == conversion_date
    release_eligibility = (date.fromisoformat(release_date) - date(1970, 1, 1)).days
    executable_release = next(
        t
        for t in range(n)
        if days[t] >= release_eligibility and states[t, new] in ("Normal", "LimitUp", "LimitDown")
    )
    assert release == executable_release
    raw = float(
        Decimal(str(resolution["predecessor_quantity"]))
        * Decimal(str(resolution["predecessor_scale"]))
        * Decimal(ratio)
    )
    np.testing.assert_allclose(raw, resolution["raw_entitlement"], rtol=1e-12, atol=1e-12)
    incoming = raw / scales[release, new]
    np.testing.assert_allclose(incoming, resolution["successor_quantity"], rtol=1e-12, atol=1e-12)
    expected_adjustment = np.zeros((n, m))
    expected_adjustment[conversion, old] = -resolution["predecessor_quantity"]
    expected_adjustment[release, new] = incoming
    np.testing.assert_allclose(adjustments, expected_adjustment, rtol=0, atol=1e-12)
    before = np.vstack([np.zeros(m), positions[:-1]])
    np.testing.assert_allclose(positions, before + delta + adjustments, rtol=0, atol=1e-12)
    assert np.all(positions >= 0)

    real = np.isin(states, ["Normal", "LimitUp", "LimitDown"])
    marks = np.full(m, np.nan)
    closing_values, expected_pending, previous_weights = [], np.zeros((n, m)), []
    claim = 0.0
    before_trade = resolution["terms"].get("rights_from") is not None
    for t in range(n):
        opening = before[t].copy()
        if t == conversion and before_trade:
            assert np.isfinite(marks[old])
            claim = resolution["predecessor_quantity"] * marks[old]
            opening[old] = 0.0
        opening_value = np.zeros(m)
        if t == release:
            opening[new] += incoming
        for i, q in enumerate(opening):
            if q:
                if t == release and i == new and not np.isfinite(marks[i]):
                    assert q == incoming
                    opening_value[i] = claim
                else:
                    assert np.isfinite(marks[i]) and marks[i] > 0
                    opening_value[i] = q * marks[i]
        if t != release:
            opening_value[new] += claim
        previous_weights.append(opening_value / (opening_value.sum() or 1.0))
        if t == release:
            claim = 0.0
        for i in range(m):
            if real[t, i]:
                assert np.isfinite(close[t, i]) and close[t, i] > 0
                marks[i] = close[t, i]
            elif states[t, i] != "Suspended":
                marks[i] = np.nan
        if t == conversion and not before_trade:
            assert np.isfinite(marks[old])
            claim = resolution["predecessor_quantity"] * marks[old]
        if conversion <= t < release and real[t, new]:
            claim = raw * close[t, new] / scales[t, new]
        expected_pending[t, new] = claim
        value = claim
        for i, q in enumerate(positions[t]):
            if q:
                assert np.isfinite(marks[i]) and marks[i] > 0
                value += q * marks[i]
        closing_values.append(value)

    np.testing.assert_allclose(pending, expected_pending, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        plane(trace["previous_weights"]), previous_weights, rtol=1e-10, atol=1e-10
    )
    previous_value = np.r_[0.0, closing_values[:-1]]
    trade_cash = np.zeros_like(delta)
    traded = delta != 0
    assert np.isfinite(execution[traded]).all() and (execution[traded] > 0).all()
    trade_cash[traded] = delta[traded] * execution[traded]
    buys = np.maximum(trade_cash, 0).sum(axis=1)
    sells = -np.minimum(trade_cash, 0).sum(axis=1)
    gross = np.asarray(closing_values) - previous_value - trade_cash.sum(axis=1)
    cost = owner["cost"]
    net = gross - buys * (cost["buy_fee"] + cost["buy_slippage"])
    net -= sells * (cost["sell_fee"] + cost["sell_slippage"])
    denominator = np.where(previous_value == 0, 1.0, previous_value)
    checks = {
        "gross_pnl": (gross, trace["gross_pnl"]),
        "net_pnl": (net, result["pnl"]),
        "returns": (net / denominator, result["ret"]),
        "turnover": ((buys + sells) / denominator, result["turnover"]),
        "opening_value": (denominator, trace["opening_value"]),
        "buys": (buys, trace["buy_notional"]),
        "sells": (sells, trace["sell_notional"]),
    }
    errors = {}
    for name, (expected, actual) in checks.items():
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
        errors[name] = float(np.max(np.abs(expected - np.asarray(actual))))
    if not before_trade:
        assert delta[release, new] == 0 and delta[release + 1, new] < 0
        assert np.count_nonzero(delta[release]) == 0, "locked claim cannot finance purchases"
        locks = [r for r in result["locks"] if r["row"] == release and r["before"]]
        (lock,) = locks
        np.testing.assert_allclose(lock["value"], pending[release - 1].sum(), rtol=1e-12)
        np.testing.assert_allclose(lock["quantity"], incoming, rtol=1e-12)
    else:
        assert not result["locks"]
        assert before[conversion, new] > 0, "genuine existing free successor witness"
        assert delta[release, new] < 0, "prior genuine mark permits actual disposal"
    return {"dates": n, "assets": m, "event": symbols[old], "maximum_errors": errors}


if __name__ == "__main__":
    path = Path(sys.argv[1])
    report = verify(json.loads(path.read_text(encoding="utf-8")))
    path.with_suffix(".reference.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))
