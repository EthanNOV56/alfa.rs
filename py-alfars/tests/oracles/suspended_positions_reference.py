"""SciPy ranks and retained-observation accounting for suspension selection."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


def main():
    source = json.loads(Path(sys.argv[1]).read_text())
    result = json.loads(Path(sys.argv[2]).read_text())
    shape = (len(source["dates"]), len(source["symbols"]))
    scores = np.asarray(source["scores"], dtype=float).reshape(shape)
    states = np.asarray(source["states"]).reshape(shape)
    suspended = states == "Suspended"
    actual = np.asarray(result["weights"]).reshape(shape)
    expected = np.zeros(shape)
    formed = False
    for t in range(1, shape[0]):
        valid = np.isfinite(scores[t]) & ~suspended[t]
        labels = np.floor((rankdata(scores[t, valid]) - 1) * 5 / valid.sum())
        if len(np.unique(labels)) < 5:
            assert not formed
            continue
        formed = True
        row = np.zeros(valid.sum())
        row[labels == 0] = -1 / np.sum(labels == 0)
        row[labels == 4] = 1 / np.sum(labels == 4)
        expected[t, valid] = row
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
    assert np.all(actual[suspended] == 0)
    excluded = [
        {"date": source["dates"][t], "symbol": source["symbols"][i]}
        for t in range(1, shape[0])
        for i in np.flatnonzero(suspended[t])
    ]
    assert result["excluded"] == excluded
    unaffected = ~suspended.any(axis=1)
    unaffected[0] = False
    assert unaffected.any()
    np.testing.assert_allclose(
        actual[unaffected],
        np.asarray(source["weights"]).reshape(shape)[unaffected],
        atol=1e-12,
        rtol=0,
    )
    positions = np.asarray(result["positions"]).reshape(shape)
    delta = np.asarray(result["delta"]).reshape(shape)
    np.testing.assert_array_equal(delta[suspended], 0)
    mask = suspended[1:]
    np.testing.assert_array_equal(positions[1:][mask], positions[:-1][mask])
    assert np.any(positions[1:][mask] != 0)
    close = np.asarray(source["close"], dtype=float).reshape(shape)
    vwap = np.asarray(source["vwap"], dtype=float).reshape(shape)
    cost = source["cost"]
    marks = np.full(shape[1], np.nan)
    value = 0.0
    gross, net = [], []
    for t in range(shape[0]):
        quoted = np.isin(states[t], ["Normal", "LimitUp", "LimitDown"])
        marks[quoted] = close[t, quoted]
        held = positions[t] != 0
        assert np.all(np.isfinite(marks[held]))
        closing = np.dot(positions[t, held], marks[held])
        traded = delta[t] != 0
        amounts = delta[t, traded] * vwap[t, traded]
        fees = np.where(amounts > 0, cost["buy_fee"], cost["sell_fee"])
        slip = np.where(amounts > 0, cost["buy_slippage"], cost["sell_slippage"])
        pnl = closing - value - amounts.sum()
        gross.append(pnl)
        net.append(pnl - np.sum(np.abs(amounts) * (fees + slip)))
        value = closing
    book = source["booksize"]
    np.testing.assert_allclose(
        np.asarray(result["gross_pnl"]) / book, np.asarray(gross) / book, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        np.asarray(result["net_pnl"]) / book, np.asarray(net) / book, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(result["nav"], 1 + np.cumsum(net) / book, atol=1e-12, rtol=0)
    print(
        json.dumps(
            {
                "method": Path(sys.argv[1]).stem,
                "sessions": shape[0],
                "suspended_cells": int(suspended.sum()),
                "blocked_held_cells": result["blocked_held_cells"],
                "scipy_ranks": True,
                "retained_holding_accounting": True,
            }
        )
    )


if __name__ == "__main__":
    main()
