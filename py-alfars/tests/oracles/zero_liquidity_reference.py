"""Independent empirical clipping and standardization on genuine suspended observations."""

import json
import sys

import numpy as np


def verify(data):
    n = len(data["symbols"])
    raw = np.asarray(data["raw"], dtype=float).reshape(n, 7)
    values = np.asarray(data["values"], dtype=float).reshape(n, 7)
    peers = raw[np.asarray(data["population"]), 5]
    peers = peers[np.isfinite(peers)]
    q = data["quantile"]
    lo = np.quantile(peers, q, method="lower")
    hi = np.quantile(peers, 1 - q, method="higher")
    bounded = np.clip(peers, lo, hi)
    expected = (lo - bounded.mean()) / bounded.std(ddof=1)
    window = data["lookback"]
    turnover = np.asarray(data["turnover"], dtype=float).reshape(-1, n)[-window:]
    missing = np.asarray([reason is not None for reason in data["missing"]]).reshape(-1, n)[
        -window:
    ]
    whole_day = np.asarray(data["whole_day"], dtype=bool).reshape(-1, n)
    before = np.asarray(data["before_listing"], dtype=bool).reshape(-1, n)[-window:]
    qualified = (
        (turnover == 0).all(axis=0) & ~missing.any(axis=0) & ~before.any(axis=0) & whole_day[-1]
    )
    np.testing.assert_array_equal(qualified, data["clipped"])
    assert qualified.any() and np.isnan(raw[qualified, 5]).all()
    np.testing.assert_allclose(values[qualified, 5], expected, atol=1e-10, rtol=1e-10)
    finite = np.isfinite(raw[:, 5])
    np.testing.assert_allclose(
        values[finite, 5],
        (np.clip(raw[finite, 5], lo, hi) - bounded.mean()) / bounded.std(ddof=1),
        atol=1e-10,
        rtol=1e-10,
    )
    return {
        "assets": n,
        "treated": np.asarray(data["symbols"])[qualified].tolist(),
        "raw_lower_bound": float(lo),
        "standardized_lower_bound": float(expected),
        "positive_turnover_exposures_checked": int(finite.sum()),
    }


if __name__ == "__main__":
    print(json.dumps(verify(json.load(sys.stdin)), allow_nan=False))
