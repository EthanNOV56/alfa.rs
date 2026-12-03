"""SciPy pivoted-QR reference on exported genuine Data exposures (CR-149)."""

from __future__ import annotations

import json
import sys

import numpy as np
from scipy.linalg import lstsq


def verify(data: dict) -> dict:
    keys = data["asset_keys"]
    assert keys == sorted(set(keys))
    n = len(keys)
    z = np.asarray(data["z"], dtype=float).reshape(n, 7)
    raw = np.asarray(data["raw"], dtype=float).reshape(n, 7)
    industry = np.asarray(data["industry"])
    names = sorted(set(industry))
    assert names == data["industry_names"]
    d = (industry[:, None] == np.asarray(names)[None, :]).astype(float)
    x = np.column_stack((d, z))
    root_cap = np.exp((raw[:, 0] - raw[:, 0].max()) / 2)
    q = root_cap / root_cap.sum()
    np.testing.assert_allclose(q, data["q"], atol=1e-15, rtol=1e-14)
    b = np.sqrt(q)[:, None] * x
    targets = np.eye(x.shape[1])[:, -7:]
    # GELSY uses complete orthogonal factorization with column pivoting.
    # The native implementation uses a thin SVD, not this solver.
    y, _, rank, _ = lstsq(b.T, targets, cond=1e-12, lapack_driver="gelsy")
    assert rank == x.shape[1]
    expected = np.sqrt(q)[:, None] * y
    actual = np.asarray(data["weights"]).reshape(n, 7)
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(z.T @ actual, np.eye(7), atol=1e-9, rtol=0)
    np.testing.assert_allclose(d.T @ actual, 0, atol=1e-9, rtol=0)
    np.testing.assert_allclose(actual.sum(axis=0), 0, atol=1e-9, rtol=0)
    np.testing.assert_allclose(
        np.asarray(data["style_exposures"]).reshape(7, 7), z.T @ actual, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        np.asarray(data["industry_exposures"]).reshape(len(names), 7),
        d.T @ actual,
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_allclose(data["net"], actual.sum(axis=0), atol=1e-12, rtol=0)
    np.testing.assert_allclose(data["gross"], np.abs(actual).sum(axis=0), atol=1e-12, rtol=0)
    return {
        "assets": n,
        "industries": len(names),
        "portfolios": 7,
        "maximum_weight_error": float(np.abs(actual - expected).max()),
        "maximum_exposure_error": float(np.abs(x.T @ actual - targets).max()),
        "gross_weights": np.abs(actual).sum(axis=0).tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(verify(json.load(sys.stdin))))
