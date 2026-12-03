"""Independent SciPy solvers on genuine exported Data/Risk inputs (CR-158)."""

from __future__ import annotations

import json
import sys

import numpy as np
import scipy
from pure_style_portfolios_reference import verify as verify_pure
from scipy.optimize import Bounds, LinearConstraint, minimize


def verify(data: dict) -> dict:
    keys = data["asset_keys"]
    assert keys == sorted(set(keys))
    n = len(keys)
    z = np.asarray(data["z"], dtype=float).reshape(n, 7)
    support = np.flatnonzero(np.isfinite(z).all(axis=1))
    np.testing.assert_array_equal(support, data["supported"])
    pinned = np.setdiff1d(np.arange(n), support)
    reasons = np.asarray(data["missing_reasons"], dtype=object).reshape(n, 7)
    assert set(reasons[~np.isfinite(z)]) <= {
        "SourceMissing",
        "InsufficientHistory",
    }
    assert all(v is None for v in reasons[np.isfinite(z)])
    if data["kind"] == "pure":
        industry = np.asarray(data["industry"])
        names = sorted(set(industry[support]))
        full_names = data["industry_names"]
        compact = dict(data)
        for name in ["asset_keys", "industry", "q"]:
            compact[name] = [data[name][i] for i in support]
        for name in ["z", "raw", "weights"]:
            compact[name] = (
                np.asarray(data[name], dtype=float).reshape(n, 7)[support].ravel().tolist()
            )
        compact["industry_names"] = names
        full_exposure = np.asarray(data["industry_exposures"]).reshape(len(full_names), 7)
        compact["industry_exposures"] = full_exposure[
            [full_names.index(name) for name in names]
        ].ravel()
        np.testing.assert_array_equal(np.asarray(data["weights"]).reshape(n, 7)[pinned], 0)
        np.testing.assert_array_equal(np.asarray(data["q"])[pinned], 0)
        absent = [i for i, name in enumerate(full_names) if name not in names]
        np.testing.assert_array_equal(full_exposure[absent], 0)
        result = verify_pure(compact)
        result.update(pinned_assets=len(pinned), scipy=scipy.__version__, engine="GELSY")
        return result

    assert data["kind"] == "opt"
    b = np.asarray(data["benchmark"])
    p = np.asarray(data["target_positions"])
    covariance = np.asarray(data["covariance"]).reshape(len(support), len(support))
    h = None if data["previous"] is None else np.asarray(data["previous"])
    m = n if h is None else 2 * n

    def objective(v):
        active = v[:n] - b
        return float(
            0.5 * data["risk"] * active[support] @ covariance @ active[support]
            + 0.5 * data["rho"] * np.sum((v[:n] - p) ** 2)
            + data["penalty"] * np.sum(v[n:])
        )

    def gradient(v):
        active = v[:n] - b
        result = np.r_[
            data["rho"] * (v[:n] - p),
            np.full(m - n, data["penalty"]),
        ]
        result[support] += data["risk"] * (covariance @ active[support])
        return result

    equality = [np.r_[np.ones(n), np.zeros(m - n)]]
    targets = [1.0]
    for i in pinned:
        row = np.zeros(m)
        row[i] = 1.0
        equality.append(row)
        targets.append(b[i])
    rows, lo, hi = [], [], []
    for group in sorted(set(data["industry"])):
        row = np.asarray([v == group for v in data["industry"]], dtype=float)
        rows.append(np.r_[row, np.zeros(m - n)])
        lo.append(row @ b - data["industry_bound"])
        hi.append(row @ b + data["industry_bound"])
    for j in range(7):
        # Structural coefficients only: unknown rows cancel through the exact
        # pin equalities; this does not fill the missing exposure observations.
        row = np.zeros(m)
        row[support] = z[support, j]
        rows.append(row)
        lo.append(z[support, j] @ b[support] - data["style_bound"])
        hi.append(z[support, j] @ b[support] + data["style_bound"])
    if h is not None:
        for i in range(n):
            for sign in [1.0, -1.0]:
                row = np.zeros(m)
                row[i], row[n + i] = sign, -1.0
                rows.append(row)
                lo.append(-np.inf)
                hi.append(sign * h[i])
        rows.append(np.r_[np.zeros(n), np.ones(n)])
        lo.append(-np.inf)
        hi.append(2 * data["turnover"] - abs(1 - h.sum()))
    a, lower, upper = np.asarray(rows), np.asarray(lo), np.asarray(hi)
    eq, targets = np.asarray(equality), np.asarray(targets)
    initial = b if h is None else np.r_[b, np.abs(b - h)]
    result = minimize(
        objective,
        initial,
        jac=gradient,
        method="SLSQP",
        bounds=Bounds(np.zeros(m), np.r_[np.full(n, data["upper"]), np.full(m - n, np.inf)]),
        constraints=[LinearConstraint(eq, targets, targets), LinearConstraint(a, lower, upper)],
        options={"ftol": 1e-13, "maxiter": 1000},
    )
    assert result.success, result.message
    residual = max(
        0.0,
        float(np.max(np.abs(eq @ result.x - targets))),
        float(np.max(lower - a @ result.x)),
        float(np.max(a @ result.x - upper)),
        float(np.max(-result.x)),
        float(np.max(result.x[:n] - data["upper"])),
    )
    assert residual <= 1e-8, residual
    actual = np.asarray(data["weights"])
    native_vector = actual if h is None else np.r_[actual, np.abs(actual - h)]
    native_residual = max(
        0.0,
        float(np.max(np.abs(eq @ native_vector - targets))),
        float(np.max(lower - a @ native_vector)),
        float(np.max(a @ native_vector - upper)),
        float(np.max(-actual)),
        float(np.max(actual - data["upper"])),
    )
    assert native_residual <= 1e-8, native_residual
    np.testing.assert_allclose(data["objective"], objective(native_vector), atol=1e-12, rtol=0)
    np.testing.assert_allclose(actual, result.x[:n], atol=1e-6, rtol=0)
    np.testing.assert_array_equal(actual[pinned], b[pinned])
    np.testing.assert_allclose(data["objective"], objective(result.x), atol=1e-8, rtol=0)
    turnover = None if h is None else 0.5 * (np.abs(actual - h).sum() + abs(1 - h.sum()))
    if turnover is not None:
        np.testing.assert_allclose(data["one_way_turnover"], turnover, atol=1e-14, rtol=0)
    return {
        "assets": n,
        "supported": len(support),
        "pinned_assets": len(pinned),
        "pinned_trade_l1": None if h is None else float(np.abs(b[pinned] - h[pinned]).sum()),
        "maximum_weight_error": float(np.abs(actual - result.x[:n]).max()),
        "objective_error": abs(data["objective"] - objective(result.x)),
        "one_way_turnover": turnover,
        "residual": residual,
        "native_residual": native_residual,
        "engine": "SLSQP",
        "scipy": scipy.__version__,
    }


if __name__ == "__main__":
    print(json.dumps(verify(json.load(sys.stdin))))
