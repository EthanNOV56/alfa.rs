"""Independent full-axis QP reference on genuine projected owners (CR-168)."""

from __future__ import annotations

import json
import sys

import numpy as np
import scipy
from controlled_opt_reference import quantile_positions
from scipy.optimize import Bounds, LinearConstraint, lsq_linear, minimize
from scipy.sparse import csc_array, eye_array, hstack, vstack


def verify(data: dict) -> dict:
    assert data["parent"] == data["style_source"] == data["returns_parent"]
    assert data["returns_fingerprint"] == data["covariance_source"]
    keys = data["asset_keys"]
    assert keys == sorted(set(keys))
    n = len(keys)
    b = np.asarray(data["benchmark"])
    w = np.asarray(data["weights"])
    z = np.asarray(data["z"], dtype=float).reshape(n, 7)
    reasons = np.asarray(data["reasons"], dtype=object).reshape(n, 7)
    assert set(reasons[~np.isfinite(z)]) <= {"SourceMissing", "InsufficientHistory"}
    assert all(v is None for v in reasons[np.isfinite(z)])
    industry = np.asarray(data["industry"], dtype=object)
    known = np.array([v is not None for v in industry])
    eligible = np.zeros(n, dtype=bool)
    eligible[data["eligible"]] = True
    age = np.asarray(data["age_eligible"], dtype=bool)
    complete = np.isfinite(z).all(axis=1) & known
    support = np.flatnonzero(complete)
    np.testing.assert_array_equal(support, data["covariance_rows"])
    p = np.asarray(data["target_positions"], dtype=float)
    assert np.isfinite(p).all() and np.all(p[~eligible] == 0)
    raw = np.asarray(data["score_prices"], dtype=float)
    expected = quantile_positions(raw)
    np.testing.assert_array_equal(p, expected)
    previous = None if data["previous"] is None else np.asarray(data["previous"])
    held = [] if previous is None else np.flatnonzero(previous != 0).tolist()
    assert held == data["held"]
    assert np.all(b[~known] == 0)
    if previous is not None:
        assert np.all(previous[~known] == 0)
    variable = eligible & age & complete
    fixed = np.zeros(n)
    pinned = eligible & age & known & ~complete
    fixed[pinned] = b[pinned]
    assert np.all(fixed[~complete] == b[~complete])
    np.testing.assert_array_equal(w[~variable], fixed[~variable])
    # Compare the original benchmark bits to the genuine index owner, before
    # using them in any arithmetic. No renormalization is part of this solver.
    original = dict(zip(data["benchmark_keys"], data["benchmark_unit_weights"], strict=True))
    np.testing.assert_array_equal(
        b.view(np.uint64), np.array([original.get(k, 0.0) for k in keys]).view(np.uint64)
    )
    returns = np.asarray(data["returns"]).reshape(-1, len(support))
    centered = returns - returns.mean(axis=0)
    np.testing.assert_allclose(centered.ravel(), data["centered"], atol=1e-15, rtol=0)
    scale, diagonal = data["covariance_scale"], data["covariance_diagonal"]
    names = sorted(set(industry[known]))
    assert [name for name, _ in data["industry_active"]] == names
    assert [name for name, _ in data["style_active"]] == [
        "size",
        "nonlinear_size",
        "beta",
        "momentum",
        "residual_volatility",
        "liquidity",
        "book_to_price",
    ]
    exposure = np.zeros((len(names) + 7, n))
    bounds = np.r_[np.full(len(names), data["industry_bound"]), np.full(7, data["style_bound"])]
    for j, name in enumerate(names):
        exposure[j] = industry == name
    # These structural zero coefficients do not impute unknown observations:
    # the corresponding active weights were proved identically zero above.
    exposure[len(names) :, support] = z[support].T
    active = w - b
    active_exposure = exposure @ active
    traded = 0.0 if previous is None else np.abs(w - previous).sum()
    cash = 0.0 if previous is None else abs(1 - previous.sum())
    turnover = None if previous is None else 0.5 * (traded + cash)
    variance = scale * np.sum((centered @ active[support]) ** 2) + diagonal * np.sum(
        active[support] ** 2
    )
    objective = (
        0.5 * data["risk"] * variance
        + 0.5 * data["rho"] * np.sum((w - p) ** 2)
        + data["penalty"] * traded
    )
    residual = max(
        abs(w.sum() - 1),
        float(np.max(-w)),
        float(np.max(w - data["upper"])),
        float(np.max(np.abs(active_exposure) - bounds)),
        0.0,
    )
    if turnover is not None:
        residual = max(residual, turnover - data["turnover"])
        np.testing.assert_allclose(turnover, data["one_way_turnover"], atol=1e-14, rtol=0)
    assert residual <= data["tolerance"], residual
    np.testing.assert_allclose(objective, data["objective"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        active_exposure[: len(names)], [v for _, v in data["industry_active"]], atol=1e-14, rtol=0
    )
    np.testing.assert_allclose(
        active_exposure[len(names) :], [v for _, v in data["style_active"]], atol=1e-14, rtol=0
    )
    result = {
        "assets": n,
        "covariance_assets": len(support),
        "variable_assets": int(variable.sum()),
        "fixed_active_nonzero": int(np.count_nonzero(active[~variable])),
        "native_residual": residual,
        "objective_recompute_error": abs(objective - data["objective"]),
        "scipy": scipy.__version__,
        "reference": "NumPy full-axis constraints and compact quadratic",
    }
    if not data["solve_reference"]:
        assert previous is None and data["rho"] > 0
        # Recover independent duals from the full-objective gradient, without
        # importing the native solver's reduced coefficients or multipliers.
        gradient = data["rho"] * (w - p)
        gradient[support] += data["risk"] * (
            scale * centered.T @ (centered @ active[support]) + diagonal * active[support]
        )
        u = np.flatnonzero(variable)
        identity = eye_array(len(u), format="csc")
        jacobian = vstack(
            [-identity, identity, csc_array(exposure[:, u]), csc_array(-exposure[:, u])],
            format="csc",
        )
        signed = np.r_[
            -w[u], w[u] - data["upper"], active_exposure - bounds, -active_exposure - bounds
        ]
        near = signed >= -data["tolerance"]
        matrix = hstack([csc_array(np.ones((len(u), 1))), jacobian[near].T], format="csc")
        duals = lsq_linear(
            matrix,
            -gradient[u],
            bounds=(np.r_[-np.inf, np.zeros(int(near.sum()))], np.inf),
            tol=1e-14,
            lsmr_tol=1e-15,
            max_iter=300,
            lsmr_maxiter=10000,
        )
        assert duals.success, duals.message
        multipliers = np.zeros(len(signed))
        multipliers[near] = duals.x[1:]
        stationarity = gradient[u] + matrix @ duals.x
        squared_norm = float(stationarity @ stationarity)
        equality = float(w.sum() - 1)
        complementarity = multipliers * signed
        lower_bound = (
            objective
            + duals.x[0] * equality
            + float(complementarity.sum())
            - squared_norm / (2 * data["rho"])
        )
        gap = objective - lower_bound
        certificate = {
            "reference": "SciPy sparse KKT multipliers and full-objective lower bound",
            "capital_signed_residual": equality,
            "inequality_signed_residuals": signed.tolist(),
            "stationarity_maximum": float(np.max(np.abs(stationarity))),
            "stationarity_squared_euclidean_norm": squared_norm,
            "minimum_inequality_multiplier": float(multipliers.min()),
            "complementarity_maximum": float(np.max(np.abs(complementarity))),
            "objective_lower_bound": float(lower_bound),
            "signed_objective_gap": float(gap),
            "dual_iterations": int(duals.nit),
        }
        assert certificate["stationarity_maximum"] <= 1e-8, certificate
        assert certificate["minimum_inequality_multiplier"] >= 0, certificate
        assert certificate["complementarity_maximum"] <= 1e-8, certificate
        assert abs(gap) <= 1e-8, certificate
        result.update(certificate)
        return result
    # Full C covariance and full A decision variables form an independently
    # assembled small QP; production instead analytically eliminates fixed rows.
    covariance = scale * centered.T @ centered + diagonal * np.eye(len(support))
    m = n if previous is None else 2 * n

    def fun(v):
        a = v[:n] - b
        return float(
            0.5 * data["risk"] * (a[support] @ covariance @ a[support])
            + 0.5 * data["rho"] * np.sum((v[:n] - p) ** 2)
            + data["penalty"] * np.sum(v[n:])
        )

    def jac(v):
        a = v[:n] - b
        gradient = np.r_[data["rho"] * (v[:n] - p), np.full(m - n, data["penalty"])]
        gradient[support] += data["risk"] * (covariance @ a[support])
        return gradient

    rows = [np.r_[row, np.zeros(m - n)] for row in exposure]
    lower = (exposure @ b - bounds).tolist()
    upper = (exposure @ b + bounds).tolist()
    if previous is not None:
        for i in range(n):
            for sign in (1.0, -1.0):
                row = np.zeros(m)
                row[i], row[n + i] = sign, -1.0
                rows.append(row)
                lower.append(-np.inf)
                upper.append(sign * previous[i])
        rows.append(np.r_[np.zeros(n), np.ones(n)])
        lower.append(-np.inf)
        upper.append(2 * data["turnover"] - cash)
    lo = np.zeros(m)
    hi = np.r_[np.full(n, data["upper"]), np.full(m - n, np.inf)]
    lo[:n][~variable] = fixed[~variable]
    hi[:n][~variable] = fixed[~variable]
    start = b.copy()
    start[~variable] = fixed[~variable]
    start[variable] += (1 - start.sum()) / variable.sum()
    if previous is not None and data["turnover"] == 0:
        start = previous.copy()
    initial = start if previous is None else np.r_[start, np.abs(start - previous)]
    solved = minimize(
        fun,
        initial,
        jac=jac,
        method="SLSQP",
        bounds=Bounds(lo, hi),
        constraints=[
            LinearConstraint(np.r_[np.ones(n), np.zeros(m - n)][None], 1, 1),
            LinearConstraint(np.asarray(rows), lower, upper),
        ],
        options={"ftol": 1e-13, "maxiter": 1000},
    )
    assert solved.success, solved.message
    np.testing.assert_allclose(w, solved.x[:n], atol=1e-6, rtol=0)
    np.testing.assert_allclose(objective, fun(solved.x), atol=1e-8, rtol=0)
    result.update(
        reference="SciPy SLSQP full-axis QP",
        maximum_weight_error=float(np.max(np.abs(w - solved.x[:n]))),
        objective_error=abs(objective - fun(solved.x)),
    )
    return result


if __name__ == "__main__":
    print(json.dumps(verify(json.load(sys.stdin))))
