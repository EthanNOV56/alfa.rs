"""Independent dense position-tracking QP on genuine Data/Risk owners."""

import json
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

d = json.load(sys.stdin)
p = np.array(d["target_positions"])
b = np.array(d["benchmark"])
n = len(b)
C = np.array(d["covariance"]).reshape(n, n)
X = np.array(d["styles"]).reshape(n, d["style_count"])
h = None if d["previous"] is None else np.array(d["previous"])
m = n if h is None else 2 * n


def fun(z):
    a = z[:n] - b
    # Original objective units avoid the line-search roundoff observed with
    # the old 1000x multiplier. Acceptance remains independently checked.
    return (
        0.5 * d["risk"] * a @ C @ a
        + 0.5 * d["rho"] * sum((z[:n] - p) ** 2)
        + d["penalty"] * sum(z[n:])
    )


def jac(z):
    return np.r_[d["risk"] * C @ (z[:n] - b) + d["rho"] * (z[:n] - p), np.full(m - n, d["penalty"])]


rows = [np.r_[np.ones(n), np.zeros(m - n)]]
lo = [1.0]
hi = [1.0]
for group in sorted(set(d["industries"])):
    g = np.array([v == group for v in d["industries"]], dtype=float)
    rows.append(np.r_[g, np.zeros(m - n)])
    lo.append(g @ b - d["industry_bound"])
    hi.append(g @ b + d["industry_bound"])
for x in X.T:
    rows.append(np.r_[x, np.zeros(m - n)])
    lo.append(x @ b - d["style_bound"])
    hi.append(x @ b + d["style_bound"])
if h is not None:
    for i in range(n):
        row = np.zeros(m)
        row[i] = 1
        row[n + i] = -1
        rows.append(row)
        lo.append(-np.inf)
        hi.append(h[i])
        row = row.copy()
        row[i] = -1
        rows.append(row)
        lo.append(-np.inf)
        hi.append(-h[i])
    rows.append(np.r_[np.zeros(n), np.ones(n)])
    lo.append(-np.inf)
    hi.append(2 * d["turnover"] - abs(1 - sum(h)))
A = np.array(rows)
lo = np.array(lo)
hi = np.array(hi)
x0 = b if h is None else np.r_[b, np.abs(b - h)]
constraint = [LinearConstraint(A[:1], lo[:1], hi[:1]), LinearConstraint(A[1:], lo[1:], hi[1:])]
result = minimize(
    fun,
    x0,
    jac=jac,
    method="SLSQP",
    bounds=Bounds(np.zeros(m), np.r_[np.full(n, d["upper"]), np.full(m - n, np.inf)]),
    constraints=constraint,
    options={"ftol": 1e-13, "maxiter": 1000},
)
assert result.success, result.message
residual = max(
    0.0,
    np.max(lo - A @ result.x),
    np.max(A @ result.x - hi),
    np.max(-result.x),
    np.max(result.x[:n] - d["upper"]),
)
assert residual <= 1e-8, residual
print(
    json.dumps(
        {
            "weights": result.x[:n].tolist(),
            "objective": fun(result.x),
            "residual": residual,
            "iterations": int(result.nit),
        }
    )
)
