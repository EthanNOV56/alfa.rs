"""External SciPy/sklearn and NumPy checks of genuine CR150 exports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, minimize
from scipy.stats import rankdata
from sklearn.covariance import LedoitWolf


def quantile_positions(scores: np.ndarray) -> np.ndarray:
    """Independent same-row quantile book, including the defined sleeve residual."""
    values = np.asarray(scores, dtype=float)
    valid = np.isfinite(values)
    labels = np.full(len(values), -1)
    labels[valid] = np.floor(
        (rankdata(values[valid], method="average") - 1) * 5 / valid.sum()
    ).astype(int)
    assert set(labels[valid]) == set(range(5))
    positions = np.zeros(len(values))
    for label, sign in [(0, -1.0), (4, 1.0)]:
        indices = np.flatnonzero(labels == label)
        positions[indices] = sign / len(indices)
        positions[indices[-1]] = sign - sum(positions[i] for i in indices[:-1])
    return positions


def qp_reference(day: dict) -> dict:
    b = np.asarray(day["benchmark"])
    n = len(b)
    p = np.asarray(day["target_positions"])
    np.testing.assert_array_equal(p, quantile_positions(day["raw_scores"]))
    covariance = np.asarray(day["covariance"]).reshape(n, n)
    returns = np.asarray(day["returns"]).reshape(-1, n)
    expected_cov = LedoitWolf().fit(returns).covariance_
    np.testing.assert_allclose(covariance, expected_cov, rtol=1e-8, atol=1e-10)
    x = np.asarray(day["styles"]).reshape(n, 7)
    h = None if day["previous"] is None else np.asarray(day["previous"])
    size = n if h is None else 2 * n

    def objective(z):
        active = z[:n] - b
        return 1000 * (0.5 * active @ covariance @ active + 0.05 * np.sum((z[:n] - p) ** 2))

    def derivative(z):
        return 1000 * np.r_[covariance @ (z[:n] - b) + 0.1 * (z[:n] - p), np.zeros(size - n)]

    rows, lower, upper = [np.r_[np.ones(n), np.zeros(size - n)]], [1.0], [1.0]
    for group in sorted(set(day["industries"])):
        g = np.array([v == group for v in day["industries"]], dtype=float)
        rows.append(np.r_[g, np.zeros(size - n)])
        lower.append(g @ b - 0.02)
        upper.append(g @ b + 0.02)
    for style in x.T:
        rows.append(np.r_[style, np.zeros(size - n)])
        lower.append(style @ b - 0.10)
        upper.append(style @ b + 0.10)
    if h is not None:
        for i in range(n):
            for sign in (1, -1):
                row = np.zeros(size)
                row[i], row[n + i] = sign, -1
                rows.append(row)
                lower.append(-np.inf)
                upper.append(sign * h[i])
        rows.append(np.r_[np.zeros(n), np.ones(n)])
        lower.append(-np.inf)
        upper.append(0.2 - abs(1 - h.sum()))
    a, lo, hi = np.array(rows), np.array(lower), np.array(upper)
    constraints = [
        LinearConstraint(sparse.csr_matrix(a[:1]), lo[:1], hi[:1]),
        LinearConstraint(sparse.csr_matrix(a[1:]), lo[1:], hi[1:]),
    ]
    z0 = b if h is None else np.r_[b, np.abs(b - h)]
    result = minimize(
        objective,
        z0,
        jac=derivative,
        method="SLSQP",
        bounds=Bounds(np.zeros(size), np.r_[np.full(n, 0.05), np.full(size - n, np.inf)]),
        constraints=constraints,
        # The objective is scaled by 1000, so ftol's objective-change component
        # corresponds to 1e-13 in original units, not a certified error bound.
        # Independently check weights, objective and original constraints below.
        options={"ftol": 1e-10, "maxiter": 2000},
    )
    assert result.success, result.message
    np.testing.assert_allclose(day["weights"], result.x[:n], rtol=0, atol=1e-6)
    assert abs(day["objective"] - objective(result.x) / 1000) <= 1e-8

    def violation(weights):
        active = weights - b
        residuals = [
            0.0,
            abs(weights.sum() - 1),
            -weights.min(),
            weights.max() - 0.05,
            np.max(np.abs(x.T @ active)) - 0.10,
        ]
        for group in set(day["industries"]):
            mask = np.array([v == group for v in day["industries"]])
            residuals.append(abs(active[mask].sum()) - 0.02)
        if h is not None:
            residuals.append(0.5 * (np.abs(weights - h).sum() + abs(1 - h.sum())) - 0.10)
        return float(max(residuals))

    native_violation = violation(np.asarray(day["weights"]))
    reference_violation = violation(result.x[:n])
    assert native_violation <= 1e-8, native_violation
    assert reference_violation <= 1e-8, reference_violation
    return {
        "day": day["t"],
        "covariance_max_error": float(np.max(np.abs(covariance - expected_cov))),
        "weights_max_error": float(np.max(np.abs(result.x[:n] - day["weights"]))),
        "objective_error": abs(day["objective"] - objective(result.x) / 1000),
        "native_max_constraint_violation": native_violation,
        "reference_max_constraint_violation": reference_violation,
        "reference_solver": "SciPy SLSQP",
        "reference_iterations": int(result.nit),
    }


def verify_accounting(data: dict, *, require_pilot_witnesses: bool = True) -> dict:
    n, m = len(data["dates"]), len(data["assets"])
    close = np.array(data["close"]).reshape(n, m)
    execution = np.array(data["execution"]).reshape(n, m)
    state = np.array(data["states"]).reshape(n, m)
    parent = data["price_parent"]
    parent_close = np.array(parent["close"], dtype=float).reshape(-1, m)
    parent_execution = np.array(parent["execution"], dtype=float).reshape(-1, m)
    close_missing = np.array([v is not None for v in parent["close_missing"]]).reshape(-1, m)
    execution_missing = np.array([v is not None for v in parent["execution_missing"]]).reshape(
        -1, m
    )
    suspension = np.array(parent["whole_day"]).reshape(-1, m)
    first = parent["slice_start"]
    if require_pilot_witnesses:
        assert first > 0 and close_missing[first].any()
    for t in range(len(parent_close)):
        for i in range(m):
            if close_missing[t, i]:
                parent_close[t, i] = parent_close[t - 1, i] if t and suspension[t, i] else np.nan
            if execution_missing[t, i]:
                parent_execution[t, i] = (
                    parent_close[t - 1, i] if t and suspension[t, i] else np.nan
                )
    np.testing.assert_array_equal(parent["dates"][first:], data["dates"])
    np.testing.assert_array_equal(parent_close[first:], close)
    np.testing.assert_array_equal(parent_execution[first:], execution)
    trace = data["trace"]
    targets = np.array(trace["targets"]).reshape(n, m)
    positions = np.zeros((n, m))
    deltas = np.zeros((n, m))
    pnl, gross, returns, turnover = (np.zeros(n) for _ in range(4))
    cost = data["cost"]
    drift_direction_witnesses = 0
    for t in range(1, n):
        previous = positions[t - 1]
        equity = previous @ close[t - 1]
        capital = equity if equity != 0 else 1.0
        holding = previous * close[t - 1] / capital
        np.testing.assert_allclose(
            holding, np.array(trace["previous_weights"]).reshape(n, m)[t], rtol=1e-10, atol=1e-10
        )
        intent = targets[t] * capital / close[t - 1] - previous
        old_intent = targets[t] / close[t - 1] - previous
        limit = np.isin(state[t], ["LimitUp", "LimitDown"])
        drift_direction_witnesses += int(np.count_nonzero(limit & (intent * old_intent < 0)))
        blocked = (
            (state[t] == "Suspended")
            | ((state[t] == "LimitUp") & (intent > 0))
            | ((state[t] == "LimitDown") & (intent < 0))
        )
        budget = 1 - holding[blocked].sum()
        denominator = targets[t, ~blocked].sum()
        if denominator > 0 and budget > 0:
            deltas[t, ~blocked] = (
                targets[t, ~blocked] * budget / denominator * capital / close[t - 1, ~blocked]
                - previous[~blocked]
            )
        deltas[t, (state[t] == "LimitUp") & (deltas[t] > 0)] = 0
        deltas[t, (state[t] == "LimitDown") & (deltas[t] < 0)] = 0
        buys = np.maximum(deltas[t], 0) @ execution[t]
        sells = np.maximum(-deltas[t], 0) @ execution[t]
        gross[t] = previous @ (close[t] - close[t - 1]) + deltas[t] @ (close[t] - execution[t])
        pnl[t] = gross[t] - buys * (cost["buy_fee"] + cost["buy_slippage"])
        pnl[t] -= sells * (cost["sell_fee"] + cost["sell_slippage"])
        returns[t], turnover[t] = pnl[t] / capital, (buys + sells) / capital
        positions[t] = previous + deltas[t]
    for expected, actual in (
        (positions.ravel(), trace["positions"]),
        (deltas.ravel(), trace["deltas"]),
        (pnl, data["net_pnl"]),
        (gross, trace["gross_pnl"]),
        (returns, data["returns"]),
        (turnover, data["turnover"]),
    ):
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
    if require_pilot_witnesses:
        assert drift_direction_witnesses > 0, "need real drifted-capital directional limit witness"
    pure = np.asarray(data["pure_weights"]).reshape(n - 1, m, 7)
    pure_pnl = np.zeros((n, 7))
    pure_pnl[1:] = np.einsum("tij,ti->tj", pure, close[1:] / close[:-1] - 1)
    np.testing.assert_allclose(data["pure_pnl"], pure_pnl.ravel(), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        data["pure_cumulative"], pure_pnl.cumsum(axis=0).ravel(), rtol=1e-10, atol=1e-10
    )
    return {
        "dates": n,
        "assets": m,
        "accounting_max_error": float(np.max(np.abs(pnl - data["net_pnl"]))),
        "drift_direction_witnesses": drift_direction_witnesses,
        "qualification": data["qualification"],
    }


def verify(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    result = verify_accounting(data)
    result["qp"] = [qp_reference(day) for day in data["qp"]]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("witness", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.witness), indent=2, allow_nan=False))
