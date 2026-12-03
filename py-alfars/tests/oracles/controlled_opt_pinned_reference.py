"""CR159 compact covariance, target pins, actual holdings and unknown exposures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from benchmark_pinning_reference import verify as verify_pins
from controlled_opt_reference import quantile_positions, verify_accounting
from sklearn.covariance import LedoitWolf


def verify(data: dict) -> dict:
    result = verify_accounting(data, require_pilot_witnesses=False)
    result["pure"] = [verify_pins(pure) for pure in data["pure"]]
    result["qp"] = [verify_pins(day) for day in data["qp"]]
    n, m = len(data["dates"]), len(data["assets"])
    close = np.asarray(data["close"]).reshape(n, m)
    positions = np.asarray(data["trace"]["positions"]).reshape(n, m)
    covariance_errors = []
    unavailable_cells = 0
    for row, (day, diagnostic, pure) in enumerate(
        zip(data["qp"], data["diagnostics"], data["pure"], strict=True), 1
    ):
        support = np.asarray(day["supported"])
        keys = [data["assets"][i] for i in support]
        np.testing.assert_array_equal(day["return_asset_keys"], keys)
        sources = diagnostic["risk_sources"]
        np.testing.assert_array_equal(sources["return_asset_keys"], keys)
        np.testing.assert_array_equal(diagnostic["supported_asset_keys"], keys)
        expected_pins = [key for key in data["assets"] if key not in keys]
        np.testing.assert_array_equal(diagnostic["pinned_asset_keys"], expected_pins)
        assert diagnostic["style_values"] == day["z"] == pure["z"]
        assert diagnostic["style_missing_reasons"] == day["missing_reasons"]
        assert sources["return_dates"] == day["return_dates"]
        assert sources["suspension_derived_returns"] == day["return_flags"]
        assert len(day["return_flags"]) == len(keys) * len(day["return_dates"])
        assert len(day["return_dates"]) == 60
        assert day["return_dates"][-1] < data["dates"][row]
        returns = np.asarray(day["returns"]).reshape(60, len(keys))
        expected_covariance = LedoitWolf().fit(returns).covariance_
        actual_covariance = np.asarray(day["covariance"]).reshape(len(keys), len(keys))
        np.testing.assert_allclose(actual_covariance, expected_covariance, rtol=1e-8, atol=1e-10)
        covariance_errors.append(float(np.max(np.abs(actual_covariance - expected_covariance))))
        np.testing.assert_array_equal(
            day["target_positions"], quantile_positions(day["raw_scores"])
        )
        z = np.asarray(day["z"], dtype=float).reshape(m, 7)
        mark = positions[row] * close[row]
        weights = mark / mark.sum() if mark.sum() != 0 else np.zeros(m)
        np.testing.assert_allclose(diagnostic["realized_weights"], weights, rtol=1e-10, atol=1e-10)
        # Check exact missing-key decisions from the exported original native
        # closing weights; external recurrence above independently bounds them.
        active = np.asarray(diagnostic["realized_weights"]) - day["benchmark"]
        for j in range(7):
            unavailable = [
                data["assets"][i] for i in range(m) if not np.isfinite(z[i, j]) and active[i] != 0
            ]
            assert diagnostic["realized_style_unavailable_asset_keys"][j] == unavailable
            if unavailable:
                assert diagnostic["realized_style_active"][j] is None
                unavailable_cells += len(unavailable)
            else:
                measured = np.isfinite(z[:, j])
                expected = active[measured] @ z[measured, j]
                np.testing.assert_allclose(
                    diagnostic["realized_style_active"][j], expected, rtol=1e-10, atol=1e-10
                )
        for group in sorted(set(day["industry"])):
            expected = sum(active[i] for i in range(m) if day["industry"][i] == group)
            np.testing.assert_allclose(
                diagnostic["realized_industry_active"][group], expected, rtol=1e-10, atol=1e-10
            )
    assert unavailable_cells > 0
    result.update(
        covariance_max_errors=covariance_errors, unavailable_contributions=unavailable_cells
    )
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            verify(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))),
            indent=2,
            allow_nan=False,
        )
    )
