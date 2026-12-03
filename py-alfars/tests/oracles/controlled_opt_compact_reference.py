"""CR161: retained accounting/SciPy anchors on compact production replay."""

import json
import sys
from pathlib import Path

import numpy as np
from benchmark_pinning_reference import verify as verify_pins
from controlled_opt_pinned_reference import verify as verify_pinned
from controlled_opt_reference import verify_accounting
from sklearn.covariance import LedoitWolf


def verify(data):
    if data["has_missing_styles"]:
        return verify_pinned(data)
    result = verify_accounting(data, require_pilot_witnesses=False)
    result["pure"] = [verify_pins(day) for day in data["pure"]]
    result["qp"] = [verify_pins(day) for day in data["qp"]]
    for day, diagnostic in zip(data["qp"], data["diagnostics"], strict=True):
        keys = day["return_asset_keys"]
        assert keys == data["assets"] == diagnostic["supported_asset_keys"]
        assert diagnostic["pinned_asset_keys"] == []
        assert diagnostic["style_values"] == day["z"]
        assert all(value is not None for value in diagnostic["realized_style_active"])
        returns = np.asarray(day["returns"]).reshape(60, len(keys))
        actual = np.asarray(day["covariance"]).reshape(len(keys), len(keys))
        np.testing.assert_allclose(
            actual, LedoitWolf().fit(returns).covariance_, rtol=0, atol=1e-10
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
