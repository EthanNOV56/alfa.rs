"""Exact serial/parallel exports and independent real-data pair correlations."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import spearmanr


@pytest.fixture(scope="module")
def root():
    path = os.environ.get("ALFARS_TEST_PARALLEL_OUTPUT")
    if not path:
        pytest.skip("requires the genuine CR-176 serial and parallel witnesses")
    return Path(path)


def test_parallel_consumers_exact(root):
    serial, parallel = (root / f"consumers-{workers}" for workers in (1, 8))
    files = sorted(p.name for p in serial.iterdir() if p.is_file())
    assert files == sorted(p.name for p in parallel.iterdir() if p.is_file())
    assert "native-model.json" in files
    assert "metadata.json" in files
    for name in files:
        assert (serial / name).read_bytes() == (parallel / name).read_bytes(), name


def test_parallel_correlation_scipy(root):
    source = Path(os.environ["ALFARS_TEST_RANKED_CATALOG_ORACLE_DIR"])
    metadata = json.loads((source / "metadata.json").read_text())
    columns = [
        np.fromfile(source / feature["values_file"], dtype="<f8")
        for feature in metadata["features"]
    ]
    report = json.loads((root / "parallel-correlation.json").read_text())
    assert report["peak_active"] > 1
    assert report["peak_grant"] <= report["cap"]
    for row in report["results"]:
        left, right = columns[row["left"]], columns[row["right"]]
        common = np.isfinite(left) & np.isfinite(right)
        assert int(common.sum()) == row["pairs"]
        expected = spearmanr(left[common], right[common]).statistic
        assert abs(expected - row["statistic"]) <= 1e-12


def test_parallel_feature_measurement(root):
    report = json.loads((root / "parallel-features.json").read_text())
    assert report["features"] == 13
    assert report["visited"] == list(range(13))
    assert report["peak_active"] <= report["peak_pending"] <= 16
    assert report["continuous_refills"] > 0
    assert report["peak_active"] > 1
    assert report["peak_grant"] <= report["cap"]
    assert report["finite_bits_masks_identity_exact"]
    assert report["idle_worker_stacks_charged"]
