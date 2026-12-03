"""Independent statistics and predictions from the genuine CR-162 native export."""

import json
import os
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pytest
from scipy.stats import spearmanr


def _as_epoch_day(value: int | str) -> int:
    if isinstance(value, str):
        return (date.fromisoformat(value) - date(1970, 1, 1)).days
    return int(value)


@pytest.fixture(scope="module")
def witness():
    location = os.environ.get("ALFARS_TEST_RANKED_CATALOG_ORACLE_DIR")
    if not location:
        pytest.skip("requires the genuine ranked native consumer export")
    root = Path(location)
    metadata = json.loads((root / "metadata.json").read_text())
    native = json.loads((root / "native-model.json").read_text())
    shape = (len(metadata["dates"]), len(metadata["instruments"]))

    def plane(name, dtype):
        result = np.fromfile(root / name, dtype=dtype)
        assert result.size == np.prod(shape)
        return result.reshape(shape)

    factors = [
        (plane(f["values_file"], "<f8"), plane(f["missing_file"], "u1"))
        for f in metadata["features"]
    ]
    participation = plane(metadata["participation_file"], "u1")
    outside = participation == 0
    outside[1:] |= participation[:-1] == 0
    outside[0] |= ~np.asarray(metadata["previous_participation"], dtype=bool)
    for values, missing in factors:
        np.testing.assert_array_equal(np.isfinite(values), missing == 0)
        np.testing.assert_array_equal(missing == 4, outside)
    raw = {}
    for field, declaration in metadata["raw_fields"].items():
        raw[field] = (
            plane(declaration["values_file"], "<f8"),
            plane(declaration["missing_file"], "u1"),
        )
    close, cm = raw["close"]
    previous, pm = raw["prev_close"]
    valid = ~outside & (cm == 0) & (pm == 0) & (close > 0) & (previous > 0)
    labels = np.full(shape, np.nan)
    labels[valid] = close[valid] / previous[valid] - 1
    first = metadata["first_row"]
    native_labels = np.asarray(native["labels"], dtype=float).reshape(-1, shape[1])[first:]
    np.testing.assert_allclose(native_labels, labels, atol=1e-12, rtol=0)
    assert native["dates"][first:] == metadata["dates"]
    assert native["instruments"] == metadata["instruments"]
    summary = native["selection"]
    assert metadata["plan_id"] == summary["plan_id"]
    assert summary["plan_id"].startswith("catalog-research-v1-")
    assert summary["origin"] == "experimental_unadmitted_catalog"
    assert metadata["selected_definition_ids"] == [d["definition_id"] for d in summary["selected"]]
    return metadata, native, factors, labels


def test_ranked_catalog_selection_reference(witness):
    metadata, native, factors, labels = witness
    summary = native["selection"]
    dates = np.asarray(metadata["dates"])
    fit = dates <= summary["selection_window"]["end"]
    comparisons = []
    for selected, (values, _) in zip(summary["selected"], factors, strict=True):
        daily = []
        for x, y in zip(values[fit], labels[fit], strict=True):
            mask = np.isfinite(x) & np.isfinite(y)
            if mask.sum() >= 20 and np.ptp(x[mask]) > 0 and np.ptp(y[mask]) > 0:
                daily.append(spearmanr(x[mask], y[mask]).statistic)
        assert len(daily) == selected["ic_dates"]
        assert np.isfinite(values[fit]).sum() == selected["finite_cells"]
        np.testing.assert_allclose(np.mean(daily), selected["mean_rank_ic"], atol=1e-12, rtol=0)
        for peer, _ in factors[: len(comparisons)]:
            mask = np.isfinite(values[fit]) & np.isfinite(peer[fit])
            correlation = spearmanr(values[fit][mask], peer[fit][mask]).statistic
            assert abs(correlation) < 0.70
        comparisons.append(selected["definition_id"])
    assert len(summary["selected"]) + len(summary["excluded"]) == len(summary["pool"]) == 3


def test_ranked_catalog_native_predictions(witness):
    metadata, native, factors, _ = witness
    dates = np.asarray(metadata["dates"])
    x = np.stack([v for v, _ in factors], axis=-1)
    masks = np.stack([m for _, m in factors])
    reasons = np.full(x.shape[:2], None, dtype=object)
    reasons[~np.isfinite(x).any(axis=-1)] = "Missing"
    reasons[np.any(masks == 4, axis=0)] = "NotInUniverse"
    reasons[np.any(masks == 2, axis=0)] = "NotTradable"
    actual = np.asarray(native["values"], dtype=float).reshape(-1, x.shape[1])[
        metadata["first_row"] :
    ]
    actual_missing = np.asarray(native["missing"], dtype=object).reshape(-1, x.shape[1])[
        metadata["first_row"] :
    ]
    for index, window in enumerate(native["windows"]):
        tr_start = _as_epoch_day(window["training_start"])
        tr_end = _as_epoch_day(window["training_end"])
        inf_start = _as_epoch_day(window["inference_start"])
        inf_end = _as_epoch_day(window["inference_end"])
        assert tr_end < inf_start
        model = lgb.Booster(model_str=window["model_text"])
        infer = (dates >= inf_start) & (dates <= inf_end)
        predicted = model.predict(x[infer].reshape(-1, x.shape[-1]), num_threads=1).reshape(
            x[infer].shape[:2]
        )
        predicted[reasons[infer] != None] = np.nan
        np.testing.assert_allclose(actual[infer], predicted, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(actual_missing[infer], reasons[infer])
        if index == 0:
            fit = (dates >= tr_start) & (dates <= tr_end)
            predicted = model.predict(x[fit].reshape(-1, x.shape[-1]), num_threads=1).reshape(
                x[fit].shape[:2]
            )
            predicted[reasons[fit] != None] = np.nan
            assert native["fitted_dates"] == dates[fit].tolist()
            np.testing.assert_allclose(
                np.asarray(native["fitted_values"], dtype=float).reshape(predicted.shape),
                predicted,
                atol=1e-12,
                rtol=0,
            )
            np.testing.assert_array_equal(
                np.asarray(native["fitted_missing"], dtype=object).reshape(predicted.shape),
                reasons[fit],
            )


def test_ranked_catalog_benchmark_reference(witness, monkeypatch):
    import test_strat_factor_benchmarks as reference

    metadata, native, factors, labels = witness
    epoch = date(1970, 1, 1)
    selection = native["selection"]["selection_window"]
    inference = metadata["inference_window"]
    monkeypatch.setattr(
        reference, "FIT", tuple(epoch + timedelta(days=selection[k]) for k in ("start", "end"))
    )
    monkeypatch.setattr(
        reference,
        "INFERENCE",
        tuple(epoch + timedelta(days=inference[k]) for k in ("start", "end")),
    )
    expected, missing, windows, _ = reference._reference(metadata["dates"], factors, labels)
    first = metadata["first_row"]
    codes = np.asarray([None, "Missing", "NotTradable", "Zero", "NotInUniverse"], dtype=object)
    for prefix, method in [("equal", "equal_weight"), ("ic", "ic_weighted")]:
        actual = np.asarray(native[f"{prefix}_values"], dtype=float).reshape(-1, labels.shape[1])[
            first:
        ]
        masks = np.asarray(native[f"{prefix}_missing"], dtype=object).reshape(-1, labels.shape[1])[
            first:
        ]
        np.testing.assert_allclose(actual, expected[method], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(masks, codes[missing[method]])
        for observed, computed in zip(native[f"{prefix}_summary"]["windows"], windows, strict=True):
            for key in ("training_start", "training_end", "inference_start", "inference_end"):
                assert _as_epoch_day(observed[key]) == _as_epoch_day(computed[key])
            weights = (
                np.full(len(factors), 1 / len(factors))
                if prefix == "equal"
                else computed["weights"]
            )
            np.testing.assert_allclose(observed["weights"], weights, atol=1e-12, rtol=0)
