"""Public library calculation on genuine Data inputs, without admission."""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pytest
from test_lib_surface import _cr060_tushare_config

import alfars as al


def test_factor_library_candidate_real_calculation(tmp_path: Path) -> None:
    # Two actual Data registrations: FactorRun uses factor_1d, market uses stock_1d.
    # This config has no factor warehouse and never freezes an admission cohort.
    config = _cr060_tushare_config(tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            'open = "open",', 'open = "open", high = "high", low = "low",'
        ),
        encoding="utf-8",
    )
    lab = al.AlfarsLab.from_config(config)
    lab.set_cutoff(datetime.now(UTC))
    lab.set_data_range(date(2024, 6, 3), date(2024, 6, 7))
    lab.universe.define(name="library-csi300", base="hs300", exclude=[])
    source = next(
        s
        for s in lab.factor.catalog(readiness="ready")["sources"]
        if s["name"] == "alpha41"
        and lab.factor.definition(s["source_id"])["name"] == "technical.alpha41:root"
    )
    definition = lab.factor.definition(source["source_id"])
    candidate = lab.factor.candidate(
        source["source_id"], universe="library-csi300", direction="long"
    )
    alias = lab.factor.candidate(
        definition["definition_id"], universe="library-csi300", direction="long"
    )
    wire = json.loads(al.FactorReserveConfig(candidate).to_spec().inputs[0])
    assert wire == json.loads(al.FactorReserveConfig(alias).to_spec().inputs[0])
    assert candidate.expression == definition["expression"]
    assert candidate.tags == definition["source_ids"]
    assert wire["evidence"]["author"] == "alfars.factor-library"
    assert wire["evidence"]["version"] == definition["definition_id"]
    assert json.loads(wire["evidence"]["inspection_report"]) == definition["validation"]
    with pytest.raises(ValueError, match="direction"):
        lab.factor.candidate(source["source_id"], universe="library-csi300", direction="x")

    def run(value: al.FactorCandidate) -> al.Factor:
        reserved = lab.factor.reserve(value)
        assert lab.factor.reserve(value).factor_id == reserved.factor_id
        spec = al.FactorRunConfig(
            str(reserved.factor_id),
            value.expression,
            value.market,
            universe=value.universe,
            direction=value.direction,
        ).to_spec()
        task = lab.submit(al.TaskGraph(tasks=[spec], edges=[], version="v1"))
        result = lab.result(task)
        assert isinstance(result, al.Factor)
        assert result.datasets == ["factor_1d"]
        assert result.data_versions["factor_1d"]
        assert result.lag_sessions == 1
        return result

    actual = run(candidate)
    reverse = run(
        lab.factor.candidate(
            definition["definition_id"], universe="library-csi300", direction="reverse"
        )
    )
    # Honest component evidence: canonical raw Data fields, not alpha41 validation.
    components = {}
    for field in ("high", "low", "vwap"):
        components[field] = run(
            al.FactorCandidate(
                name=f"library-reference-{field}",
                expression=f"1d:{field}",
                evidence=al.GateEvidence(
                    definition_doc="src/data/canonical.rs",
                    inspection_report="src/data/tushare/source.rs",
                    code_id=wire["evidence"]["code_id"],
                    dependency_data=wire["evidence"]["dependency_data"],
                    version="canonical-daily-component",
                    author="factor-library-public-regression",
                ),
                universe=candidate.universe,
                direction="long",
            )
        )
    for other in [reverse, *components.values()]:
        assert other.dates == actual.dates
        assert other.instruments == actual.instruments
    assert actual.missing == reverse.missing
    observed = unavailable = 0
    values = [components[f].values for f in ("high", "low", "vwap")]
    masks = [components[f].missing for f in ("high", "low", "vwap")]
    for t, row in enumerate(actual.missing):
        for i, reason in enumerate(row):
            reasons = {mask[t][i] for mask in masks} - {None}
            if reasons:
                assert len(reasons) == 1 and reason == next(iter(reasons))
                assert math.isnan(actual.values[t, i])
                assert math.isnan(reverse.values[t, i])
                unavailable += 1
            else:
                assert reason is None
                # Original alpha101 equation, technical.md alpha41; no epsilon.
                high, low, vwap = (float(value[t, i]) for value in values)
                expected = math.sqrt(high * low) - vwap
                assert math.isclose(actual.values[t, i], expected, rel_tol=0.0, abs_tol=1e-12)
                assert reverse.values[t, i] == -actual.values[t, i]
                observed += 1
    assert observed > 0 and unavailable > 0
    assert np.isnan(actual.values[0]).all()  # Existing one-session lag.
    print(f"alpha41: {observed} observed, {unavailable} unavailable; axes={actual.values.shape}")
