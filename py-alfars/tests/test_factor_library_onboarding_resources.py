"""Reopen the retained genuine failed cohort; never change its original store."""

from __future__ import annotations

import gc
import json
import os
import shutil
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import pytest

import alfars as al


def test_factor_library_onboarding_resource_revision(tmp_path: Path) -> None:
    configured = os.environ.get("ALFARS_TEST_ONBOARDING_CONFIG")
    if not configured:
        pytest.skip("requires the retained genuine packaging-failure cohort")
    original_config = Path(configured)
    text = original_config.read_text(encoding="utf-8")
    config = tomllib.loads(text)
    original = json.loads(original_config.with_name("plan.json").read_text(encoding="utf-8"))
    old_id = original["plan_id"]
    warehouse = tmp_path / "warehouse"
    shutil.copytree(config["factor_warehouse"]["root"], warehouse)
    copy_config = tmp_path / "research.toml"
    copy_config.write_text(
        text.replace(config["factor_warehouse"]["root"], warehouse.as_posix()), encoding="utf-8"
    )

    def open_lab() -> al.AlfarsLab:
        lab = al.AlfarsLab.from_config(copy_config)
        lab.set_cutoff(datetime(2026, 9, 27, tzinfo=UTC))
        lab.universe.define(name="hs300_python", base="hs300", exclude=[])
        return lab

    lab = open_lab()
    status = lab.factor.onboarding_status(old_id)
    assert status["status"] == "paused" and status["completed_candidates"] == 0
    assert status["warehouse_batch_id"] is None
    for chunk, cap in [(0, 16 << 30), (16, 4 << 30), (16, 0)]:
        with pytest.raises(Exception, match="positive chunk and increased ceiling"):
            lab.factor.revise_onboarding_resources(
                old_id, chunk_size=chunk, max_allocation_bytes=cap
            )
    drifted = open_lab()
    drifted.set_cutoff(datetime(2026, 9, 28, tzinfo=UTC))
    with pytest.raises(Exception, match="cutoff or generation changed"):
        drifted.factor.revise_onboarding_resources(
            old_id, chunk_size=16, max_allocation_bytes=16 << 30
        )
    del drifted
    revised = lab.factor.revise_onboarding_resources(
        old_id, chunk_size=16, max_allocation_bytes=16 << 30
    )
    assert revised["plan_id"] != old_id
    assert revised["resources"]["max_allocation_bytes"] == 16 << 30
    assert revised["resources"]["chunk_size"] == 16
    # Compare all public financial declarations, not selected fields only.
    normalized = json.loads(json.dumps(revised))
    normalized["plan_id"] = original["plan_id"]
    normalized["resources"]["max_allocation_bytes"] = original["resources"]["max_allocation_bytes"]
    normalized["resources"]["chunk_size"] = original["resources"]["chunk_size"]
    for old, new in zip(original["candidates"], normalized["candidates"], strict=True):
        assert old["checkpoint_key"] != new["checkpoint_key"]
        new["checkpoint_key"] = old["checkpoint_key"]
    assert normalized == original
    previous_lab = id(lab)
    del lab
    # Lab's workstation namespaces hold a cycle back to their Lab. A real
    # process restart releases this lease; explicitly collect it in this
    # same-process restart test before opening the second materializer.
    gc.collect()
    assert all(id(obj) != previous_lab for obj in gc.get_objects())

    reopened = open_lab()
    assert (
        reopened.factor.revise_onboarding_resources(
            old_id, chunk_size=16, max_allocation_bytes=16 << 30
        )
        == revised
    )
    old_status = reopened.factor.onboarding_status(old_id)
    assert old_status["status"] == "paused"
    assert any(
        f["stage"] == "superseded_plan" and revised["plan_id"] in f["cause"]
        for f in old_status["failures"]
    )
    assert reopened.factor.onboarding_status(revised["plan_id"])["status"] == "planned"
    with pytest.raises(Exception, match="not the active frozen family"):
        reopened.factor.onboard(old_id)
    with pytest.raises(Exception, match="retry differs"):
        reopened.factor.revise_onboarding_resources(
            old_id, chunk_size=8, max_allocation_bytes=16 << 30
        )
    # The operational warehouse remains the original, paused, authoritative run.
    untouched = al.AlfarsLab.from_config(original_config)
    untouched_status = untouched.factor.onboarding_status(old_id)
    assert untouched_status == status
    print(f"real resource revision: {len(revised['candidates'])} exact hypotheses; reopen/retry")


def test_factor_library_onboarding_resource_restart() -> None:
    """Resume the saved isolated fixture without repeating its completed first phase."""
    configured = os.environ.get("ALFARS_TEST_ONBOARDING_RESTART_CONFIG")
    original_config = os.environ.get("ALFARS_TEST_ONBOARDING_CONFIG")
    if not configured or not original_config:
        pytest.skip("requires a retained genuine resource-revision fixture")
    original = json.loads(Path(original_config).with_name("plan.json").read_text(encoding="utf-8"))
    # Confirm the teardown issue independently of financial observations.
    gc.disable()
    try:
        prior_wrapper = al.AlfarsLab.from_config(configured)
        identity = id(prior_wrapper)
        assert gc.is_tracked(prior_wrapper)
        del prior_wrapper
        assert any(id(obj) == identity for obj in gc.get_objects())
        gc.collect()
        assert all(id(obj) != identity for obj in gc.get_objects())
    finally:
        gc.enable()
    lab = al.AlfarsLab.from_config(configured)
    lab.set_cutoff(datetime(2026, 9, 27, tzinfo=UTC))
    lab.universe.define(name="hs300_python", base="hs300", exclude=[])
    revised = lab.factor.revise_onboarding_resources(
        original["plan_id"], chunk_size=16, max_allocation_bytes=16 << 30
    )
    normalized = json.loads(json.dumps(revised))
    normalized["plan_id"] = original["plan_id"]
    normalized["resources"]["max_allocation_bytes"] = original["resources"]["max_allocation_bytes"]
    normalized["resources"]["chunk_size"] = original["resources"]["chunk_size"]
    for new, old in zip(normalized["candidates"], original["candidates"], strict=True):
        assert new["checkpoint_key"] != old["checkpoint_key"]
        new["checkpoint_key"] = old["checkpoint_key"]
    assert normalized == original
    old_status = lab.factor.onboarding_status(original["plan_id"])
    assert any(
        f["stage"] == "superseded_plan" and revised["plan_id"] in f["cause"]
        for f in old_status["failures"]
    )
    new_status = lab.factor.onboarding_status(revised["plan_id"])
    assert new_status["status"] == "planned" and new_status["completed_candidates"] == 0
    with pytest.raises(Exception, match="not the active frozen family"):
        lab.factor.onboard(original["plan_id"])
    with pytest.raises(Exception, match="retry differs"):
        lab.factor.revise_onboarding_resources(
            original["plan_id"], chunk_size=8, max_allocation_bytes=16 << 30
        )
    untouched = al.AlfarsLab.from_config(original_config)
    untouched_status = untouched.factor.onboarding_status(original["plan_id"])
    assert untouched_status["status"] == "paused"
    assert untouched_status["completed_candidates"] == 0
    assert not any(f["stage"] == "superseded_plan" for f in untouched_status["failures"])
    print(
        f"real restart continuation: {len(revised['candidates'])} exact hypotheses; old store intact"
    )
