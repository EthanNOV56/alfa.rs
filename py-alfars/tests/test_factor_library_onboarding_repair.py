"""Repair a copied genuine failed cohort, then interrupt and reopen execution."""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import pytest

import alfars as al


def test_factor_library_onboarding_execution_repair(tmp_path: Path) -> None:
    configured = os.environ.get("ALFARS_TEST_ONBOARDING_EXECUTION_REPAIR_CONFIG")
    if not configured:
        pytest.skip("requires the genuine CR-135 paused formation cohort")
    source_config = Path(configured)
    text = source_config.read_text(encoding="utf-8")
    original_root = Path(tomllib.loads(text)["factor_warehouse"]["root"])
    warehouse = tmp_path / "warehouse"

    # The warehouse requires exclusive ownership of filesystem objects,
    # including immutable artifacts. Copy files rather than hard-linking them.
    shutil.copytree(original_root, warehouse)
    config = tmp_path / "factor-warehouse.toml"
    config.write_text(
        text.replace(original_root.as_posix(), warehouse.as_posix()), encoding="utf-8"
    )
    old = json.loads(source_config.with_name("repaired-plan.json").read_text(encoding="utf-8"))
    original_heads = {
        p.relative_to(warehouse): p.read_bytes() for p in warehouse.glob("checkpoints/*/*/head")
    }

    def open_lab() -> al.AlfarsLab:
        lab = al.AlfarsLab.from_config(config)
        lab.set_cutoff(datetime(2026, 9, 27, tzinfo=UTC))
        lab.universe.define(name="hs300_python", base="hs300", exclude=[])
        return lab

    lab = open_lab()
    before = lab.factor.onboarding_status(old["plan_id"])
    assert before["status"] == "paused" and before["failures"]
    assert before["completed_candidates"] > 0
    repaired = lab.factor.repair_onboarding_execution(old["plan_id"])
    normalized = json.loads(json.dumps(repaired))
    normalized["plan_id"] = old["plan_id"]
    for prior, successor in zip(old["candidates"], normalized["candidates"], strict=True):
        assert prior["checkpoint_key"] != successor["checkpoint_key"]
        successor["checkpoint_key"] = prior["checkpoint_key"]
    assert normalized == old
    status = lab.factor.onboarding_status(repaired["plan_id"])
    assert status["completed_candidates"] == 0 and status["warehouse_batch_id"] is None
    with pytest.raises(Exception, match="not the active frozen family"):
        lab.factor.onboard(old["plan_id"])
    del lab
    gc.collect()
    reopened = open_lab()
    assert reopened.factor.repair_onboarding_execution(old["plan_id"]) == repaired
    assert reopened.factor.onboarding_status(repaired["plan_id"])["completed_candidates"] == 0
    changes = []
    for relative, original in original_heads.items():
        assert (original_root / relative).read_bytes() == original
        if (warehouse / relative).read_bytes() != original:
            changes.append(relative)
    assert len(changes) == 1
    print(f"REAL_EXECUTION_REPAIR roster={len(repaired['candidates'])} fresh_completions=0")


def test_factor_library_onboarding_declaration_repair(tmp_path: Path) -> None:
    configured = os.environ.get("ALFARS_TEST_ONBOARDING_REPAIR_CONFIG")
    if not configured:
        pytest.skip("requires the genuine two-completion CR-131 failure")
    source_config = Path(configured)
    text = source_config.read_text(encoding="utf-8")
    settings = tomllib.loads(text)
    original_root = Path(settings["factor_warehouse"]["root"])
    warehouse = tmp_path / "warehouse"
    shutil.copytree(original_root, warehouse)
    config = tmp_path / "factor-warehouse.toml"
    config.write_text(
        text.replace(original_root.as_posix(), warehouse.as_posix()), encoding="utf-8"
    )
    old = json.loads(source_config.with_name("revised-plan.json").read_text(encoding="utf-8"))
    original_heads = {
        p.relative_to(warehouse): p.read_bytes() for p in warehouse.glob("checkpoints/*/*/head")
    }

    def open_lab() -> al.AlfarsLab:
        lab = al.AlfarsLab.from_config(config)
        lab.set_cutoff(datetime(2026, 9, 27, tzinfo=UTC))
        lab.universe.define(name="hs300_python", base="hs300", exclude=[])
        return lab

    lab = open_lab()
    repaired = lab.factor.repair_onboarding_declaration(old["plan_id"])
    normalized = json.loads(json.dumps(repaired))
    normalized["plan_id"] = old["plan_id"]
    for before, after in zip(old["candidates"], normalized["candidates"], strict=True):
        assert before["checkpoint_key"] != after["checkpoint_key"]
        after["checkpoint_key"] = before["checkpoint_key"]
    assert normalized == old
    (tmp_path / "repaired-plan.json").write_text(json.dumps(repaired), encoding="utf-8")
    assert lab.factor.onboarding_status(repaired["plan_id"])["completed_candidates"] == 0
    with pytest.raises(Exception, match="not the active frozen family"):
        lab.factor.onboard(old["plan_id"])
    with pytest.raises(Exception, match="not the unpublished CR-131 declaration defect"):
        lab.factor.repair_onboarding_declaration(repaired["plan_id"])
    del lab
    gc.collect()

    child = """
import json, sys
from datetime import UTC, datetime
import alfars as al
lab = al.AlfarsLab.from_config(sys.argv[1])
lab.set_cutoff(datetime(2026, 9, 27, tzinfo=UTC))
lab.universe.define(name='hs300_python', base='hs300', exclude=[])
print(json.dumps(lab.factor.onboard(sys.argv[2])), flush=True)
"""
    # Real interruption after the three previously failing candidates. This
    # preserves the frozen chunk size and exercises durable restart, without
    # running all sixteen candidates just to test this correction.
    required = {c["checkpoint_key"] for c in repaired["candidates"][:3]}
    with (tmp_path / "execution.log").open("w", encoding="utf-8") as output:
        process = subprocess.Popen(
            [sys.executable, "-c", child, str(config), repaired["plan_id"]],
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        deadline = time.monotonic() + 1800
        try:
            while time.monotonic() < deadline:
                completed = set()
                for path in warehouse.glob("checkpoints/*/*/head"):
                    if path.parent.name not in required:
                        continue
                    try:
                        head = json.loads(path.read_bytes())
                    except (OSError, json.JSONDecodeError):
                        continue
                    if head["state"]["artifact_kind"] == "factor-onboarding-candidate":
                        completed.add(path.parent.name)
                if completed == required:
                    break
                if process.poll() is not None:
                    pytest.fail((tmp_path / "execution.log").read_text(encoding="utf-8"))
                time.sleep(0.5)
            else:
                pytest.fail("real first-three completion exceeded the test deadline")
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=30)

    reopened = open_lab()
    status = reopened.factor.onboarding_status(repaired["plan_id"])
    assert status["completed_candidates"] >= 3
    assert status["warehouse_batch_id"] is None
    assert not any(f["stage"] == "checkpoint_reopen" for f in status["failures"])
    assert reopened.factor.repair_onboarding_declaration(old["plan_id"]) == repaired
    old_status = reopened.factor.onboarding_status(old["plan_id"])
    assert any(f["stage"] == "superseded_plan" for f in old_status["failures"])
    # The operational warehouse remains untouched. In the copy only the
    # active-family head changes; original plan/candidate heads remain exact.
    changes = []
    for relative, before in original_heads.items():
        assert (original_root / relative).read_bytes() == before
        if (warehouse / relative).read_bytes() != before:
            changes.append(relative)
    assert len(changes) == 1
    print(f"REAL_REPAIR completed={status['completed_candidates']} config={config}", flush=True)
