"""Explicit target-host resource measurement for the real B14 pipeline.

This file is intentionally outside pytest's default ``test_*.py`` discovery.
The ignored Rust collector invokes it explicitly after the current extension
has been installed.  No synthetic panels or proxy byte buffers are used.
"""

from __future__ import annotations

import hashlib
import json
import resource
import time

from test_e0_env_universe import _quickstart_config

import alfars as al


def _max_rss_bytes() -> int:
    # Linux reports ru_maxrss in KiB.
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def test_factor_backtest_full_market_multiyear_real_resource_measurement(tmp_path) -> None:
    """Measure the actual full-market-scale CPU T2 factor pipeline."""
    lab = al.AlfarsLab.from_config(str(_quickstart_config(tmp_path)))
    lab.set_cutoff("2024-12-31")
    lab.set_data_range("2023-01-03", "2024-12-31")
    lab.universe.define(
        name="liquid4000_resource",
        base="cap_top(4000)",
        exclude=["st", "suspended", "listed_lt:2y"],
    )
    sync_id = lab.data.sync(
        "stock_1d",
        mode="full",
        window=("2023-01-03", "2024-12-31"),
    )
    assert lab.rerun(sync_id).state == "Succeeded"

    expression = "y = cs_rank(close); y"
    evidence = al.GateEvidence(
        definition_doc="docs/factor-def.md",
        inspection_report="docs/inspect.md",
        code_id="src/expr/registry.rs",
        dependency_data=[1],
        version="v1",
        author="b14-resource-measurement",
    )
    reservation = lab.result(
        lab.submit(
            al.TaskGraph(
                tasks=[
                    al.FactorRegisterConfig(
                        expression=expression,
                        evidence=evidence,
                        market="CN",
                    ).to_spec()
                ],
                edges=[],
                version="v1",
            )
        )
    )
    factor_run = al.FactorRunConfig(
        reservation.factor_id,
        expression,
        "CN",
        universe="liquid4000_resource",
    )
    backtest = al.FactorBacktestConfig(
        factor_run=factor_run,
        bins=10,
        booksize=100_000_000.0,
        capacity_booksize=100_000_000.0,
        folds=[
            (
                ("2023-01-03", "2023-06-30"),
                ("2023-07-03", "2023-12-29"),
            )
        ],
        final_holdout=("2024-01-02", "2024-12-27"),
        max_task_allocation_bytes=4_000_000_000,
    )
    diag = al.DiagConfig(factor_run=factor_run, backtest=backtest)
    baseline_rss = _max_rss_bytes()
    started = time.perf_counter()
    graph_id = lab.submit(
        al.TaskGraph(
            tasks=[factor_run.to_spec(), backtest.to_spec(), diag.to_spec()],
            edges=[],
            version="v1",
        )
    )
    rerun = lab.rerun(graph_id)
    if rerun.state != "Succeeded":
        # `results` includes the failed node's recorded error detail.
        lab.results(graph_id)
    assert rerun.state == "Succeeded"
    reports = lab.results(graph_id)
    report = reports["factor-backtest-1"]
    factor_test = reports["diag-1"]
    pipeline_hwm_delta = max(0, _max_rss_bytes() - baseline_rss)
    payload = json.loads(report.to_json())

    assert len(report.dates) > 400
    assert len(report.instruments) > 4000
    instrument_count = len(report.instruments)
    state_cells = payload["state"]["cells"]
    daily_member_counts = [
        sum(
            cell["participation"] == "InUniverse"
            for cell in state_cells[offset : offset + instrument_count]
        )
        for offset in range(0, len(state_cells), instrument_count)
    ]
    assert daily_member_counts
    assert len(daily_member_counts) == len(report.dates)
    assert all(0 < count <= 4000 for count in daily_member_counts)
    assert max(daily_member_counts) >= 3900
    plan = payload["resource_plan"]
    assert plan["planned_peak_bytes"] <= 4_000_000_000
    assert len(plan["allocations"]) == 9
    assert factor_test.backtest_fingerprint == report.deterministic_fingerprint
    assert factor_test.completion == "Complete"

    content_identity = {
        "factor_instance": report.factor_instance,
        "factor_input_version": payload["factor_input_version"],
        "mask_fingerprint": report.mask_fingerprint,
        "dates": report.dates,
        "instruments": report.instruments,
        "qcut_fingerprint": payload["qcut_labels"]["payload_fingerprint"],
        "state_fingerprint": payload["state"]["payload_fingerprint"],
        "result_fingerprint": payload["result"]["payload_fingerprint"],
        "record_fingerprint": report.deterministic_fingerprint,
        "factor_test_fingerprint": factor_test.deterministic_fingerprint,
        "factor_test_backtest_fingerprint": factor_test.backtest_fingerprint,
    }
    content_hash = hashlib.sha256(
        json.dumps(content_identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    measured_hwm_delta = pipeline_hwm_delta
    elapsed_ms = round((time.perf_counter() - started) * 1000)
    assert measured_hwm_delta > 0
    assert measured_hwm_delta <= plan["max_task_allocation_bytes"]
    assert elapsed_ms > 0
    print(
        "B14_RESOURCE_MEASUREMENT "
        f"content={content_hash} dates={len(report.dates)} "
        f"instruments={len(report.instruments)} "
        f"planned_peak_bytes={plan['planned_peak_bytes']} "
        f"measured_hwm_delta_bytes={measured_hwm_delta} "
        f"wall_time_ms={elapsed_ms}",
        flush=True,
    )
