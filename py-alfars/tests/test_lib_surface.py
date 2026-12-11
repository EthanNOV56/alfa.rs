"""lib-surface four invariant anchors (B4, cr-038) + lab smoke coverage.

Synthetic-data discipline: this test constructs no numeric/market data; it only drives the lab
orchestration state machine (real audit/persistence in-memory backends).
"""

from __future__ import annotations

import ast
import inspect
import json
import os
import re
import tomllib
from collections.abc import Mapping
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pytest
import test_factor_warehouse as _factor_warehouse

import alfars as al

# These imported real-lake fixtures keep the explicit lib-surface T3 journey
# in this module while sharing the already governed Factor/Strat preparation.
strat_factor_journey = _factor_warehouse.strat_factor_journey
strat_journey = _factor_warehouse.strat_journey

REPO_ROOT = Path(__file__).resolve().parents[2]
PY_ROOT = REPO_ROOT / "py-alfars"
_SURFACE_UNIVERSE = "lib-surface-supply"
_SURFACE_UNIVERSE_BASE = "cap_top(8)"


_B23_PUBLIC_NAMES = {
    "ResearchBundleImportReceipt",
    "ResearchBundleManifest",
    "ResearchBundleRoot",
}
_B24_PUBLIC_NAMES = {
    "DistributedTaskLimits",
    "FactorResearchProfile",
    "MiningWave",
    "MiningWaveSpec",
    "ResearchWorkerDrainReceipt",
    "ResearchWorkerSession",
}
_EXTENSION_EXCEPTIONS = {"AlfarsError", "LookaheadError"}
_SUGAR_STUB_CLASSES = {
    "BundleNS",
    "ClusterNS",
    "DataNS",
    "FactorNS",
    "MineNS",
    "MlNS",
    "OptNS",
    "StratNS",
    "UniverseNS",
}
_PYTHON_SUGAR_EXPORTS: set[str] = set()


def _pyi_declared_classes() -> set[str]:
    text = (PY_ROOT / "alfars" / "__init__.pyi").read_text(encoding="utf-8")
    return {
        name
        for name in re.findall(r"^class (\w+)", text, flags=re.MULTILINE)
        if not name.startswith("_")
    }


def _pyi_declared_functions() -> dict[str, list[tuple[str, str, bool]]]:
    tree = ast.parse((PY_ROOT / "alfars" / "__init__.pyi").read_text(encoding="utf-8"))
    out: dict[str, list[tuple[str, str, bool]]] = {}
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name.startswith(
            "_"
        ):
            continue
        args = node.args
        pos_args = list(args.posonlyargs) + list(args.args)
        first_default = len(pos_args) - len(args.defaults)
        params: list[tuple[str, str, bool]] = [
            (a.arg, "pos", idx >= first_default) for idx, a in enumerate(pos_args)
        ]
        if args.vararg:
            params.append((args.vararg.arg, "vararg", False))
        for a, d in zip(args.kwonlyargs, args.kw_defaults, strict=True):
            params.append((a.arg, "kwonly", d is not None))
        if args.kwarg:
            params.append((args.kwarg.arg, "kwarg", False))
        out[node.name] = params
    return out


def _pyi_classes() -> set[str]:
    return _pyi_declared_classes() - _SUGAR_STUB_CLASSES


def _pyi_all_list() -> list[str]:
    tree = ast.parse((PY_ROOT / "alfars" / "__init__.pyi").read_text(encoding="utf-8"))
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "__all__"
        ):
            val = ast.literal_eval(node.value)
            assert isinstance(val, list) and all(isinstance(x, str) for x in val)
            return val
    raise AssertionError("alfars/__init__.pyi must define __all__")


def _direct_core_imports() -> set[str]:
    tree = ast.parse((PY_ROOT / "alfars" / "__init__.py").read_text(encoding="utf-8"))
    return {
        name
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module == "_core"
        for alias in node.names
        if not (name := alias.asname or alias.name).startswith("_")
    }


def _registered_pyclasses() -> set[str]:
    source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((REPO_ROOT / "crates" / "alfars-py" / "src").rglob("*.rs"))
    )
    rust_types = set(re.findall(r"m\.add_class::<(\w+)>\(\)\?;", source))
    public_by_rust = {
        rust_type: public_name
        for public_name, rust_type in re.findall(
            r'#\[pyclass\(name = "([^"]+)"[^\]]*\)\]\s*'
            r"(?:#\[[^\]]+\]\s*)*(?:pub\s+)?struct\s+(\w+)",
            source,
        )
    }
    assert rust_types <= public_by_rust.keys(), (
        f"unmapped PyClass registrations: {rust_types - public_by_rust.keys()}"
    )
    return {public_by_rust[rust_type] for rust_type in rust_types}


def _registered_pyfunctions() -> set[str]:
    source = (REPO_ROOT / "crates" / "alfars-py" / "src" / "lib.rs").read_text(encoding="utf-8")
    return {
        name
        for name in re.findall(r"m\.add_function\(wrap_pyfunction!\((?:\w+::)*(\w+),\s*m\)\?\)\?;", source)
        if not name.startswith("_")
    }


def _core_classes() -> set[str]:
    import alfars._core as core

    return {name for name in dir(core) if not name.startswith("_")}


def _task_graph() -> al.TaskGraph:
    retry = al.RetryPolicy(error_class="NonRetryable", max_attempts=0, backoff_micros=0)
    task = al.TaskSpec(
        id="r1",
        kind="ReportRun",
        inputs=["2024-01-01", "2024-01-31"],
        outputs=["audit-report"],
        retry=retry,
        depends_on=[],
    )
    return al.TaskGraph(tasks=[task], edges=[], version="v1")


def test_three_place_sync():
    """I-01/I-47: recompute the five intentionally distinct source rosters."""
    import alfars._core as core_module

    classes = _registered_pyclasses()
    functions = _registered_pyfunctions()
    core = _core_classes()
    imported = _direct_core_imports()
    exported = set(al.__all__)
    pyi = _pyi_declared_classes() | set(_pyi_declared_functions().keys())
    pyi_all_list = _pyi_all_list()
    pyi_all = set(pyi_all_list)

    assert core == classes | functions | _EXTENSION_EXCEPTIONS
    assert not _PYTHON_SUGAR_EXPORTS
    assert imported == core
    assert exported == imported | _PYTHON_SUGAR_EXPORTS
    assert pyi == exported | _SUGAR_STUB_CLASSES
    assert len(pyi_all_list) == len(pyi_all), "duplicate entries in alfars/__init__.pyi __all__"
    assert pyi_all == exported, (
        f"AF-083 __init__.pyi __all__ drift: missing={sorted(exported - pyi_all)}, "
        f"extra={sorted(pyi_all - exported)}"
    )
    assert al.AlfarsLab is core_module.AlfarsLab
    assert al.__version__ == core_module.__version__
    cargo_ver = tomllib.loads((REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8"))[
        "workspace"
    ]["package"]["version"]
    pyproject_ver = tomllib.loads((PY_ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]["version"]
    # Normalize Cargo SemVer prerelease tags (e.g. 0.5.0-alpha.1 -> 0.5.0a1) for PEP 440 parity.
    cargo_pep440 = re.sub(
        r"-(alpha|beta|rc)\.(\d+)$",
        lambda m: {"alpha": "a", "beta": "b", "rc": "rc"}[m.group(1)] + m.group(2),
        cargo_ver,
    )
    assert cargo_ver == al.__version__ and cargo_pep440 == pyproject_ver, (
        f"version drift: Cargo.toml={cargo_ver} (PEP440={cargo_pep440}), "
        f"pyproject.toml={pyproject_ver}, alfars.__version__={al.__version__}"
    )
    assert (len(classes), len(functions), len(imported), len(exported), len(pyi), len(core)) == (
        155,
        16,
        173,
        173,
        182,
        173,
    )
    assert _B23_PUBLIC_NAMES <= classes & imported & exported & pyi
    assert _B24_PUBLIC_NAMES <= classes & imported & exported & pyi
    assert (
        len(
            classes
            - _B23_PUBLIC_NAMES
            - _B24_PUBLIC_NAMES
            - {
                "StratPreview",
                "StratLgbmResearch",
                "StratLinearResearch",
                "BookSpec",
                "OptResult",
                "ExecutionSpec",
                "BacktestSpec",
                "BacktestResult",
                "BacktestComparison",
                "Tearsheet",
                "QuantileReport",
                "QuantileReportCollection",
                "EpochView",
                "LinearSpec",
                "LgbmSpec",
                "OnlineExpertSpec",
                "OnlineExpertResult",
                "RemoteHttpBackend",
                "BlendSpec",
                "Pipeline",
                "PipelineComparison",
                "PipelineRun",
                "PseudoProdResult",
                "LivePrediction",
                "TruncationAuditReport",
                "UniverseSpec",
                "SessionClock",
                "TableSource",
                "TableJoin",
                "StaticJoin",
                "AsofJoin",
                "EventTriggerJoin",
                "EventCountJoin",
                "EventAggJoin",
                "EventStateJoin",
                "FundamentalAsofJoin",
                "IntradayRollupJoin",
                "FuturesRollJoin",
                "OptionSurfaceJoin",
                "IntervalJoin",
                "DateAsofJoin",
                "ForeignAsset",
                "DataSpec",
                "FactorCorrMatrix",
                "TrialLedgerConfig",
                "FactorLedgerReport",
                "StrategyLedgerReport",
                "FactorWarehouse",
                "FactorBoardServer",
                "FactorWarehouseConfig",
                "DeclarativeFactorRecord",
                "DeclarativeFactorPage",
                "DeclarativeFactorHistory",
                "DeclarativeFactorBatchReport",
            }
        )
        == 92
    )


def _pyi_class_members() -> dict[str, dict[str, tuple[str, list[tuple[str, str, bool]]]]]:
    """Parse all class methods/properties and their parameter specs from alfars/__init__.pyi."""
    tree = ast.parse((PY_ROOT / "alfars" / "__init__.pyi").read_text(encoding="utf-8"))
    out: dict[str, dict[str, tuple[str, list[tuple[str, str, bool]]]]] = {}
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name.startswith("_"):
            continue
        members: dict[str, tuple[str, list[tuple[str, str, bool]]]] = {}
        for item in node.body:
            if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            decorators = {d.id for d in item.decorator_list if isinstance(d, ast.Name)}
            if "property" in decorators:
                members[item.name] = ("property", [])
                continue
            args = item.args
            pos_args = list(args.posonlyargs) + list(args.args)
            if "staticmethod" not in decorators and pos_args and pos_args[0].arg in ("self", "cls"):
                pos_args = pos_args[1:]
            first_default = len(pos_args) - len(args.defaults)
            params: list[tuple[str, str, bool]] = [
                (a.arg, "pos", idx >= first_default) for idx, a in enumerate(pos_args)
            ]
            if args.vararg:
                params.append((args.vararg.arg, "vararg", False))
            for a, d in zip(args.kwonlyargs, args.kw_defaults, strict=True):
                params.append((a.arg, "kwonly", d is not None))
            if args.kwarg:
                params.append((args.kwarg.arg, "kwarg", False))
            members[item.name] = ("callable", params)
        out[node.name] = members
    return out


def _sig_param_specs(sig: inspect.Signature, *, strip_self: bool) -> list[tuple[str, str, bool]]:
    params: list[tuple[str, str, bool]] = []
    for p in sig.parameters.values():
        if strip_self and not params and p.name in ("self", "cls"):
            continue
        if p.kind == inspect.Parameter.VAR_POSITIONAL:
            kind = "vararg"
        elif p.kind == inspect.Parameter.VAR_KEYWORD:
            kind = "kwarg"
        elif p.kind == inspect.Parameter.KEYWORD_ONLY:
            kind = "kwonly"
        else:
            kind = "pos"
        params.append((p.name, kind, p.default is not inspect.Parameter.empty))
    return params


def test_stub_member_and_signature_sync():
    """Guard against drift between alfars/__init__.pyi and compiled _core + native *NS classes."""
    import alfars._core as core_module

    pyi_classes = _pyi_class_members()
    _probe = al.AlfarsLab.from_env()
    ns_classes = {
        "BundleNS": type(_probe.bundle),
        "ClusterNS": type(_probe.cluster),
        "DataNS": type(_probe.data),
        "FactorNS": type(_probe.factor),
        "MineNS": type(_probe.mine),
        "MlNS": type(_probe.ml),
        "OptNS": type(_probe.opt),
        "StratNS": type(_probe.strat),
        "UniverseNS": type(_probe.universe),
    }
    _probe.close()
    # Internal-only constructors (factory classmethods or lab.<ns> getters are public).
    internal_inits = {
        "AlfarsLab",
        "BacktestComparison",
        "BacktestResult",
        "BundleNS",
        "ClusterNS",
        "DataNS",
        "DeclarativeFactorBatchReport",
        "DeclarativeFactorHistory",
        "DeclarativeFactorPage",
        "DeclarativeFactorRecord",
        "FactorCorrMatrix",
        "FactorLedgerReport",
        "FactorNS",
        "LivePrediction",
        "MineNS",
        "MlNS",
        "OnlineExpertResult",
        "OptNS",
        "PipelineComparison",
        "PipelineRun",
        "PseudoProdResult",
        "QuantileReport",
        "QuantileReportCollection",
        "StratNS",
        "StrategyLedgerReport",
        "Tearsheet",
        "TruncationAuditReport",
        "UniverseNS",
    }

    missing_in_pyi: list[str] = []
    extra_in_pyi: list[str] = []
    kind_mismatches: list[str] = []
    sig_mismatches: list[str] = []
    uninspectable: list[str] = []

    for cls_name, pyi_members in sorted(pyi_classes.items()):
        if cls_name in _EXTENSION_EXCEPTIONS:
            continue
        rt_cls = ns_classes[cls_name] if cls_name in ns_classes else getattr(core_module, cls_name)

        # 1. Check constructor signature when exposed on _core classes.
        if cls_name not in internal_inits:
            try:
                init_sig = inspect.signature(rt_cls)
            except (ValueError, TypeError):
                if "__init__" in pyi_members:
                    uninspectable.append(f"{cls_name}.__init__")
            else:
                if "__init__" in pyi_members:
                    rt_params = _sig_param_specs(init_sig, strip_self=False)
                    if rt_params != pyi_members["__init__"][1]:
                        sig_mismatches.append(
                            f"{cls_name}.__init__: pyi={pyi_members['__init__'][1]} rt={rt_params}"
                        )
                elif getattr(rt_cls, "__text_signature__", None):
                    missing_in_pyi.append(f"{cls_name}.__init__")

        # 2. Check all public members defined on the runtime class exist in .pyi.
        for name, val in rt_cls.__dict__.items():
            if name.startswith("_"):
                continue
            if name not in pyi_members:
                missing_in_pyi.append(f"{cls_name}.{name}")

        # 3. Check every .pyi member exists at runtime with matching kind & signature.
        for name, (pyi_kind, pyi_params) in sorted(pyi_members.items()):
            if name == "__init__":
                continue
            if name in rt_cls.__dict__:
                val = rt_cls.__dict__[name]
            else:
                extra_in_pyi.append(f"{cls_name}.{name}")
                continue

            is_prop = isinstance(val, property) or type(val).__name__ in (
                "getset_descriptor",
                "member_descriptor",
            )
            rt_kind = "property" if is_prop else "callable"
            if pyi_kind != rt_kind:
                kind_mismatches.append(f"{cls_name}.{name}: pyi={pyi_kind} rt={rt_kind}")
                continue
            if rt_kind == "property":
                continue

            target = val.__func__ if isinstance(val, (classmethod, staticmethod)) else val
            try:
                sig = inspect.signature(target)
            except (ValueError, TypeError):
                uninspectable.append(f"{cls_name}.{name}")
                continue
            rt_params = _sig_param_specs(
                sig,
                strip_self=not isinstance(val, staticmethod),
            )
            if rt_params != pyi_params:
                sig_mismatches.append(f"{cls_name}.{name}: pyi={pyi_params} rt={rt_params}")

    # 4. Check top-level public functions in .pyi match compiled _core signatures.
    for fn_name, pyi_params in sorted(_pyi_declared_functions().items()):
        if not hasattr(core_module, fn_name):
            extra_in_pyi.append(fn_name)
            continue
        rt_fn = getattr(core_module, fn_name)
        try:
            sig = inspect.signature(rt_fn)
        except (ValueError, TypeError):
            uninspectable.append(fn_name)
            continue
        rt_params = _sig_param_specs(sig, strip_self=False)
        if rt_params != pyi_params:
            sig_mismatches.append(f"{fn_name}: pyi={pyi_params} rt={rt_params}")

    assert not missing_in_pyi, f"Runtime members missing from __init__.pyi: {missing_in_pyi}"
    assert not extra_in_pyi, f"Stale members in __init__.pyi: {extra_in_pyi}"
    assert not kind_mismatches, f"Kind mismatches in __init__.pyi: {kind_mismatches}"
    assert not uninspectable, f"Uninspectable signatures: {uninspectable}"
    assert not sig_mismatches, "Signature drift in __init__.pyi:\n" + "\n".join(sig_mismatches)


def test_run_dispatch():
    """I-02: dispatch table is locked. B4 = empty table (FactorPanel/Book land
    with B5 wiring): every target is rejected with TypeError."""
    lab = al.AlfarsLab.from_env()
    for target in (None, "x", {}, [], 42):
        with pytest.raises(TypeError):
            lab.run(target)
        with pytest.raises(TypeError):
            lab.run(target, env=None)


def test_config_error_to_exception():
    """I-03: config validation failures map to Python exceptions (no panic)."""
    with pytest.raises(ValueError):
        al.TaskSpec(
            id="x",
            kind="NoSuchKind",
            inputs=[],
            outputs=[],
            retry=al.RetryPolicy("NonRetryable", 0, 0),
            depends_on=[],
        )
    with pytest.raises(ValueError):
        al.TaskSpec(
            id=" ",
            kind="ReportRun",
            inputs=[],
            outputs=[],
            retry=al.RetryPolicy("NonRetryable", 0, 0),
            depends_on=[],
        )
    with pytest.raises(ValueError):
        al.RetryPolicy(error_class="Nope", max_attempts=0, backoff_micros=0)
    lab = al.AlfarsLab.from_env()
    with pytest.raises(ValueError):
        lab.set_data_range("2025-01-01", "2024-01-01")


def test_internal_types_hidden():
    """I-04: internal implementation types/methods are not exposed."""
    core_names = _core_classes()
    for internal in ("StoredGraph", "StoreState", "TaskOutcome", "GateCtx"):
        assert internal not in core_names
    lab = al.AlfarsLab.from_env()
    assert not hasattr(lab, "_private")
    for legacy in ("calc", "run_multi", "mine_factors", "run_opt", "set_duration"):
        assert not hasattr(lab, legacy)


def test_lab_submit_gate_smoke():
    """End-to-end smoke: gate blocks unconfigured lab; configured lab runs a
    ReportRun task and records rituals/deployments (real audit backend)."""
    lab = al.AlfarsLab.from_env()
    with pytest.raises(RuntimeError):
        lab.submit(_task_graph())

    lab.set_cutoff("2024-06-30")  # covers the 2024 window (I-52 mutual validation)
    lab.set_data_range("2024-01-01", "2025-01-01")
    task_id = lab.submit(_task_graph())
    assert isinstance(task_id, str) and task_id.startswith("graph-")
    report = lab.rerun(task_id)
    assert report.state == "Succeeded"
    assert report.artifacts == ["audit-report:2024-01-01:2024-01-31"]

    wd = lab.watchdog()
    assert wd.self_ok is True
    assert len(wd.checks) == 2

    plan = al.ReleasePlan(
        release_id="rel-1",
        version="v0.1.0",
        config_version="cfg-7",
        target="research",
        window=(1_704_067_200_000_000, 1_735_689_600_000_000),
    )
    record = lab.deploy(plan)
    assert record.version == "v0.1.0"
    second = lab.deploy(
        al.ReleasePlan(
            release_id="rel-2",
            version="v0.1.1",
            config_version="cfg-8",
            target="research",
            window=(1_704_067_200_000_000, 1_735_689_600_000_000),
        )
    )
    assert second.audit_id > record.audit_id, "archive ids must be monotonic real refs"
    rb = lab.rollback("rel-1")
    assert rb.version == "rollback"


def _surface_evidence() -> al.GateEvidence:
    return al.GateEvidence(
        definition_doc="docs/developer/architecture/verification-and-oracles.md",
        inspection_report="tests/oracles/README.md",
        code_id="crates/alfars-expr/src/factor_warehouse.rs",
        dependency_data=[1],
        version="phase-two",
        author="lib-surface",
    )


def _surface_candidate(
    name: str,
    expression: str = "x = close; x",
    direction: str = "long",
) -> al.FactorCandidate:
    return al.FactorCandidate(
        name=name,
        expression=expression,
        evidence=_surface_evidence(),
        universe=_SURFACE_UNIVERSE,
        direction=direction,
        tags=["lib-surface", "real-lake"],
    )


def _define_surface_universe(lab: al.AlfarsLab) -> None:
    # Use the same real-lake rank-base family accepted by the Factor warehouse
    # tests. Reservation resolves this named PIT authority before assigning an
    # identity; an undeclared string is not a legal test shortcut.
    lab.universe.define(name=_SURFACE_UNIVERSE, base=_SURFACE_UNIVERSE_BASE, exclude=[])


def test_factor_reserve_flow():
    """Current factor flow reserves a candidate and returns the same typed identity on replay."""
    lab = al.AlfarsLab.from_env()
    lab.set_cutoff("2024-06-30")  # covers the 2024 window (I-52 mutual validation)
    lab.set_data_range("2024-01-01", "2025-01-01")
    _define_surface_universe(lab)
    candidate = _surface_candidate("close-surface")
    config = al.FactorReserveConfig(candidate)
    assert config.to_spec().kind == "FactorReserve"
    batch = al.FactorBatchTestConfig(
        [candidate],
        family="lib-surface-factor-family",
        fdr_method="by",
        fdr_alpha=0.05,
        minimum_effect=0.01,
        desired_power=0.8,
        actor="lib-surface",
        reason="exercise the typed public factor cohort declaration",
        window=("2024-01-01", "2024-06-30"),
        folds=[
            (
                ("2024-01-01", "2024-02-29"),
                ("2024-03-01", "2024-03-29"),
            )
        ],
        final_holdout=("2024-04-01", "2024-06-30"),
        bins=5,
        booksize=1_000_000.0,
        capacity_booksize=1_000_000.0,
        participation_cap=0.05,
        max_task_allocation_bytes=1024**3,
    )
    assert batch.to_spec().kind == "FactorBatchRun"
    task_id = lab.submit(al.TaskGraph(tasks=[config.to_spec()], edges=[], version="v1"))
    report = lab.result(task_id)
    assert isinstance(report, al.FactorReservation)
    assert type(report.factor_id) is int and report.factor_id > 0
    assert len(report.candidate_id) == len(report.definition_id) == len(report.release_id) == 64
    task_id2 = lab.submit(al.TaskGraph(tasks=[config.to_spec()], edges=[], version="v1"))
    report2 = lab.result(task_id2)
    assert isinstance(report2, al.FactorReservation)
    assert (report2.factor_id, report2.release_id) == (report.factor_id, report.release_id)


def test_factor_candidate_gate_enforced():
    """Candidate evidence and definition failures remain construction-time errors."""
    with pytest.raises(ValueError):
        al.GateEvidence(
            definition_doc="",
            inspection_report="docs/inspect.md",
            code_id="src/expr/registry.rs",
            dependency_data=[1],
            version="v1",
            author="tester",
        )
    with pytest.raises(ValueError):
        al.FactorCandidate(
            name="blank-expression",
            expression="  ",
            evidence=al.GateEvidence(
                definition_doc="d",
                inspection_report="i",
                code_id="c",
                dependency_data=[1],
                version="v1",
                author="a",
            ),
            universe=_SURFACE_UNIVERSE,
            direction="long",
        )


def _cr068_diag_chain(tmp_path: Path) -> tuple[al.AlfarsLab, str, al.Factor, al.FactorScreenReport]:
    """cr-068 shared chain: config lab + reserved close factor + FactorRun
    product + FactorScreenReport (zero-cost 2-bin screen)."""
    lab = _cr060_lab(tmp_path)
    fid = _register_close_factor(lab)
    factor = _run_real_factor(lab, fid)
    screen = lab.result(
        lab.submit(
            al.TaskGraph(
                tasks=[
                    al.FactorScreenConfig(
                        factor=factor,
                        bins=2,
                        nav_mode="Compound",
                        capital=1.0,
                        buy_fee=0.0,
                        sell_fee=0.0,
                        buy_slippage=0.0,
                        sell_slippage=0.0,
                        participation_cap=0.05,
                    ).to_spec()
                ],
                edges=[],
                version="v1",
            )
        )
    )
    assert isinstance(screen, al.FactorScreenReport)
    return lab, fid, factor, screen


def test_lib_factor_backtest_config_strict_cpu():
    factor_run = al.FactorRunConfig("1", "x = close; x", "CN")
    backtest = al.FactorBacktestConfig(
        factor_run=factor_run,
        bins=2,
        booksize=1_000_000.0,
        capacity_booksize=1_000_000.0,
        folds=[
            (
                ("2024-06-03", "2024-06-04"),
                ("2024-06-07", "2024-06-11"),
            )
        ],
        final_holdout=("2024-06-14", "2024-06-17"),
        max_task_allocation_bytes=1_000_000_000,
    )
    assert backtest.requested_engine == "CpuSerialT2"
    assert backtest.resolved_engine == "CpuSerialT2"
    assert backtest.execution_benchmark == "CanonicalDailyVwap"
    assert backtest.exposure_caliber == "SignedFactor(+1,-1)"
    assert backtest.return_caliber == "FixedBooksizeAdditive"
    assert backtest.cost_profile == "AlphaBaseline"
    assert backtest.booksize == 1_000_000.0
    assert backtest.to_spec().depends_on == ["factor-run-1"]

    with pytest.raises(ValueError):
        al.FactorBacktestConfig(
            factor_run=factor_run,
            bins=1,
            booksize=1.0,
            capacity_booksize=1.0,
            folds=[],
            final_holdout=("2024-06-14", "2024-06-17"),
            max_task_allocation_bytes=1,
        )

    with pytest.raises(TypeError):
        al.FactorBacktestConfig(
            factor_run=factor_run,
            bins=2,
            booksize=1.0,
            capacity_booksize=1.0,
            folds=[
                (
                    ("2024-06-03", "2024-06-04"),
                    ("2024-06-07", "2024-06-11"),
                )
            ],
            final_holdout=("2024-06-14", "2024-06-17"),
            max_task_allocation_bytes=1_000_000,
            buy_fee=0.0,
        )


def test_lib_diag_requires_t2_and_prefilter_noncontrolling():
    factor_run = al.FactorRunConfig("1", "x = close; x", "CN")
    backtest = al.FactorBacktestConfig(
        factor_run=factor_run,
        bins=2,
        booksize=1.0,
        capacity_booksize=1.0,
        folds=[
            (
                ("2024-06-03", "2024-06-04"),
                ("2024-06-07", "2024-06-11"),
            )
        ],
        final_holdout=("2024-06-14", "2024-06-17"),
        max_task_allocation_bytes=1_000_000,
    )
    spec = al.DiagConfig(factor_run=factor_run, backtest=backtest).to_spec()
    assert spec.kind == "DiagRun"
    assert spec.inputs == ["1", "1"]
    assert spec.depends_on == ["factor-run-1", "factor-backtest-1"]
    with pytest.raises((TypeError, ValueError)):
        al.DiagConfig(factor_id="1", factor_values=[1.0], return_values=[1.0])


def test_lib_factor_backtest_and_test_fingerprint_join(tmp_path):
    lab = _cr072_lab(tmp_path)
    factor_run, backtest, diag = _cr072_configs(lab)
    graph = al.TaskGraph(
        tasks=[factor_run.to_spec(), backtest.to_spec(), diag.to_spec()],
        edges=[],
        version="v1",
    )
    graph_id = lab.submit(graph)
    reports = lab.results(graph_id)
    report = reports["diag-1"]
    assert isinstance(reports["factor-backtest-1"], al.FactorBacktestReport)
    assert isinstance(report, al.FactorTestReport)
    assert report.format_version == 1
    assert report.semantics == "strict-signed-factor-test"
    assert report.ic is not None
    assert report.sample_size > 0
    assert len(report.cumulative_rank_ic_series) == report.sample_size
    assert report.economic_summary["status"] == "evaluated"
    assert report.sensitivity["status"] == "not_applicable"
    assert report.multiple_testing["status"] == "not_evaluated"
    assert report.admission["status"] == "not_evaluated"
    assert report.backtest_fingerprint == reports["factor-backtest-1"].deterministic_fingerprint


def test_lib_phase_one_lag_and_shared_weight_projection(tmp_path):
    lab = _cr072_lab(tmp_path)
    factor_run, backtest, _ = _cr072_configs(lab)
    factor = lab.result(
        lab.submit(al.TaskGraph(tasks=[factor_run.to_spec()], edges=[], version="v1"))
    )
    assert factor.lag_sessions == 1
    assert factor.raw_factor_fingerprint
    screen = lab.result(
        lab.submit(
            al.TaskGraph(
                tasks=[
                    al.FactorScreenConfig(
                        factor=factor,
                        bins=2,
                        nav_mode="Compound",
                        capital=1.0,
                    ).to_spec()
                ],
                edges=[],
                version="v1",
            )
        )
    )
    backtest_report = lab.result(
        lab.submit(
            al.TaskGraph(
                tasks=[backtest.to_spec(), factor_run.to_spec()],
                edges=[],
                version="v1",
            )
        )
    )
    assert backtest_report.lag_sessions == 1
    assert screen.long_short_weight_fingerprint == backtest_report.long_short_weight_fingerprint


def test_lib_factor_test_compact_projection(tmp_path):
    lab = _cr072_lab(tmp_path)
    factor_run, backtest, diag = _cr072_configs(lab)
    report = lab.result(
        lab.submit(
            al.TaskGraph(
                tasks=[diag.to_spec(), backtest.to_spec(), factor_run.to_spec()],
                edges=[],
                version="v1",
            )
        )
    )
    assert report.factor_key
    assert report.factor_instance
    assert report.factor_input_version["schema_version"] == "panel-version.v1"
    assert report.label_input_version["schema_version"] == "panel-version.v1"
    assert report.coverage["status"] == "evaluated"
    assert report.rank_ic["status"] == "evaluated"
    cumulative = report.rank_ic["payload"]["value"]["cumulative_series"]
    assert cumulative
    assert [value for _, value in report.cumulative_rank_ic_series] == [
        point["value"] for point in cumulative
    ]
    assert [point["measured_observation_count"] for point in cumulative] == list(
        range(1, len(cumulative) + 1)
    )
    assert report.inference["declaration"]["method_version"] == "newey-west-centered.v1"
    assert report.chronology["status"] == "evaluated"
    assert report.economic_summary["status"] == "evaluated"
    assert not hasattr(report, "economic")
    assert not hasattr(report, "prefilter")
    assert report.checks
    assert report.deterministic_fingerprint


def test_lib_cr072_registered_pyclass_subset_55():
    # Historical test name is retained because the frozen spec resolves it by
    # exact symbol; updated for the v0.11.0 roster (pipeline/audit/ledger/warehouse classes in Rust).
    core = _core_classes()
    assert len(core - _EXTENSION_EXCEPTIONS) == 151
    assert {"FactorBacktestConfig", "FactorBacktestReport"} <= core


def test_lib_cr072_total_exports_57():
    # Historical test name is retained for the same frozen-spec anchor.
    assert len(al.__all__) == 153
    assert set(al.__all__) == _pyi_classes() == (_core_classes() | _PYTHON_SUGAR_EXPORTS)


def test_portfolio_t4_and_legacy_reader_roster():
    """The T4 Portfolio owner roster is public; LegacyPortfolio* Python exports are retired."""
    expected = {
        "Portfolio",
        "PortfolioConfig",
        "PortfolioDailySnapshot",
        "PortfolioFill",
        "PortfolioMatchingConfig",
        "PortfolioOrder",
        "PortfolioReconstructionSegment",
        "PortfolioSleeve",
    }
    actual = {name for name in al.__all__ if name.startswith(("Portfolio", "LegacyPortfolio"))}
    assert actual == expected
    assert hasattr(al.PortfolioConfig, "to_spec")
    for retired in ("LegacyPortfolio", "LegacyPortfolioConfig"):
        assert retired not in al.__all__
        assert retired not in _core_classes()
        assert retired not in _pyi_classes()
        assert not hasattr(al, retired)


def test_opt_typed_surface_runtime():
    preprocessing = al.ExposurePreprocessDeclaration(0.01, True)
    dimension = al.ChinaStyleExposureDimension("size", "b" * 64, preprocessing)
    style_set = al.ChinaStyleExposureSet([dimension])
    config = al.OptimizeConfig(
        "a" * 64,
        datetime(2026, 7, 31, 7, 0, tzinfo=UTC),
        None,
        "hs300",
        "stock_1d",
        style_set,
        al.LedoitWolfDeclaration(60, 20),
        al.NeutralObjectiveDeclaration(1.0, 0.0, 1e-6),
        al.ClarabelSolverDeclaration(1e-8, 500),
        al.NeutralConstraintDeclaration(0.1, True, True),
        256 * 1024 * 1024,
    )
    fingerprint = config.request_fingerprint
    spec = config.to_spec()
    assert len(fingerprint) == 64
    assert spec.id == f"opt-{fingerprint}"
    assert spec.outputs == [f"opt-{fingerprint}"]
    assert style_set.dimensions[0].release_id == "b" * 64
    assert preprocessing.winsorize_quantile == 0.01
    assert preprocessing.standardize is True


def _lib_owner_backed_account_run(strat_journey):
    strat = strat_journey.model
    styles = al.ChinaStyleExposureSet(
        [
            al.ChinaStyleExposureDimension(
                f"expr_style_{ordinal}",
                release_id,
                al.ExposurePreprocessDeclaration(0.01, True),
            )
            for ordinal, release_id in enumerate(strat_journey.release_ids)
        ]
    )
    opt = al.OptimizeConfig(
        strat.fingerprint,
        datetime(2024, 5, 20, 7, 0, tzinfo=UTC),
        None,
        "hs300_python",
        "stock_1d",
        styles,
        al.LedoitWolfDeclaration(2, 2),
        al.NeutralObjectiveDeclaration(1.0, 0.0, 1e-6),
        al.ClarabelSolverDeclaration(1e-14, 500),
        al.NeutralConstraintDeclaration(0.1, True, True),
        2 * 1024**3,
    )
    opt_run = strat_journey.lab.result(
        strat_journey.lab.submit(al.TaskGraph(tasks=[opt.to_spec()], edges=[], version="v1"))
    )
    assert isinstance(opt_run, al.OptRun)
    config = al.BacktestConfig(
        books=[opt_run.book],
        window=(date(2024, 5, 20), date(2024, 5, 20)),
        research_cutoff=datetime(2026, 8, 27, 0, 0, tzinfo=UTC),
        market_dataset="stock_1d",
        rule_catalog="cn_cash_equity_v1",
        initial_cash=10_000_000.0,
        commission_rate=0.0003,
        minimum_commission=5.0,
        fixed_fee_per_execution_event=0.0,
        sell_stamp_rate=0.0005,
        impact="flat_bps",
        adverse_bps=2.0,
        half_spread_bps=0.0,
        kappa=0.0,
        volatility_ewma_span=3,
        minimum_rebalance_notional=0.0,
        maximum_participation=0.1,
        max_task_allocation_bytes=1024**3,
        max_dates=8,
        max_assets=1000,
        max_cells=8000,
        max_fills=8000,
        max_artifact_bytes=256 * 1024**2,
    )
    spec = config.to_spec()
    assert spec.id.startswith("account-backtest-") and len(spec.id) == 81
    assert spec.outputs == [f"account-backtest-result-{spec.id.removeprefix('account-backtest-')}"]
    run = strat_journey.lab.result(
        strat_journey.lab.submit(al.TaskGraph(tasks=[spec], edges=[], version="v1"))
    )
    assert isinstance(run, al.BacktestRunRecord)
    return opt_run, run


def test_lib_backtest_config_flow(strat_journey):
    """I-45: owner-backed Opt Book traverses BacktestConfig and TaskGraph."""
    opt_run, run = _lib_owner_backed_account_run(strat_journey)
    assert run.opt_run_ids == [opt_run.id]
    assert run.book_fingerprints == [opt_run.book.fingerprint]
    assert len(run.id) == len(run.request_fingerprint) == 64
    assert run.daily and isinstance(run.daily[0].date, date)
    assert run.report.dates


def test_lib_backtest_config_account_owner_complete(strat_journey):
    """I-45: three-place T3 projections reopen the same complete owner."""
    _, run = _lib_owner_backed_account_run(strat_journey)
    assert isinstance(run.resource_plan, Mapping)
    assert run.resource_plan["peak_live_bytes"] <= 1024**3
    assert all(isinstance(fill.date, date) for fill in run.fills)
    for snapshot in run.daily:
        assert isinstance(snapshot.positions, list)
        assert isinstance(snapshot.available_positions, list)
        assert isinstance(snapshot.valuation_marks, list)
        assert all(isinstance(mark[3], date) for mark in snapshot.valuation_marks)
    for residual in run.residuals:
        disposition = residual.disposition
        assert disposition[1] is None or isinstance(disposition[1], date)
    assert len(_core_classes() - _EXTENSION_EXCEPTIONS) == 142
    assert len(al.__all__) == 144


def test_lib_factor_backtest_report_complete_projection(tmp_path):
    lab = _cr072_lab(tmp_path)
    factor_run, backtest, _ = _cr072_configs(lab)
    report = lab.result(
        lab.submit(
            al.TaskGraph(
                tasks=[backtest.to_spec(), factor_run.to_spec()],
                edges=[],
                version="v1",
            )
        )
    )
    assert isinstance(report, al.FactorBacktestReport)
    assert report.format_version == 1
    assert report.semantics_version == "serial-signed-factor.v1"
    assert report.config["engine"] == "CpuSerialT2"
    assert report.result["semantics_version"] == "serial-signed-factor.v1"
    assert report.return_caliber == "FixedBooksizeAdditive"
    assert report.booksize == 1_000_000.0
    assert report.cost_profile == "AlphaBaseline"
    assert report.buy_fee == 0.0005
    assert report.sell_fee == 0.0015
    assert report.buy_slippage == 0.001
    assert report.sell_slippage == 0.001
    assert report.deterministic_fingerprint
    assert json.loads(report.to_json())["deterministic_fingerprint"] == (
        report.deterministic_fingerprint
    )


def test_lib_factor_backtest_qcut_valuation_projection(tmp_path):
    lab = _cr072_lab(tmp_path)
    factor_run, backtest, _ = _cr072_configs(lab)
    report = lab.result(
        lab.submit(
            al.TaskGraph(
                tasks=[backtest.to_spec(), factor_run.to_spec()],
                edges=[],
                version="v1",
            )
        )
    )
    assert report.qcut_labels["schema_version"] == "qcut-label-carrier.v1"
    assert report.signed_weights["schema_version"] == "factor-weight-matrix.v1"
    marks = report.result["valuation_marks"]
    assert len(marks["prices"]) == len(report.dates) * len(report.instruments)
    assert marks["payload_fingerprint"]


def test_factor_warehouse_native_strat_flow(strat_journey):
    """The accepted real-lake warehouse releases feed the native LightGBM Strat owner."""
    required = {
        "FactorCandidate",
        "FactorReserveConfig",
        "FactorBatchTestConfig",
        "FactorRunConfig",
        "SynthesizeConfig",
        "Strat",
    }
    retired = {"FactorRegisterConfig", "RegisterReport", "ScreenConfig", "FactorSet"}
    assert required <= set(al.__all__)
    assert not retired & set(al.__all__)
    model = strat_journey.model
    assert isinstance(model, al.Strat)
    assert model.method == "lgbm"
    assert model.release_ids == list(strat_journey.release_ids)
    assert model.fingerprint


# ---------------------------------------------------------------------------
# cr-046 (T6 batch 2): lib I-09~I-18 nine lock tests
# ---------------------------------------------------------------------------


def lib_b5_three_place_sync():
    """lib I-09: B5 roster three-place sync (16 missing classes completed)."""
    pyi = _pyi_classes()
    core = _core_classes()
    exported = set(al.__all__)
    assert pyi == exported and exported == (core | _PYTHON_SUGAR_EXPORTS)
    for name in (
        "DataEnv",
        "DataSource",
        "ExecConfig",
        "MineConfig",
        "BacktestConfig",
        "ReconcileConfig",
        "Factor",
        "MineRecommendations",
        "BacktestReport",
        "ResearchPackage",
        "ExecutionReconcileReport",
        "PaperSession",
        "PaperReport",
        "Fill",
    ):
        assert name in exported, name


def lib_paper_session_lab_gated():
    """lib I-10: the production execution plane is created only via AlfarsLab.paper_session (no standalone constructor)."""
    lab = al.AlfarsLab.from_env()
    assert hasattr(lab, "paper_session")
    with pytest.raises(TypeError):
        al.PaperSession()  # no public constructor: created only via lab.paper_session


def lib_result_lab_only():
    """lib I-11: task reports are accessed only via AlfarsLab.result (no direct engine access)."""
    lab = al.AlfarsLab.from_env()
    assert hasattr(lab, "result")


def lib_book_optimize_only():
    """lib I-12: Book is produced only by the OptimizeConfig task (no bare construction)."""
    with pytest.raises(TypeError):
        al.Book()


def lib_production_data_isolated():
    """lib I-13: production data isolation — closed DataEnv scope vocabulary + paper_session only via lab."""
    with pytest.raises(ValueError):
        al.DataEnv(
            scope="sandbox",
            sources=[],
            default_1d="ch",
            default_tick="pq",
            calendar_source="cal",
            master_source="m",
        )
    src = al.DataSource(name="ch", kind="clickhouse", capabilities=["1d"], params={})
    env = al.DataEnv(
        scope="research",
        sources=[src],
        default_1d="ch",
        default_tick="ch",
        calendar_source="cal",
        master_source="m",
    )
    assert env.scope == "research"


def lib_credentials_env_only():
    """lib I-14: credentials never land in DataSource parameters (only via .env)."""
    with pytest.raises(ValueError):
        al.DataSource(
            name="ch",
            kind="clickhouse",
            capabilities=["1d"],
            params={"api_key": "secret"},
        )
    # cr-057alpha §C (F-6): the shared five-word vocabulary (config.rs) —
    # "password" is rejected too.
    with pytest.raises(ValueError):
        al.DataSource(
            name="ch",
            kind="clickhouse",
            capabilities=["1d"],
            params={"db_password": "x"},
        )
    ok = al.DataSource(name="ch", kind="clickhouse", capabilities=["1d"], params={})
    assert ok.name == "ch"


def lib_portfolio_persistable():
    """lib I-15: Portfolio is persistable (portfolio_id for refresh/production references)."""
    for name in (
        "Portfolio",
        "PortfolioConfig",
        "PortfolioDailySnapshot",
        "PortfolioFill",
        "PortfolioMatchingConfig",
        "PortfolioOrder",
        "PortfolioReconstructionSegment",
        "PortfolioSleeve",
    ):
        assert hasattr(al, name)
    assert hasattr(al.PortfolioConfig, "to_spec")
    assert not hasattr(al, "LegacyPortfolio")
    assert not hasattr(al, "LegacyPortfolioConfig")


def lib_task_window_within_lab_range():
    """lib I-17: task-level window containment (lab time authority) — windows validated via lab.set_data_range."""
    lab = al.AlfarsLab.from_env()
    assert hasattr(lab, "set_data_range")
    assert hasattr(lab, "refresh")


def lib_portfolio_config_only():
    """lib I-18: LegacyPortfolio* Python exports are retired; PortfolioConfig owns the surface."""
    assert not hasattr(al, "LegacyPortfolioConfig")
    assert not hasattr(al, "LegacyPortfolio")
    assert hasattr(al.PortfolioConfig, "to_spec")


# ---------------------------------------------------------------------------
# cr-057alpha (batch 6): declarative startup config (lib-surface §1.2-bis-2)
# — fail-closed anchor (§3.5 invariant row) + config startup journey anchor
# ---------------------------------------------------------------------------

# CH-only baseline (no filesystem / network involvement: the ClickHouse
# source is constructed, never connected). Mutations of this text drive the
# fail-closed branch matrix — mirrors the Rust-side config.rs BASE fixture.
_CONFIG_BASE = """
version = 1

[env]
scope = "research"

[[data.sources]]
name = "ch_a"
kind = "clickhouse"
transport = "BatchPull"
params = { table = "stock_1d" }

[[data.sources]]
name = "ch_b"
kind = "clickhouse"
transport = "BatchPull"
params = { table = "stock_1d" }

[[data.datasets]]
name = "ds_a"
source = "ch_a"
frequency = "1d"

[[data.datasets]]
name = "ds_b"
source = "ch_b"
frequency = "1d"

[[data.composites]]
name = "comp"
frequency = "1d"
rule_version = "v1"
fields = { close = "ds_a", volume = "ds_b" }
"""


def _write_config(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def lib_config_startup_fail_closed(tmp_path):
    """cr-057alpha §C parse discipline (lib-surface §3.5): bad TOML / unknown
    domain / unknown key in a known domain / unknown version / dangling
    references / credential-vocabulary keys = explicit startup-time Python
    exception; the lab never enters a half-configured state."""
    # Baseline sanity: the CH-only fixture boots.
    al.AlfarsLab.from_config(_write_config(tmp_path, "base.toml", _CONFIG_BASE))

    cases = {
        "bad_toml": "version = [not toml",
        "unknown_domain": _CONFIG_BASE + "\n[lab]\nx = 1\n",
        "unknown_key": _CONFIG_BASE.replace('scope = "research"', 'scope = "research"\nbogus = 1'),
        "unknown_version": _CONFIG_BASE.replace("version = 1", "version = 2"),
        "missing_version": _CONFIG_BASE.replace("version = 1\n", ""),
        "dangling_route": _CONFIG_BASE.replace(
            "[[data.sources]]", '[data.routes]\n"1d" = "nope"\n\n[[data.sources]]', 1
        ),
        "dangling_dataset_source": _CONFIG_BASE.replace('source = "ch_a"', 'source = "ch_nope"'),
        "dangling_composite_member": _CONFIG_BASE.replace('close = "ds_a"', 'close = "ds_nope"'),
        "credential_key_params": _CONFIG_BASE.replace(
            'params = { table = "stock_1d" }',
            'params = { table = "stock_1d", password = "x" }',
            1,
        ),
        "credential_key_rename": _CONFIG_BASE.replace(
            'params = { table = "stock_1d" }',
            'params = { table = "stock_1d" }\nrename = { api_secret = "close" }',
            1,
        ),
    }
    for name, text in cases.items():
        try:
            al.AlfarsLab.from_config(_write_config(tmp_path, f"{name}.toml", text))
        except ValueError:
            continue
        raise AssertionError(f"case {name}: config must be rejected at startup")

    # §F retirement: the dict placeholder is gone — a dict input is a
    # TypeError pointing at the path form (empty dict ≡ from_env).
    with pytest.raises(TypeError):
        al.AlfarsLab.from_config({})
    # PathLike is accepted alongside str.
    al.AlfarsLab.from_config(str(_write_config(tmp_path, "str.toml", _CONFIG_BASE)))


# The finalized sample boots against a parquet hive root. A missing
# fixture is a hard failure at boot (from_config -> register_source ->
# validate_hive_layout fails closed), never a silent skip. Booting needs
# no ClickHouse reachability (the CH client is a transport configuration;
# first network contact happens at sync).
_HIVE_FIXTURE = REPO_ROOT / "target" / "tmp" / "cr057alpha_config_anchor" / "hive_lake"

# Spec §C v1.5 finalized sample, verbatim except the parquet root (the
# post-migration hive location → the real-data hive fixture) — the `fields`
# inline table is single-lined in the spec text itself (TOML 1.0).
_SPEC_SAMPLE = """
version = 1

[env]
scope = "research"            # research | production

[instrument]
master_source = "ch_main"     # optional: master data source reference

[[instrument.symbols]]
symbol = "600731.SH"
asset_class = "equity"        # data-surface AssetClass lowercase serde form

[data.routes]                 # frequency → dataset name (physical or synthetic); key = Frequency prefix + "tick"
"1d"  = "stock_1d"            # this sample = minimal 1d closed loop (all routes references must be declared; dangling = startup Err)

[[data.sources]]              # physical source; params carry only non-sensitive connection info (credentials only via .env, I-14)
name = "ch_main"
kind = "clickhouse"           # clickhouse | parquet | csv (closed vocabulary)
transport = "BatchPull"       # frozen Capability vocabulary: Stream | BatchPull | FileScan | ManualEntry
params = { host = "192.0.2.10", port = "8123", database = "market", table = "stock_1d" }
rename = { code = "symbol", date = "trade_date", vol = "volume" }   # physical columns → canonical names

[[data.sources]]
name = "pq_1d"
kind = "parquet"
transport = "FileScan"
params = { root = "/data/alfars/stock_1d" }
rename = { code = "symbol", date = "trade_date", vol = "volume", pre_close = "prev_close" }

[[data.datasets]]             # physical dataset: dataset:source = 1:1 (discipline unchanged); frequency = sole carrier of the frequency capability
name = "stock_1d_ch"
source = "ch_main"
frequency = "1d"

[[data.datasets]]
name = "stock_1d_pq"
source = "pq_1d"
frequency = "1d"
partition_keys = ["trade_date"]   # hive partition keys for file-based sources (optional; partition column type = string)

[[data.market_inputs]]        # cr-064 three-part declaration: one market-data table per market; per-symbol binding retired
market = "CN"
frequency = "1d"
dataset = "stock_1d"

[[data.composites]]           # canonical namespace composition: field → authoritative member (uniquely selected by intersection)
name = "stock_1d"
frequency = "1d"
rule_version = "v1"
fields = { close = "stock_1d_pq", open = "stock_1d_pq", high = "stock_1d_pq", low = "stock_1d_pq", prev_close = "stock_1d_pq", vwap = "stock_1d_pq", volume = "stock_1d_ch", amount = "stock_1d_ch", adj_factor = "stock_1d_ch", pe = "stock_1d_ch", pb = "stock_1d_ch" }
"""


def lib_config_startup_journey(tmp_path):
    """Config startup journey: the finalized sample boots via from_config;
    routes dispatch returns the dataset name; an undeclared frequency is a
    hard error; the three-place sync (pyi / __all__ / _core registration
    block) holds. A missing hive fixture hard-fails the boot."""
    sample = _SPEC_SAMPLE.replace("/data/alfars/stock_1d", str(_HIVE_FIXTURE))
    lab = al.AlfarsLab.from_config(_write_config(tmp_path, "spec.toml", sample))
    assert hasattr(lab, "submit")  # a working lab, same assembly as from_env

    # Routes dispatch on the DataEnv face (values = dataset names, as in the
    # sample's [data.routes]); the declared defaults are dataset names here,
    # so no source-name check applies (migration-period dual semantics).
    ch = al.DataSource(name="ch_main", kind="clickhouse", capabilities=["1d"], params={})
    pq = al.DataSource(name="pq_1d", kind="parquet", capabilities=["1d"], params={})
    env = al.DataEnv(
        scope="research",
        sources=[ch, pq],
        default_1d="stock_1d",
        default_tick=None,
        calendar_source="ch_main",
        master_source="ch_main",
        routes={"1d": "stock_1d"},
    )
    assert env.resolve("close", "1d") == "stock_1d"
    for undeclared in ("tick", "5m", "1m"):
        with pytest.raises(ValueError):
            env.resolve("close", undeclared)

    # Exact-key routing (acceptance F-3): "1mn" must not fall onto the "1m"
    # entry (prefix matching would misroute month bars to minute bars).
    dual = al.DataEnv(
        scope="research",
        sources=[ch],
        default_1d=None,
        default_tick=None,
        calendar_source="ch_main",
        master_source="ch_main",
        routes={"1m": "stock_1m", "1mn": "stock_1mn"},
    )
    assert dual.resolve("close", "1m") == "stock_1m"
    assert dual.resolve("close", "1mn") == "stock_1mn"

    # Binding-layer field retention (DEBT-068 minimal face): sources /
    # calendar_source / master_source stay retrievable; both defaults are
    # explicitly optional (str | None).
    assert [s.name for s in env.sources] == ["ch_main", "pq_1d"]
    assert env.calendar_source == "ch_main"
    assert env.master_source == "ch_main"
    assert env.default_1d == "stock_1d"
    assert env.default_tick is None
    assert env.routes == {"1d": "stock_1d"}

    # Legacy form (no routes): the table derives from the two defaults —
    # pre-routes resolve behavior preserved; undeclared frequency hard-errors.
    legacy = al.DataEnv(
        scope="research",
        sources=[ch],
        default_1d="ch_main",
        default_tick="ch_main",
        calendar_source="ch_main",
        master_source="ch_main",
    )
    assert legacy.resolve("close", "1d") == "ch_main"
    assert legacy.resolve("price", "tick") == "ch_main"
    assert legacy.routes == {"1d": "ch_main", "tick": "ch_main"}
    with pytest.raises(ValueError):
        legacy.resolve("close", "5m")

    # Three-place sync: pyi classes == __all__ == _core + Python sugar exports.
    assert _pyi_classes() == set(al.__all__) == (_core_classes() | _PYTHON_SUGAR_EXPORTS)


# ---------------------------------------------------------------------------
# cr-057beta (batch 4): DataSyncConfig binding + construction-time validation
# (lib-surface §3 signature + §3.5 I-21 lock test)
# ---------------------------------------------------------------------------


def lib_datasync_config_flow():
    """cr-057beta §B / lib-surface §3.5 I-21: DataSyncConfig — roster
    three-place sync, to_spec() emits the DataSync station 4-tuple contract
    (window None -> two empty strings), and construction-time fail-closed
    validation maps to ValueError (empty dataset / illegal mode / malformed
    window date / window start > end). No registry contact at construction
    (the symbol-bound check is station-time).

    Submit path: a well-formed spec passes the submit gate of a from_env lab;
    the DataSync station itself requires a config-assembled data environment
    (from_config), so no live-backend sync journey runs here — result() must
    fail closed (explicit error, never a fabricated report). The live
    DataSync -> Pool journey is locked by the cargo-side real-data anchors
    (cr-057beta batch 5)."""
    # Roster three-place sync (I-21 / I-01): pyi == __all__ == _core block,
    # DataSyncConfig present in all three.
    assert "DataSyncConfig" in _pyi_classes()
    assert "DataSyncConfig" in _core_classes()
    assert "DataSyncConfig" in al.__all__

    # to_spec(): kind + 4-tuple inputs [dataset, window start, window end, mode].
    cfg = al.DataSyncConfig(dataset="stock_1d_ch", window=("2025-01-02", "2025-01-03"), mode="full")
    spec = cfg.to_spec()
    assert spec.kind == "DataSync"
    assert spec.inputs == ["stock_1d_ch", "2025-01-02", "2025-01-03", "full"]

    # window None = full coverage window -> two empty strings (station contract).
    none_spec = al.DataSyncConfig(dataset="stock_1d_ch", window=None, mode="incremental").to_spec()
    assert none_spec.inputs == ["stock_1d_ch", "", "", "incremental"]

    # Submit gate accepts the well-formed spec; the station needs a
    # config-assembled data env, so result() must fail closed here.
    lab = al.AlfarsLab.from_env()
    lab.set_cutoff("2024-06-30")  # covers the 2024 window (I-52 mutual validation)
    lab.set_data_range("2024-01-01", "2025-01-01")
    task_id = lab.submit(al.TaskGraph(tasks=[spec], edges=[], version="v1"))
    assert task_id
    with pytest.raises(RuntimeError):
        lab.result(task_id)

    # Construction-time fail-closed validation (spec §3) -> ValueError.
    with pytest.raises(ValueError, match="dataset must be non-empty"):
        al.DataSyncConfig(dataset="  ", window=None, mode="full")
    with pytest.raises(ValueError, match='mode must be "full" or "incremental"'):
        al.DataSyncConfig(dataset="stock_1d_ch", window=None, mode="bogus")
    with pytest.raises(ValueError, match="window start must be <= end"):
        al.DataSyncConfig(dataset="stock_1d_ch", window=("2025-01-03", "2025-01-02"), mode="full")
    with pytest.raises(ValueError, match="invalid window date"):
        al.DataSyncConfig(dataset="stock_1d_ch", window=("not-a-date", "2025-01-02"), mode="full")
    with pytest.raises(ValueError, match="invalid window date"):
        al.DataSyncConfig(dataset="stock_1d_ch", window=("2025-01-02", "2025-13-01"), mode="full")
    with pytest.raises(ValueError, match="window dates must be YYYY-MM-DD"):
        al.DataSyncConfig(
            dataset="stock_1d_ch", window=("2025-01-02-03", "2025-01-04"), mode="full"
        )


# ---------------------------------------------------------------------------
# cr-060: FactorRun/MatrixScreen Python closure on the canonical real-data
# path. Every value comes from Tushare -> DataSync -> Pool -> FactorRun.
# ---------------------------------------------------------------------------

_CR060_WINDOW = ("2024-06-12", "2024-06-14")
# cr-064: one mixed table per family; two instruments read the same table.
_CR060_FACTOR_DATASET = "factor_1d"
_CR060_MARKET_DATASET = "stock_1d"


def _real_tushare_root() -> Path:
    override = os.environ.get("ALFARS_TEST_TUSHARE_ROOT")
    if override:
        root = Path(override)
    else:
        config_path = Path.home() / ".alfars" / "config.toml"
        if not config_path.is_file():
            raise AssertionError(
                "real Tushare config is required; set ALFARS_TEST_TUSHARE_ROOT "
                "or configure ~/.alfars/config.toml"
            )
        with config_path.open("rb") as stream:
            config = tomllib.load(stream)
        configured = config.get("paths", {}).get("save_dir")
        if not configured:
            raise AssertionError("real Tushare root is absent from ~/.alfars/config.toml")
        root = Path(configured)
    if not root.is_dir():
        raise AssertionError(f"real Tushare root is unavailable: {root}")
    return root


def _cr060_tushare_config(tmp_path: Path) -> Path:
    root = json.dumps(str(_real_tushare_root()))
    config = f"""
version = 1

[env]
scope = "research"

[data]
calendar_source = "tushare_daily"

[data.routes]
"1d" = "factor_1d"

[[data.sources]]
name = "tushare_daily"
kind = "tushare"
transport = "FileScan"
params = {{ root = {root} }}
rename = {{ ts_code = "symbol", trade_date = "trade_date", open = "open", close = "close", pre_close = "prev_close", vol = "volume", amount = "amount", adj_factor = "adj_factor" }}
derive = ["vwap"]

[[data.datasets]]
name = "stock_1d"
source = "tushare_daily"
frequency = "1d"

[[data.datasets]]
name = "factor_1d"
source = "tushare_daily"
frequency = "1d"

[[data.market_inputs]]
market = "CN"
frequency = "1d"
dataset = "stock_1d"
"""
    return _write_config(tmp_path, "cr060-tushare.toml", config)


def _cr060_lab(
    tmp_path: Path,
    *,
    factor_window: tuple[str, str] = _CR060_WINDOW,
    sync_window: tuple[str, str] | None = None,
) -> al.AlfarsLab:
    lab = al.AlfarsLab.from_config(_cr060_tushare_config(tmp_path))
    # Vendor observations are on 2026-08-15. Instant cutoffs are exclusive.
    # The cutoff follows the wall clock: the lake's trade_cal is republished
    # by every fetch (lineage created_at advances), so a pinned cutoff goes
    # stale as soon as the calendar's current publication postdates it
    # (VersionNotVisible, PIT fail-closed — observed 2026-08-17).
    lab.set_cutoff(datetime.now(UTC))
    start = date.fromisoformat(factor_window[0])
    end = date.fromisoformat(factor_window[1])
    lab.set_data_range(start, end)
    sync_window = sync_window or factor_window
    for dataset in (_CR060_FACTOR_DATASET, _CR060_MARKET_DATASET):
        spec = al.DataSyncConfig(
            dataset=dataset,
            window=sync_window,
            mode="full",
        ).to_spec()
        task_id = lab.submit(al.TaskGraph(tasks=[spec], edges=[], version="v1"))
        assert lab.rerun(task_id).state == "Succeeded"
    return lab


_CR072_FACTOR_WINDOW = ("2024-06-03", "2024-06-21")
_CR072_SYNC_WINDOW = ("2024-06-03", "2024-06-25")


def _cr072_lab(tmp_path: Path) -> al.AlfarsLab:
    return _cr060_lab(
        tmp_path,
        factor_window=_CR072_FACTOR_WINDOW,
        sync_window=_CR072_SYNC_WINDOW,
    )


def _cr072_configs(
    lab: al.AlfarsLab,
) -> tuple[al.FactorRunConfig, al.FactorBacktestConfig, al.DiagConfig]:
    fid = _register_close_factor(lab)
    factor_run = al.FactorRunConfig(
        fid,
        "x = close; x",
        "CN",
        universe=_SURFACE_UNIVERSE,
    )
    backtest = al.FactorBacktestConfig(
        factor_run=factor_run,
        bins=2,
        booksize=1_000_000.0,
        capacity_booksize=1_000_000.0,
        folds=[
            (
                ("2024-06-03", "2024-06-04"),
                ("2024-06-07", "2024-06-11"),
            )
        ],
        final_holdout=("2024-06-14", "2024-06-17"),
        max_task_allocation_bytes=1_000_000_000,
        participation_cap=0.05,
    )
    diag = al.DiagConfig(factor_run=factor_run, backtest=backtest)
    return factor_run, backtest, diag


def _register_factor(
    lab: al.AlfarsLab,
    expression: str,
    *,
    direction: str = "long",
) -> str:
    candidate_name = {
        "x = close; x": "lib-surface-close",
        "cs_rank(close)": "lib-surface-close-rank",
    }.get(expression, f"lib-surface-{expression}")
    candidate_name = f"{candidate_name}-{direction}"
    _define_surface_universe(lab)
    reservation = lab.factor.reserve(
        _surface_candidate(candidate_name, expression, direction),
    )
    assert isinstance(reservation, al.FactorReservation)
    return str(reservation.factor_id)


def _register_close_factor(lab: al.AlfarsLab) -> str:
    return _register_factor(lab, "x = close; x")


def _run_real_factor(
    lab: al.AlfarsLab,
    factor_id: str,
    *,
    direction: str = "long",
) -> al.Factor:
    config = al.FactorRunConfig(
        factor_id,
        "x = close; x",
        "CN",
        direction=direction,
        universe=_SURFACE_UNIVERSE,
    )
    task_id = lab.submit(al.TaskGraph(tasks=[config.to_spec()], edges=[], version="v1"))
    factor = lab.result(task_id)
    assert isinstance(factor, al.Factor)
    return factor


def _real_factor_screen(
    tmp_path: Path,
) -> tuple[al.Factor, al.FactorScreenReport]:
    lab = _cr060_lab(tmp_path)
    factor = _run_real_factor(lab, _register_close_factor(lab))
    config = al.FactorScreenConfig(
        factor=factor,
        bins=2,
        nav_mode="Compound",
        capital=1.0,
        buy_fee=0.0,
        sell_fee=0.0,
        buy_slippage=0.0,
        sell_slippage=0.0,
        participation_cap=0.05,
    )
    task_id = lab.submit(al.TaskGraph(tasks=[config.to_spec()], edges=[], version="v1"))
    report = lab.result(task_id)
    assert isinstance(report, al.FactorScreenReport)
    return factor, report


def lib_factorrun_config_flow(tmp_path):
    """I-22: FactorRun is CN-only and consumes canonical Pool refs under the
    lab research cutoff."""
    for cls in (
        "FactorRunConfig",
        "FactorScreenConfig",
        "FactorScreenReport",
        "LayerReport",
        "LegReport",
        "LongShortReport",
    ):
        assert cls in al.__all__

    config = al.FactorRunConfig("1", "close", "CN")
    assert json.loads(config.to_spec().inputs[3]) == {"direction": "long"}
    reverse = al.FactorRunConfig("1", "close", "CN", direction="reverse")
    assert json.loads(reverse.to_spec().inputs[3]) == {"direction": "reverse"}

    for invalid in (
        lambda: al.FactorRunConfig("", "close", "CN"),
        lambda: al.FactorRunConfig("1", "  ", "CN"),
        lambda: al.FactorRunConfig("1", "close", "A"),
        lambda: al.FactorRunConfig("1", "close", "CN", direction="bogus"),
    ):
        with pytest.raises(ValueError):
            invalid()

    lab = _cr060_lab(tmp_path)
    factor = _run_real_factor(lab, _register_close_factor(lab))
    assert factor.market == "CN"
    assert factor.direction == "long"


def lib_factor_panel_numpy_surface(tmp_path):
    """I-24: Factor exposes the canonical date × instrument plane directly;
    Python performs no reshape, JSON decode, or axis inference."""
    lab = _cr060_lab(tmp_path)
    factor_id = _register_close_factor(lab)
    factor = _run_real_factor(lab, factor_id)

    assert isinstance(factor.values, np.ndarray)
    assert factor.values.dtype == np.dtype(np.float64)
    assert factor.values.shape == (len(factor.dates), len(factor.instruments))
    assert factor.values.shape[0] == 3
    assert factor.values.shape[1] >= 2
    assert len(factor.missing) == factor.values.shape[0]
    assert all(len(row) == factor.values.shape[1] for row in factor.missing)
    assert factor.lag_sessions == 1
    assert all(reason == "Missing" for reason in factor.missing[0])
    assert all(reason is None for row in factor.missing[1:] for reason in row)
    assert np.isnan(factor.values[0]).all()
    assert np.isfinite(factor.values[1:]).all()
    assert set(factor.datasets) == {_CR060_FACTOR_DATASET}
    assert set(factor.data_versions) == {_CR060_FACTOR_DATASET}
    assert all(factor.data_versions.values())
    assert factor.rows == factor.dates
    # cr-064: one mixed factor table — the singular accessor is valid again
    # (the multi-dataset ambiguity the ValueError guarded is gone).
    assert factor.dataset == _CR060_FACTOR_DATASET

    # Stable named-PIT releases do not accept a caller-selected static subset:
    # the real Data-resolved participation mask owns the complete axis.
    assert len(factor.instruments) >= 2


def lib_matrix_screen_config_flow(tmp_path):
    """I-23: the screen request carries the canonical FactorRun PanelWire;
    qcut weights are station-owned and market authority comes from the
    startup-validated market bindings."""
    factor, report = _real_factor_screen(tmp_path)
    config = al.FactorScreenConfig(
        factor=factor,
        bins=2,
        nav_mode="Compound",
        capital=1.0,
    )
    spec = config.to_spec()
    assert spec.kind == "MatrixScreenRun"
    assert len(spec.inputs) == 6
    request = json.loads(spec.inputs[0])
    assert set(request) == {"schema_version", "factor", "bins"}
    assert request["schema_version"] == "matrix-weights.v1"
    assert request["bins"] == 2

    factor_record = request["factor"]
    assert factor_record["format_version"] == 2
    assert factor_record["deterministic_fingerprint"] == factor.deterministic_fingerprint
    panel = factor_record["panel"]
    assert panel["schema_version"] == "panel.v1"
    assert panel["layout"] == "channel_date_instrument_c"
    assert panel["channel_count"] == 1
    instruments = len(factor.instruments)
    assert instruments >= 2
    cells = len(factor.dates) * instruments
    assert panel["dates"] == factor.dates
    assert panel["instruments"] == factor.instruments
    assert len(panel["values"]) == cells
    assert len(panel["missing"]) == cells
    assert panel["values"][:instruments] == [None] * instruments
    assert panel["missing"][:instruments] == ["Missing"] * instruments
    assert json.loads(spec.inputs[1]) == {"market": {"schema_version": "market-input-bindings.v1"}}
    assert [layer.bin for layer in report.layers] == [0, 1]
    assert all(len(layer.nav) == len(report.dates) for layer in report.layers)
    assert all(len(layer.returns) == len(report.dates) for layer in report.layers)
    assert report.long_short is not None
    assert len(report.dates) == len(factor.dates)
    assert len(set(report.dates)) == len(factor.dates)
    assert len(report.instruments) == instruments
    assert len(set(report.instruments)) == instruments

    with pytest.raises(ValueError, match="bins must be >= 2"):
        al.FactorScreenConfig(
            factor=factor,
            bins=1,
            nav_mode="Compound",
            capital=1.0,
        )
    with pytest.raises(ValueError, match="nav_mode"):
        al.FactorScreenConfig(
            factor=factor,
            bins=2,
            nav_mode="Bogus",
            capital=1.0,
        )
    with pytest.raises(ValueError, match="capital must be > 0"):
        al.FactorScreenConfig(
            factor=factor,
            bins=2,
            nav_mode="Compound",
            capital=0.0,
        )


def lib_cr058_quick_fixes():
    """Existing orchestration verbs and reconcile escaping stay stable."""
    lab = al.AlfarsLab.from_env()
    for verb in ("refresh", "paper_session", "import_package"):
        assert hasattr(lab, verb)
    config = al.ReconcileConfig(plan_id='a"b')
    assert json.loads(config.to_spec().inputs[0]) == {"plan_id": 'a"b'}
    assert "FactorValueRecord" not in al.__all__
    assert "FactorValueRecord" not in _pyi_classes()
    assert "FactorValueRecord" not in _core_classes()


def lib_factorrun_direction_reverse(tmp_path):
    """Reverse direction is owned by its stable release and realized once at evaluation."""
    lab = _cr060_lab(tmp_path)
    long_id = _register_close_factor(lab)
    reverse_id = _register_factor(lab, "x = close; x", direction="reverse")
    long_factor = _run_real_factor(lab, long_id, direction="long")
    reverse_factor = _run_real_factor(lab, reverse_id, direction="reverse")
    np.testing.assert_array_equal(reverse_factor.values, -long_factor.values)
    assert reverse_factor.direction == "reverse"
    assert reverse_factor.expression == "x = close; x"
    assert reverse_factor.normalization == "neg(expr)"
    assert reverse_factor.deterministic_fingerprint != long_factor.deterministic_fingerprint


def lib_direction_instance_metadata(tmp_path):
    """Direction metadata is release-local; opposite directions use distinct FactorIds."""
    lab = _cr060_lab(tmp_path)
    long_id = _register_close_factor(lab)
    reverse_id = _register_factor(lab, "x = close; x", direction="reverse")
    long_factor = _run_real_factor(lab, long_id, direction="long")
    reverse_factor = _run_real_factor(lab, reverse_id, direction="reverse")
    assert long_factor.id != reverse_factor.id
    assert long_factor.direction == "long"
    assert reverse_factor.direction == "reverse"
    assert long_factor.normalization == ""
    assert reverse_factor.normalization == "neg(expr)"
    np.testing.assert_array_equal(reverse_factor.values, -long_factor.values)


def lib_matrix_screen_legs_read(tmp_path):
    """Long-short and leg DateSeries projections remain readable."""
    _, report = _real_factor_screen(tmp_path)
    long_short = report.long_short
    assert long_short.direction == "long"
    assert len(long_short.returns) == len(report.dates)
    for index, value in enumerate(long_short.returns):
        legs = long_short.long_leg.returns[index] + long_short.short_leg.returns[index]
        assert abs(value - legs) < 1e-9
    assert abs(long_short.spread - (long_short.nav[-1][1] - 1.0)) < 1e-9


def lib_factorrun_config_injection_multi_instrument(tmp_path):
    """cr-064 (G-2): the FactorRunConfig sugar path injects per-instrument
    refs over the mixed route table — one submit computes the real named-PIT
    panel (dates × Data-resolved universe), no explicit refs needed."""
    lab = _cr060_lab(tmp_path)
    fid = _register_factor(lab, "cs_rank(close)")
    cfg = al.FactorRunConfig(
        str(fid),
        "cs_rank(close)",
        "CN",
        universe=_SURFACE_UNIVERSE,
    )
    task_id = lab.submit(al.TaskGraph(tasks=[cfg.to_spec()], edges=[], version="v1"))
    factor = lab.result(task_id)
    assert factor.values.shape[0] == 3
    assert factor.values.shape[1] >= 2
    assert all(reason == "Missing" for reason in factor.missing[0])
    assert all(reason is None for row in factor.missing[1:] for reason in row)
    # Cross-sectional ranks are finite after the declared one-session lag.
    assert np.isfinite(factor.values[1:]).all()


def lib_config_instrument_batch_symbols(tmp_path):
    """cr-065: the batch supply form — `symbols = [...]` under [instrument]
    (equity assumed) — parses into the same supply set as the
    array-of-tables form; duplicates still Err."""
    root = _real_tushare_root()
    batch = f"""
version = 1

[env]
scope = "research"

[instrument]
symbols = ["000001.SZ", "000002.SZ"]

[data]
calendar_source = "tushare_daily"

[data.routes]
"1d" = "stock_1d"

[[data.sources]]
name = "tushare_daily"
kind = "tushare"
transport = "FileScan"
params = {{ root = "{root}" }}
rename = {{ ts_code = "symbol", trade_date = "trade_date", close = "close", vol = "volume", amount = "amount", adj_factor = "adj_factor" }}
derive = ["vwap"]

[[data.datasets]]
name = "stock_1d"
source = "tushare_daily"
frequency = "1d"
"""
    import pathlib
    import tempfile

    import alfars as al

    with tempfile.TemporaryDirectory() as td:
        path = pathlib.Path(td) / "batch.toml"
        path.write_text(batch)
        lab = al.AlfarsLab.from_config(str(path))
        # The batch supply reaches the runtime and remains non-empty: a
        # named-universe run therefore fails closed instead of silently
        # intersecting the static supply with the PIT universe.
        lab.set_cutoff("2025-06-30")
        lab.set_data_range("2024-01-01", "2024-12-31")
        tid = lab.data.sync("stock_1d", mode="full", window=("2024-06-12", "2024-06-14"))
        assert lab.rerun(tid).state == "Succeeded"
        factor_id = _register_factor(lab, "cs_rank(close)")
        cfg = al.FactorRunConfig(
            factor_id,
            "cs_rank(close)",
            "CN",
            universe=_SURFACE_UNIVERSE,
        )
        task_id = lab.submit(al.TaskGraph(tasks=[cfg.to_spec()], edges=[], version="v1"))
        with pytest.raises(RuntimeError, match="double-pins"):
            lab.result(task_id)
    dup = batch.replace('["000001.SZ", "000002.SZ"]', '["000001.SZ", "000001.SZ"]')
    with tempfile.TemporaryDirectory() as td:
        path = pathlib.Path(td) / "dup.toml"
        path.write_text(dup)
        with pytest.raises(ValueError, match="duplicate"):
            al.AlfarsLab.from_config(str(path))


def test_alfars_lab_docstrings_af064():
    """AF-064 / AF-003: AlfarsLab and its factory classmethods retain runtime __doc__ strings."""
    assert (al.AlfarsLab.__doc__ or "").strip(), "AlfarsLab.__doc__ must be non-empty"
    from_cfg_doc = al.AlfarsLab.from_config.__doc__ or ""
    assert "version = 1" in from_cfg_doc
    assert "[env]" in from_cfg_doc
    assert "[data]" in from_cfg_doc
    assert "[[data.sources]]" in from_cfg_doc
    assert "[[data.datasets]]" in from_cfg_doc
    assert "/home/" not in from_cfg_doc
    for attr in (
        "from_env",
        "from_parquet",
        "from_dataframe",
        "from_data_spec",
        "from_research_store",
        "panel",
    ):
        doc = getattr(al.AlfarsLab, attr).__doc__
        assert isinstance(doc, str) and doc.strip(), f"AlfarsLab.{attr}.__doc__ is missing/empty"


def test_af106_core_declarative_runtime_docstrings():
    """AF-106: core declarative classes and methods expose non-empty runtime __doc__ strings."""
    targets = [
        ("AlfarsLab.predict_live", al.AlfarsLab.predict_live),
        ("AlfarsLab.run_pipeline", al.AlfarsLab.run_pipeline),
        ("AlfarsLab.run_pipelines", al.AlfarsLab.run_pipelines),
        ("AlfarsLab.run_pseudo_prod", al.AlfarsLab.run_pseudo_prod),
        ("AlfarsLab.audit_parity", al.AlfarsLab.audit_parity),
        ("AlfarsLab.backtest_many", al.AlfarsLab.backtest_many),
        ("AlfarsLab.record_factor_trial", al.AlfarsLab.record_factor_trial),
        ("AlfarsLab.query_factor_ledger", al.AlfarsLab.query_factor_ledger),
        ("AlfarsLab.record_strategy_trial", al.AlfarsLab.record_strategy_trial),
        ("AlfarsLab.query_strategy_ledger", al.AlfarsLab.query_strategy_ledger),
        ("Pipeline", al.Pipeline),
        ("Pipeline.from_json", al.Pipeline.from_json),
        ("ExecutionSpec", al.ExecutionSpec),
        ("LinearSpec", al.LinearSpec),
        ("LgbmSpec", al.LgbmSpec),
        ("BlendSpec", al.BlendSpec),
        ("BookSpec", al.BookSpec),
        ("TrialLedgerConfig", al.TrialLedgerConfig),
        ("BacktestResult.tearsheet", al.BacktestResult.tearsheet),
        ("BacktestComparison.summary_table", al.BacktestComparison.summary_table),
        ("PipelineComparison", al.PipelineComparison),
        ("PseudoProdResult", al.PseudoProdResult),
        ("FactorLedgerReport", al.FactorLedgerReport),
        ("StrategyLedgerReport", al.StrategyLedgerReport),
    ]
    for label, obj in targets:
        doc = getattr(obj, "__doc__", None)
        assert isinstance(doc, str) and doc.strip(), f"{label}.__doc__ must be non-empty"

    opt_doc = al.BookSpec.__doc__ or ""
    assert "Sigma" in opt_doc, "BookSpec.__doc__ must document Sigma covariance scaling"
    assert "daily" in opt_doc.lower() and "variance" in opt_doc.lower(), (
        "BookSpec.__doc__ must document daily return variance scaling for Sigma"
    )
