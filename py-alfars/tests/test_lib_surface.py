"""lib-surface invariant anchors + offline AlfarsLab operational governance coverage.

Synthetic-data discipline: this test constructs no numeric/market data; it only validates
the three-place Python surface, `.pyi` signature parity, fail-closed startup configuration,
and the in-memory operational governance state machine (real audit/persistence backends).
"""

from __future__ import annotations

import ast
import importlib.metadata
import inspect
import re
import tomllib
from pathlib import Path

import pytest

import alfars as al

REPO_ROOT = Path(__file__).resolve().parents[2]
PY_ROOT = REPO_ROOT / "py-alfars"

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
    "ClusterNS",
    "DataNS",
    "FactorNS",
    "MlNS",
    "OptNS",
    "StratNS",
    "UniverseNS",
}
_PYTHON_SUGAR_EXPORTS: set[str] = set()

_RETIRED_LEGACY_EXPORTS = {
    "BacktestConfig",
    "BacktestReport",
    "BacktestRunRecord",
    "Book",
    "BundleNS",
    "ChinaStyleExposureDimension",
    "ChinaStyleExposureSet",
    "DataSyncConfig",
    "DiagConfig",
    "ExecConfig",
    "FactorBacktestConfig",
    "FactorBacktestReport",
    "FactorBatchTestConfig",
    "FactorHistory",
    "FactorResearch",
    "FactorReserveConfig",
    "FactorRunConfig",
    "FactorScreenConfig",
    "FactorScreenReport",
    "FactorTestReport",
    "FactorValueRecord",
    "FactorWarehouseRecord",
    "GateEvidence",
    "LegacyPortfolio",
    "LegacyPortfolioConfig",
    "MineNS",
    "MineProviderSelection",
    "MineWorkflowRun",
    "OptRun",
    "OptimizeConfig",
    "PaperReport",
    "PaperSession",
    "Portfolio",
    "PortfolioConfig",
    "ReconcileConfig",
    "ResearchBundleRoot",
    "ResearchPackage",
    "RetryPolicy",
    "RunReport",
    "Strat",
    "SynthesizeConfig",
    "TaskGraph",
    "TaskSpec",
    "UniverseDefinition",
}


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
            r"(?:#\[[^\]]+\]\s*)*(?:pub(?:\([^)]+\))?\s+)?struct\s+(\w+)",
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
        for name in re.findall(
            r"m\.add_function\(wrap_pyfunction!\((?:\w+::)*(\w+),\s*m\)\?\)\?;", source
        )
        if not name.startswith("_")
    }


def _core_classes() -> set[str]:
    import alfars._core as core

    return {name for name in dir(core) if not name.startswith("_")}


def test_three_place_sync():
    """I-01/I-47/ADR-023: recompute all source rosters on the streamlined v1.0 surface."""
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
    meta_ver = importlib.metadata.version("alfars")
    assert meta_ver == cargo_pep440, (
        f"AF-039 package metadata version drift: importlib.metadata.version('alfars')={meta_ver} "
        f"!= expected {cargo_pep440}"
    )
    if cargo_ver == cargo_pep440:
        assert meta_ver == al.__version__, (
            f"AF-039 version drift: importlib.metadata.version('alfars')={meta_ver} "
            f"!= alfars.__version__={al.__version__}"
        )
    assert (len(classes), len(functions), len(imported), len(exported), len(pyi), len(core)) == (
        91,
        31,
        124,
        124,
        131,
        124,
    )
    assert _B24_PUBLIC_NAMES <= classes & imported & exported & pyi
    assert not (_RETIRED_LEGACY_EXPORTS & (classes | imported | exported | pyi | core)), (
        f"Retired legacy exports leaked back into public surface: "
        f"{sorted(_RETIRED_LEGACY_EXPORTS & (classes | imported | exported | pyi | core))}"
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
        "ClusterNS": type(_probe.cluster),
        "DataNS": type(_probe.data),
        "FactorNS": type(_probe.factor),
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
        "BatchOrthIcReport",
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
        "MlNS",
        "OnlineExpertResult",
        "OptNS",
        "PipelineComparison",
        "PipelineRun",
        "PseudoProdResult",
        "QuantileReport",
        "QuantileReportCollection",
        "StratNS",
        "StratNeuralResearch",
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
    """ADR-020 Stage 3: dead B4 stub AlfarsLab.run() has been removed."""
    lab = al.AlfarsLab.from_env()
    assert not hasattr(lab, "run")
    lab.close()


def test_config_error_to_exception():
    """I-03: config validation failures map to Python exceptions (no panic)."""
    with pytest.raises(ValueError):
        al.FactorCandidate(name="blank-expr", expression="  ")
    with pytest.raises(ValueError):
        al.GateRequest(kind="NoSuchGateKind", inputs=[])
    lab = al.AlfarsLab.from_env()
    with pytest.raises(ValueError):
        lab.set_data_range("2025-01-01", "2024-01-01")
    lab.close()


def test_internal_types_hidden():
    """I-04/ADR-023: internal implementation types and retired legacy verbs are not exposed."""
    core_names = _core_classes()
    for internal in ("StoredGraph", "StoreState", "TaskOutcome", "GateCtx"):
        assert internal not in core_names
    lab = al.AlfarsLab.from_env()
    assert not hasattr(lab, "_private")
    for retired in (
        "calc",
        "run_multi",
        "mine_factors",
        "run_opt",
        "set_duration",
        "submit",
        "cancel",
        "rerun",
        "preflight",
        "result",
        "results",
        "bundle",
        "mine",
        "import_package",
        "refresh",
        "paper_session",
    ):
        assert not hasattr(lab, retired), f"Retired AlfarsLab attribute still present: {retired}"
    lab.close()


def test_lab_ops_smoke():
    """End-to-end offline ops governance smoke on real in-memory audit/persistence backends."""
    lab = al.AlfarsLab.from_env()
    lab.set_cutoff("2024-06-30")
    lab.set_data_range("2024-01-01", "2025-01-01")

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
    lab.close()


def test_production_data_isolated():
    """I-13: closed DataEnv scope vocabulary and exact-key frequency routing."""
    with pytest.raises(ValueError):
        al.DataEnv(
            scope="sandbox",
            sources=[],
            default_1d="ch",
            default_tick="pq",
            calendar_source="cal",
            master_source="m",
        )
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
    assert env.scope == "research"
    assert env.resolve("close", "1d") == "stock_1d"
    for undeclared in ("tick", "5m", "1m"):
        with pytest.raises(ValueError):
            env.resolve("close", undeclared)

    # Exact-key routing: "1mn" must not fall onto "1m".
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

    assert [s.name for s in env.sources] == ["ch_main", "pq_1d"]
    assert env.calendar_source == "ch_main"
    assert env.master_source == "ch_main"
    assert env.default_1d == "stock_1d"
    assert env.default_tick is None
    assert env.routes == {"1d": "stock_1d"}

    # Fallback routes derived from defaults when explicit routes are omitted.
    defaults_only = al.DataEnv(
        scope="research",
        sources=[ch],
        default_1d="ch_main",
        default_tick="ch_main",
        calendar_source="ch_main",
        master_source="ch_main",
    )
    assert defaults_only.resolve("close", "1d") == "ch_main"
    assert defaults_only.resolve("price", "tick") == "ch_main"
    assert defaults_only.routes == {"1d": "ch_main", "tick": "ch_main"}
    with pytest.raises(ValueError):
        defaults_only.resolve("close", "5m")


def test_credentials_env_only():
    """I-14: credentials never land in DataSource parameters (only via .env)."""
    with pytest.raises(ValueError):
        al.DataSource(
            name="ch",
            kind="clickhouse",
            capabilities=["1d"],
            params={"api_key": "secret"},
        )
    with pytest.raises(ValueError):
        al.DataSource(
            name="ch",
            kind="clickhouse",
            capabilities=["1d"],
            params={"db_password": "x"},
        )
    ok = al.DataSource(name="ch", kind="clickhouse", capabilities=["1d"], params={})
    assert ok.name == "ch"


# CH-only baseline (no filesystem / network involvement: ClickHouse client is constructed,
# never connected). Mutations of this TOML drive the fail-closed startup matrix.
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


def test_config_startup_fail_closed(tmp_path):
    """Fail-closed TOML startup validation: malformed/dangling/credential configs reject cleanly."""
    lab = al.AlfarsLab.from_config(_write_config(tmp_path, "base.toml", _CONFIG_BASE))
    lab.close()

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
        with pytest.raises(ValueError, match=r".+"):
            al.AlfarsLab.from_config(_write_config(tmp_path, f"{name}.toml", text))

    with pytest.raises(TypeError):
        al.AlfarsLab.from_config({})
    lab_str = al.AlfarsLab.from_config(str(_write_config(tmp_path, "str.toml", _CONFIG_BASE)))
    lab_str.close()


def test_alfars_lab_docstrings_af064():
    """AF-064 / AF-003: AlfarsLab and its factory classmethods retain runtime __doc__ strings."""
    assert (al.AlfarsLab.__doc__ or "").strip(), "AlfarsLab.__doc__ must be non-empty"
    from_cfg_doc = al.AlfarsLab.from_config.__doc__ or ""
    assert "version = 1" in from_cfg_doc
    assert "[env]" in from_cfg_doc
    assert "[data]" in from_cfg_doc
    assert "[[data.sources]]" in from_cfg_doc
    assert "[[data.datasets]]" in from_cfg_doc
    assert ("/" + "home/") not in from_cfg_doc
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


def test_all_exports_non_empty_docstrings_and_key_user_docs_af158():
    """AF-158: every public `__all__` export has a non-empty `__doc__`, and key
    declarative specs document exact financial semantics without internal AF/CR IDs.
    """
    missing = [
        name
        for name in al.__all__
        if not isinstance(getattr(getattr(al, name), "__doc__", None), str)
        or not getattr(al, name).__doc__.strip()
    ]
    assert not missing, f"Public __all__ exports missing runtime __doc__: {missing}"

    book_doc = al.BookSpec.__doc__ or ""
    for needle in (
        "1/2",
        "Sigma",
        "daily return variance",
        "O(1)",
        "U_entry",
        "disqualified_policy",
        "U_hold",
        "ewma",
        "cov_halflife",
        "cov_diag_shrink",
        "drift_band",
        "max_hold_days",
        "equal_group",
        "group_risk_budgets",
        "equal_weight",
        "active_risk",
        "max_active_weight",
        "net_bounds",
        "rebalance_anchor",
    ):
        assert needle in book_doc, f"BookSpec.__doc__ missing key guidance: {needle!r}"

    ts_doc = al.TableSource.__doc__ or ""
    for needle in ("from_clickhouse", "frequency", "timestamp_col", "session_clock"):
        assert needle in ts_doc, f"TableSource.__doc__ missing {needle!r}"

    ch_doc = al.TableSource.from_clickhouse.__doc__ or ""
    for needle in (
        "date_format",
        "auto",
        "date",
        "ymd_int",
        "ymd_str",
        "ymd_iso",
        "datetime",
        "readonly=1",
    ):
        assert needle in ch_doc, f"TableSource.from_clickhouse.__doc__ missing {needle!r}"

    univ_doc = al.UniverseSpec.__doc__ or ""
    for needle in ("name", "expr", "parent", "description"):
        assert needle in univ_doc, f"UniverseSpec.__doc__ missing {needle!r}"
    assert "exclusions" not in univ_doc.lower(), "UniverseSpec.__doc__ must not carry stale fields"
    assert "liquidity filter" not in univ_doc.lower(), (
        "UniverseSpec.__doc__ must not carry stale fields"
    )

    clk_doc = al.SessionClock.__doc__ or ""
    for needle in ("cn_equity", "cn_futures", "20:00", "T+1", "utc_24x7", "custom"):
        assert needle in clk_doc, f"SessionClock.__doc__ missing {needle!r}"

    tl_doc = al.TrialLedgerConfig.__doc__ or ""
    for needle in ("store_dir", "mode", "asset_class", "is_val_max_date"):
        assert needle in tl_doc, f"TrialLedgerConfig.__doc__ missing {needle!r}"

    for label, doc in (
        ("BookSpec", book_doc),
        ("TableSource", ts_doc),
        ("TableSource.from_clickhouse", ch_doc),
        ("UniverseSpec", univ_doc),
        ("SessionClock", clk_doc),
        ("TrialLedgerConfig", tl_doc),
    ):
        assert not re.search(r"\b(?:AF|CR)-\d+\b", doc), (
            f"{label}.__doc__ should not expose internal tracking IDs to end users"
        )
