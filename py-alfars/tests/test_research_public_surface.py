"""Installed-wheel reflection anchor for the frozen factor property roster."""

from __future__ import annotations

import ast
import importlib.metadata
import inspect
import json
import sys
import types
from pathlib import Path

import pytest

import alfars as al
from alfars import _core

_FROZEN_PROPERTIES: dict[str, tuple[tuple[str, str], ...]] = {
    "FactorBatchTestConfig": (
        ("candidates", "list[FactorCandidate]"),
        ("family", "str"),
        ("fdr_method", 'Literal["bh", "by"]'),
        ("fdr_alpha", "float"),
        ("minimum_effect", "float"),
        ("desired_power", "float"),
        ("actor", "str"),
        ("reason", "str"),
        ("window", "tuple[str, str]"),
        ("folds", "list[tuple[tuple[str, str], tuple[str, str]]]"),
        ("final_holdout", "tuple[str, str]"),
        ("bins", "int"),
        ("booksize", "float"),
        ("capacity_booksize", "float"),
        ("participation_cap", "float"),
        ("max_task_allocation_bytes", "int"),
    ),
    "FactorBatchEntry": (
        ("candidate_id", "str"),
        ("definition_id", "str"),
        ("release_id", "str"),
        ("factor_id", "int"),
        ("value_id", "str"),
        ("performance_id", "str | None"),
        ("attempt_id", "str"),
        ("representative_id", "str"),
        (
            "disposition",
            (
                'Literal["registered", "rejected", "kept_valid", "marked_due", '
                '"revalidated", "remains_due", "exact_alias"]'
            ),
        ),
        (
            "lifecycle",
            ('Literal["sandbox", "candidate", "registered", "rejected", "invalidated", "retired"]'),
        ),
        ("freshness", 'Literal["valid", "due", "invalid"]'),
        ("raw_p_value", "float | None"),
        ("effective_p_value", "float"),
        ("adjusted_q_value", "float"),
        ("observed_effect", "float | None"),
        ("minimum_effect", "float"),
        ("meets_minimum_effect", "bool"),
        ("power_status", 'Literal["adequate", "inadequate", "not_evaluated"]'),
        ("out_of_sample_verdict", 'Literal["fresh", "reused"]'),
    ),
    "FactorBatchReport": (
        ("family_id", "str"),
        ("policy_id", "str"),
        ("trigger", 'Literal["cohort", "policy_revision"]'),
        ("cohort_id", "str | None"),
        ("warehouse_batch_id", "str"),
        ("entries", "list[FactorBatchEntry]"),
        ("accepted", "list[FactorBatchEntry]"),
        ("rejected", "list[FactorBatchEntry]"),
        ("due", "list[FactorBatchEntry]"),
        ("aliases", "list[FactorBatchEntry]"),
        ("lifecycle_updates", "list[FactorWarehouseRecord]"),
        ("max_task_allocation_bytes", "int"),
        ("planned_peak_bytes", "int"),
        ("planned_parallel_representatives", "int"),
        ("cpu_permits", "int"),
        ("multiple_testing_fingerprint", "str"),
        ("similarity_fingerprint", "str | None"),
        ("decision_event_ids", "list[str]"),
        ("source_batch_digest", "str"),
    ),
    "FactorWarehouseRecord": (
        ("release_id", "str"),
        ("definition_id", "str"),
        ("display_name", "str"),
        ("alias_count", "int"),
        ("tags", "list[str]"),
        ("factor_id", "int"),
        ("family_id", "str"),
        ("policy_id", "str"),
        ("cohort_id", "str | None"),
        ("attempt_id", "str | None"),
        ("value_id", "str | None"),
        ("performance_id", "str | None"),
        ("warehouse_batch_id", "str"),
        ("decision_event_id", "str"),
        (
            "decision",
            (
                'Literal["reserve", "register", "reject", "mark_due", "revalidate", '
                '"confirm_valid", "confirm_due", "invalidate", "retire"]'
            ),
        ),
        (
            "admission_rejections",
            (
                'list[Literal["multiple_testing_not_selected", "holdout_not_fresh", '
                '"minimum_effect_not_met", "power_not_adequate"]]'
            ),
        ),
        (
            "lifecycle",
            ('Literal["sandbox", "candidate", "registered", "rejected", "invalidated", "retired"]'),
        ),
        ("freshness", 'Literal["valid", "due", "invalid"]'),
        ("adjusted_q_value", "float | None"),
        ("observed_effect", "float | None"),
        ("power_status", 'Literal["adequate", "inadequate", "not_evaluated"] | None'),
        ("out_of_sample_verdict", 'Literal["fresh", "reused"] | None'),
        ("actor", "str"),
        ("reason", "str"),
        ("event_sequence", "int"),
        ("at_micros", "int"),
        ("is_current", "bool"),
    ),
}


def _installed_stub() -> Path:
    prefix = Path(sys.prefix).resolve(strict=True)
    distribution = importlib.metadata.distribution("alfars")
    distribution_root = Path(distribution.locate_file("")).resolve(strict=True)
    assert distribution_root.is_relative_to(prefix)

    direct_url = distribution.read_text("direct_url.json")
    if direct_url is not None:
        provenance = json.loads(direct_url)
        assert provenance.get("dir_info", {}).get("editable") is not True

    package_init = Path(al.__file__).resolve(strict=True)
    native_module = Path(_core.__file__).resolve(strict=True)
    stub = package_init.with_name("__init__.pyi").resolve(strict=True)
    repository_package = Path(__file__).resolve(strict=True).parents[1] / "alfars"
    for artifact in (package_init, native_module, stub):
        assert artifact.is_relative_to(prefix)
        assert artifact.is_relative_to(distribution_root)
        assert not artifact.is_relative_to(repository_package)

    recorded_paths = {
        Path(distribution.locate_file(recorded)).resolve(strict=True)
        for recorded in distribution.files or ()
    }
    assert {package_init, native_module, stub} <= recorded_paths
    assert package_init == distribution_root / "alfars" / "__init__.py"
    assert stub == distribution_root / "alfars" / "__init__.pyi"
    assert native_module.parent == package_init.parent
    return stub


def _normalized_annotation(annotation: ast.expr) -> str:
    return ast.unparse(annotation)


def _expected_annotation(annotation: str) -> str:
    return _normalized_annotation(ast.parse(annotation, mode="eval").body)


def _stub_class(module: ast.Module, class_name: str) -> ast.ClassDef:
    matches = [
        node for node in module.body if isinstance(node, ast.ClassDef) and node.name == class_name
    ]
    assert len(matches) == 1
    return matches[0]


def _is_property(method: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return (
        len(method.decorator_list) == 1
        and isinstance(method.decorator_list[0], ast.Name)
        and method.decorator_list[0].id == "property"
    )


def _assert_stub_class(
    module: ast.Module,
    class_name: str,
    expected: tuple[tuple[str, str], ...],
) -> None:
    class_node = _stub_class(module, class_name)
    methods = [
        node
        for node in class_node.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    property_methods = [method for method in methods if _is_property(method)]
    actual = tuple(
        (
            method.name,
            _normalized_annotation(method.returns) if method.returns is not None else "",
        )
        for method in property_methods
    )
    normalized_expected = tuple(
        (name, _expected_annotation(annotation)) for name, annotation in expected
    )
    assert actual == normalized_expected

    for method in methods:
        assert not any(
            isinstance(decorator, ast.Attribute) and decorator.attr in {"setter", "deleter"}
            for decorator in method.decorator_list
        )

    public_methods = tuple(
        method.name
        for method in methods
        if not method.name.startswith("_") and not _is_property(method)
    )
    if class_name == "FactorBatchTestConfig":
        assert public_methods == ("to_spec",)
        to_spec = next(method for method in methods if method.name == "to_spec")
        assert not to_spec.decorator_list
        assert [argument.arg for argument in to_spec.args.posonlyargs] == []
        assert [argument.arg for argument in to_spec.args.args] == ["self"]
        assert not to_spec.args.vararg
        assert not to_spec.args.kwonlyargs
        assert not to_spec.args.kwarg
        assert not to_spec.args.defaults
        assert _normalized_annotation(to_spec.returns) == "TaskSpec"
    else:
        assert public_methods == ()


def _assert_runtime_class(
    class_name: str,
    expected: tuple[tuple[str, str], ...],
) -> None:
    package_class = getattr(al, class_name)
    core_class = getattr(_core, class_name)
    assert package_class is core_class

    property_names = tuple(name for name, _annotation in expected)
    descriptors = {
        name: member
        for name, member in package_class.__dict__.items()
        if isinstance(member, types.GetSetDescriptorType)
    }
    assert set(descriptors) == set(property_names)
    for name in property_names:
        descriptor = descriptors[name]
        assert type(descriptor) is types.GetSetDescriptorType
        assert inspect.isgetsetdescriptor(descriptor)
        assert descriptor.__name__ == name
        assert descriptor.__objclass__ is package_class

    public_names = {name for name in package_class.__dict__ if not name.startswith("_")}
    expected_public = set(property_names)
    if class_name == "FactorBatchTestConfig":
        expected_public.add("to_spec")
        to_spec = inspect.getattr_static(package_class, "to_spec")
        assert type(to_spec) is types.MethodDescriptorType
        assert str(inspect.signature(to_spec)) == "(self, /)"
    assert public_names == expected_public


def test_factor_frozen_property_roster_exact() -> None:
    stub = _installed_stub()
    module = ast.parse(stub.read_text(encoding="utf-8"), filename=str(stub))

    assert tuple(map(len, _FROZEN_PROPERTIES.values())) == (16, 19, 19, 27)
    for class_name, expected in _FROZEN_PROPERTIES.items():
        _assert_stub_class(module, class_name, expected)
        _assert_runtime_class(class_name, expected)

    for class_name in ("FactorBatchEntry", "FactorBatchReport", "FactorWarehouseRecord"):
        with pytest.raises(TypeError):
            getattr(al, class_name)()
