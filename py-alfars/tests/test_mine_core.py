"""Offline unit, oracle-parity, and binding-contract tests for L3 ``alfars-mine`` (ADR-019 Stage 3).

All panels and requests in this module are 100% synthetic mathematical/contract fixtures with
zero private lake reads, zero network calls, and zero optional third-party dependencies.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

import alfars as al
from tests.oracles import mining_gp_oracle as oracle


class _CustomMapping(Mapping[str, Any]):
    """Minimal non-dict ``Mapping`` verifying duck-typed panel field extraction."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


def _synthetic_panels() -> tuple[
    dict[str, list[list[float]]],
    list[list[float]],
    dict[str, list[list[float]]],
    list[list[float]],
]:
    """Deterministic synthetic 2-field (T=6, N=4) train/validation panels + returns."""
    train_close = [
        [1.0, 2.0, 4.0, 10.0],
        [2.0, 4.0, 5.0, 12.0],
        [3.0, 6.0, 7.0, 15.0],
        [4.0, 8.0, 10.0, 19.0],
        [5.0, 10.0, 14.0, 24.0],
        [6.0, 12.0, 19.0, 30.0],
    ]
    train_volume = [
        [100.0, 50.0, 200.0, 150.0],
        [90.0, 70.0, 180.0, 160.0],
        [110.0, 60.0, 210.0, 140.0],
        [80.0, 85.0, 175.0, 170.0],
        [120.0, 75.0, 195.0, 155.0],
        [95.0, 65.0, 205.0, 165.0],
    ]
    train_ret = [
        [0.01, 0.02, 0.03, 0.05],
        [0.01, 0.03, 0.04, 0.06],
        [0.02, 0.03, 0.05, 0.07],
        [0.01, 0.04, 0.05, 0.08],
        [0.02, 0.03, 0.06, 0.09],
        [0.01, 0.04, 0.05, 0.08],
    ]
    val_close = [
        [1.5, 3.0, 5.0, 11.0],
        [2.5, 4.5, 6.5, 13.5],
        [3.2, 6.2, 8.1, 16.2],
        [4.1, 8.4, 11.0, 20.1],
        [5.3, 10.2, 14.8, 25.4],
        [6.4, 12.1, 18.9, 31.0],
    ]
    val_volume = [
        [105.0, 55.0, 195.0, 145.0],
        [88.0, 72.0, 182.0, 162.0],
        [112.0, 58.0, 212.0, 138.0],
        [82.0, 86.0, 173.0, 172.0],
        [118.0, 74.0, 197.0, 153.0],
        [96.0, 66.0, 204.0, 166.0],
    ]
    val_ret = [
        [0.01, 0.02, 0.04, 0.06],
        [0.01, 0.03, 0.04, 0.07],
        [0.02, 0.03, 0.05, 0.08],
        [0.01, 0.03, 0.05, 0.07],
        [0.02, 0.04, 0.06, 0.09],
        [0.01, 0.03, 0.05, 0.08],
    ]
    return (
        {"close": train_close, "volume": train_volume},
        train_ret,
        {"close": val_close, "volume": val_volume},
        val_ret,
    )


def _sample_external_decl_json() -> str:
    return json.dumps(
        {
            "provider": "deepseek",
            "model": "deepseek-v4-flash",
            "request_template": "Return factor JSON candidates.",
            "max_candidates": 4,
            "timeout_micros": 60_000_000,
            "temperature": 0.2,
            "max_tokens": 1024,
            "max_response_bytes": 65_536,
            "endpoint": "https://api.deepseek.com/chat/completions",
            "api_key_file": "~/.config/alfars/credentials/ds-mine.key",
        }
    )


# ---------------------------------------------------------------------------
# 1. Hermetic Stdlib-Only Isolation of ``mining_gp_oracle``
# ---------------------------------------------------------------------------


def test_mining_gp_oracle_hermetic_isolation_under_import_blocker() -> None:
    """Verify ``mining_gp_oracle`` imports and executes all 5 families using Python stdlib ONLY."""
    blocked = {
        "numpy",
        "scipy",
        "statsmodels",
        "sklearn",
        "cvxpy",
        "clarabel",
        "lightgbm",
        "pandas",
        "polars",
        "pyarrow",
        "vectorbt",
        "alfars",
    }

    class _StrictBlocker:
        def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
            root = fullname.split(".", 1)[0]
            if root in blocked:
                raise ImportError(f"blocked dependency: {fullname}")
            return None

    blocker = _StrictBlocker()
    saved = sys.modules.pop("tests.oracles.mining_gp_oracle", None)
    sys.meta_path.insert(0, blocker)
    try:
        mod = importlib.import_module("tests.oracles.mining_gp_oracle")

        # Family 1: xorshift64* (including zero-state guard) & derive_gp_seed
        seq_zero, _ = mod.oracle_xorshift64_star(0, 4)
        seq_fallback, _ = mod.oracle_xorshift64_star(mod.XORSHIFT_ZERO_FALLBACK, 4)
        assert seq_zero == seq_fallback
        assert all(v != 0 for v in seq_zero)
        seed = mod.oracle_derive_gp_seed("a" * 64, "b" * 64, "c" * 64, 1_700_000_000_000_000, 7)
        assert isinstance(seed, int) and 0 <= seed <= mod.U64_MAX

        # Family 2: fingerprint & 5-stage allocation plan
        req = {
            "objective": "rank_ic",
            "universe": [1, 2, 3],
            "operators": ["add", "ts_mean"],
            "fields": ["close", "volume"],
            "train": {"start": 1, "end": 10},
            "validation": {"start": 11, "end": 15},
            "test": None,
            "budget": 20,
            "max_task_allocation_bytes": 1 << 20,
            "source": "Gp",
        }
        fp = mod.oracle_mine_request_fingerprint(req)
        assert fp == "42acee827773960f1731095224c89b9433936296cd005b20e19fa90a91925288"
        plan = mod.oracle_plan_mine_allocation(req)
        assert plan["planned_peak_bytes"] > 0

        # Family 3: independent recursive-descent grammar check
        ok = mod.oracle_validate_mine_grammar("1d:close + 1d:volume", ["add"], ["close", "volume"])
        assert ok["admitted"] is True and ok["depth"] == 2

        # Family 4: numeric equivalence clustering & shortlist
        drafts = [
            mod.OracleDraft(0, "1d:close", "1d:close", 0.5, [1.0, 2.0, 3.0, 4.0]),
            mod.OracleDraft(1, "neg(1d:close)", "neg(1d:close)", -0.5, [-1.0, -2.0, -3.0, -4.0]),
        ]
        clustered = mod.oracle_numeric_equivalence_cluster(drafts)
        assert clustered[0][1].disposition == "Distinct"
        assert clustered[1][1].disposition == "NumericEquivalent"
        shortlist = mod.oracle_rank_shortlist(clustered, {"1d:close": 0.4}, 2)
        assert shortlist["confidence"] == "medium"

        # Family 5: recommendation resolution & 3-state CAS state machine
        resolved = mod.oracle_resolve_recommended_expressions(
            [{"expression": "1d:close", "canonical_expression": "1d:close", "validation_score": 0.4}],
            [("1d:close", 0.4)],
        )
        assert resolved == [("1d:close", "1d:close", 0.4)]
        trace = mod.oracle_provider_checkpoint_state_machine([{"op": "inspect"}])
        assert trace[0].state_after == "Absent"
    finally:
        sys.meta_path.remove(blocker)
        if saved is not None:
            sys.modules["tests.oracles.mining_gp_oracle"] = saved


# ---------------------------------------------------------------------------
# 2. Family 1 Golden Vectors: xorshift64* & derive_gp_seed
# ---------------------------------------------------------------------------


def test_oracle_xorshift64_and_derive_gp_seed_golden_vectors() -> None:
    """Verify exact 0-bit parity with Rust golden vectors in ``alfars-mine::records``."""
    req = {
        "objective": "rank_ic",
        "universe": [1, 2, 3],
        "operators": ["add", "ts_mean"],
        "fields": ["close", "volume"],
        "train": {"start": 1, "end": 10},
        "validation": {"start": 11, "end": 15},
        "test": None,
        "budget": 20,
        "max_task_allocation_bytes": 1 << 20,
        "source": "Gp",
    }
    req_fp = oracle.oracle_mine_request_fingerprint(req)
    assert req_fp == "42acee827773960f1731095224c89b9433936296cd005b20e19fa90a91925288"
    derived = oracle.oracle_derive_gp_seed(req_fp, "a" * 64, "b" * 64, 1_700_000_000_000_000, 7)
    assert derived == 0xC573_892B_1D7E_6238

    # Edge seeds: 0 (guarded), 1, 42, u64::MAX must all produce full-width non-zero streams
    for seed in (0, 1, 7, 42, oracle.U64_MAX):
        vals, nxt = oracle.oracle_xorshift64_star(seed, 8)
        assert len(vals) == 8
        assert nxt != 0
        assert len(set(vals)) == 8


# ---------------------------------------------------------------------------
# 3. Family 3: ``alfars.validate_mine_grammar`` vs Independent Oracle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expr", "ops", "fields", "max_depth", "expected_admitted", "expected_reason"),
    [
        ("1d:close + 1d:volume", ["add", "sub"], ["close", "volume"], 6, True, None),
        ("ts_mean(1d:close, 5)", ["ts_mean"], ["close", "volume"], 6, True, None),
        ("neg(1d:close)", ["neg"], ["close"], 6, True, None),
        ("-1d:close", ["neg"], ["close"], 6, True, None),
        ("1d:close", ["add"], ["close"], 1, True, None),
        # Depth boundary: depth == 6 admitted, depth == 7 rejected
        (
            "neg(neg(neg(neg(neg(1d:close)))))",
            ["neg"],
            ["close"],
            6,
            True,
            None,
        ),
        (
            "neg(neg(neg(neg(neg(neg(1d:close))))))",
            ["neg"],
            ["close"],
            6,
            False,
            "complexity_limit_exceeded",
        ),
        ("(1d:close + 1d:volume) * 1d:close", ["add", "mul"], ["close", "volume"], 2, False, "complexity_limit_exceeded"),
        # Rejection precedence: ParseError > OperatorNotAllowed > FieldNotAllowed > ComplexityLimitExceeded
        ("1d:close +", ["add"], ["close"], 6, False, "parse_error"),
        ("unknown_op(1d:close)", ["add"], ["close"], 6, False, "parse_error"),
        ("1d:close * 1d:high", ["add"], ["close"], 1, False, "operator_not_allowed"),
        ("ts_mean(1d:close, 5)", ["add"], ["close"], 6, False, "operator_not_allowed"),
        ("1d:close + 1d:high", ["add"], ["close"], 1, False, "field_not_allowed"),
        ("close + high", ["add"], ["close"], 6, False, "field_not_allowed"),
    ],
)
def test_validate_mine_grammar_parity_with_oracle(
    expr: str,
    ops: list[str],
    fields: list[str],
    max_depth: int,
    expected_admitted: bool,
    expected_reason: str | None,
) -> None:
    """Verify exact admission, rejection precedence, depth, and closure parity against oracle."""
    got = al.validate_mine_grammar(expr, ops, fields, max_depth=max_depth)
    exp = oracle.oracle_validate_mine_grammar(expr, ops, fields, max_depth=max_depth)

    assert got["admitted"] is expected_admitted is exp["admitted"]
    assert got["rejection_reason"] == expected_reason == exp["rejection_reason"]
    assert got["depth"] == exp["depth"]
    assert got["operators_used"] == exp["operators_used"]
    assert got["fields_used"] == exp["fields_used"]
    if expected_admitted:
        assert isinstance(got["canonical_expression"], str) and got["canonical_expression"]
        assert isinstance(got["node_count"], int) and got["node_count"] >= 1
    else:
        assert got["canonical_expression"] is None
        assert got["node_count"] is None


def test_validate_mine_grammar_input_validation() -> None:
    """Reject bad types, bare str/bytes sequences, duplicates, unknown ops, and bool/non-positive depth."""
    with pytest.raises(TypeError):
        al.validate_mine_grammar(123, ["add"], ["close"])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        al.validate_mine_grammar("1d:close", "add", ["close"])
    with pytest.raises(TypeError):
        al.validate_mine_grammar("1d:close", ["add"], b"close")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        al.validate_mine_grammar("1d:close", [], ["close"])
    with pytest.raises(ValueError):
        al.validate_mine_grammar("1d:close", ["add", "add"], ["close"])
    with pytest.raises(ValueError):
        al.validate_mine_grammar("1d:close", ["not_a_real_op"], ["close"])
    with pytest.raises(ValueError):
        al.validate_mine_grammar("1d:close", ["add"], [" "])
    with pytest.raises(ValueError):
        al.validate_mine_grammar("1d:close", ["add"], ["close"], max_depth=0)
    with pytest.raises(ValueError):
        al.validate_mine_grammar("1d:close", ["add"], ["close"], max_depth=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        al.validate_mine_grammar("1d:close", ["add"], ["close"], max_depth=None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. Family 2: ``alfars.plan_mine_allocation`` vs Independent Oracle
# ---------------------------------------------------------------------------


def test_plan_mine_allocation_gp_and_external_exact_oracle_parity() -> None:
    """Verify 0-bit fingerprint, 0-byte peak allocation, and exact-cap fixed-point boundary."""
    window = (("2024-01-01", "2024-01-10"), ("2024-01-11", "2024-01-20"), ("2024-01-21", "2024-01-25"))
    cfg_gp = al.MineConfig(
        "rank_ic",
        (1, 2, 3, 4),
        ("add", "ts_mean", "neg"),
        ("close", "volume"),
        window,
        500,
        1 << 28,
        "gp",
    )
    req_gp = {
        "objective": "rank_ic",
        "universe": [1, 2, 3, 4],
        "operators": ["add", "ts_mean", "neg"],
        "fields": ["close", "volume"],
        "train": window[0],
        "validation": window[1],
        "test": window[2],
        "budget": 500,
        "max_task_allocation_bytes": 1 << 28,
        "source": "Gp",
    }
    got = al.plan_mine_allocation(cfg_gp)
    exp = oracle.oracle_plan_mine_allocation(req_gp)

    for key in (
        "planned_peak_bytes",
        "max_task_allocation_bytes",
        "headroom_bytes",
        "budget",
        "source",
        "request_fingerprint",
        "gp_population_size",
        "gp_max_generations",
    ):
        assert got[key] == exp[key], f"mismatch on {key}: {got[key]} != {exp[key]}"
    assert cfg_gp.deterministic_fingerprint == exp["request_fingerprint"]

    # Operator order enters canonical identity
    cfg_reordered = al.MineConfig(
        "rank_ic",
        [1, 2, 3, 4],
        ["neg", "ts_mean", "add"],
        ["close", "volume"],
        window,
        500,
        1 << 28,
        "gp",
    )
    assert cfg_reordered.deterministic_fingerprint != cfg_gp.deterministic_fingerprint

    # Exact-cap fixed-point boundary: cap == planned_peak_bytes passes, cap - 1 fails with MemoryError
    peak = got["planned_peak_bytes"]
    cfg_exact = al.MineConfig(
        "rank_ic", [1, 2, 3, 4], ["add", "ts_mean", "neg"], ["close", "volume"], window, 500, peak, "gp"
    )
    exact_plan = al.plan_mine_allocation(cfg_exact)
    assert exact_plan["planned_peak_bytes"] == peak
    assert exact_plan["headroom_bytes"] == 0

    cfg_under = al.MineConfig(
        "rank_ic", [1, 2, 3, 4], ["add", "ts_mean", "neg"], ["close", "volume"], window, 500, peak - 1, "gp"
    )
    with pytest.raises(MemoryError):
        al.plan_mine_allocation(cfg_under)
    with pytest.raises(MemoryError):
        oracle.oracle_plan_mine_allocation({**req_gp, "max_task_allocation_bytes": peak - 1})

    # ExternalModel parity with external_body_bytes
    ext_json = _sample_external_decl_json()
    cfg_ext = al.MineConfig(
        "rank_ic",
        [1, 2, 3],
        ["add", "sub"],
        ["close", "volume"],
        (("2024-01-01", "2024-01-05"), ("2024-01-06", "2024-01-10"), None),
        20,
        1 << 26,
        "external_model",
        ext_json,
    )
    req_ext = {
        "objective": "rank_ic",
        "universe": [1, 2, 3],
        "operators": ["add", "sub"],
        "fields": ["close", "volume"],
        "train": ("2024-01-01", "2024-01-05"),
        "validation": ("2024-01-06", "2024-01-10"),
        "test": None,
        "budget": 20,
        "max_task_allocation_bytes": 1 << 26,
        "source": {"ExternalModel": json.loads(ext_json)},
    }
    got_ext = al.plan_mine_allocation(cfg_ext, external_body_bytes=4096)
    exp_ext = oracle.oracle_plan_mine_allocation(req_ext, external_body_bytes=4096)
    assert got_ext["planned_peak_bytes"] == exp_ext["planned_peak_bytes"]
    assert got_ext["request_fingerprint"] == exp_ext["request_fingerprint"]
    assert got_ext["source"] == "external_model"
    assert got_ext["gp_population_size"] is None
    assert got_ext["gp_max_generations"] is None


def test_plan_mine_allocation_validation_errors() -> None:
    """Reject unknown operators, non-MineConfig arguments, and bool/negative external_body_bytes."""
    cfg_unknown_op = al.MineConfig(
        "rank_ic",
        [1, 2],
        ["not_a_platform_operator"],
        ["close"],
        (("2024-01-01", "2024-01-05"), ("2024-01-06", "2024-01-10"), None),
        12,
        1 << 24,
        "gp",
    )
    with pytest.raises(ValueError, match="unknown Expr operator"):
        al.plan_mine_allocation(cfg_unknown_op)

    cfg_ok = al.MineConfig(
        "rank_ic",
        [1, 2],
        ["add"],
        ["close"],
        (("2024-01-01", "2024-01-05"), ("2024-01-06", "2024-01-10"), None),
        12,
        1 << 24,
        "gp",
    )
    with pytest.raises(TypeError):
        al.plan_mine_allocation({"not": "a MineConfig"})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        al.plan_mine_allocation(cfg_ok, external_body_bytes=-1)
    with pytest.raises(ValueError):
        al.plan_mine_allocation(cfg_ok, external_body_bytes=True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 5. Family 4 & ``alfars.run_gp_mine``: Determinism, Cache Parity, Dedup & Shortlist
# ---------------------------------------------------------------------------


def test_run_gp_mine_determinism_cache_parity_and_oracle_cross_check() -> None:
    """Verify GP determinism, cached vs uncached bit-parity, seed derivation, and recommendation resolution."""
    train_fields, train_ret, val_fields, val_ret = _synthetic_panels()

    res_a = al.run_gp_mine(
        _CustomMapping(train_fields),
        train_ret,
        _CustomMapping(val_fields),
        val_ret,
        ["add", "sub", "neg"],
        budget=18,
        seed=42,
        max_cache_bytes=0,
        task_id="mine-core-uncached",
    )
    res_b = al.run_gp_mine(
        train_fields,
        train_ret,
        val_fields,
        val_ret,
        ["add", "sub", "neg"],
        budget=18,
        seed=42,
        max_cache_bytes=0,
        task_id="mine-core-uncached",
    )
    res_cached = al.run_gp_mine(
        train_fields,
        train_ret,
        val_fields,
        val_ret,
        ["add", "sub", "neg"],
        budget=18,
        seed=42,
        max_cache_bytes=1 << 20,
        task_id="mine-core-uncached",
    )

    # Strict determinism across reruns
    assert res_a == res_b

    # Bit-identical search outputs between cached and uncached evaluators
    for key in (
        "declaration",
        "candidates",
        "recommendations",
        "resolved_recommendations",
        "confidence",
        "valid",
        "request_fingerprint",
        "derived_seed",
        "train_evaluations",
        "validation_evaluations",
    ):
        assert res_a[key] == res_cached[key], f"cache parity drift on {key}"

    # Cache telemetry reflects bounded cache allocation
    assert res_a["validation_cache_stats"]["max_bytes"] == 0
    assert res_a["validation_cache_stats"]["entries"] == 0
    assert res_cached["validation_cache_stats"]["max_bytes"] == 1 << 20
    assert res_cached["validation_cache_stats"]["entries"] >= 1
    assert res_cached["validation_cache_stats"]["allocated_bytes"] > 0

    # Budget conservation & GP declaration parity with oracle
    gp_plan = oracle.oracle_gp_execution_decl(18)
    assert res_a["declaration"]["population_size"] == gp_plan["population_size"]
    assert res_a["declaration"]["max_generations"] == gp_plan["max_generations"]
    assert res_a["declaration"]["elitism"] == gp_plan["elitism"]
    assert res_a["train_evaluations"] + res_a["validation_evaluations"] <= 18

    # Derived GP seed & request fingerprint 0-bit parity with independent stdlib oracle
    expected_req = {
        "objective": "rank_ic",
        "universe": [1, 2, 3, 4],
        "operators": ["add", "sub", "neg"],
        "fields": ["close", "volume"],
        "train": {"start": 1, "end": 6},
        "validation": {"start": 7, "end": 12},
        "test": None,
        "budget": 18,
        "max_task_allocation_bytes": 67_108_864,
        "source": "Gp",
    }
    expected_fp = oracle.oracle_mine_request_fingerprint(expected_req)
    assert res_a["request_fingerprint"] == expected_fp
    assert res_a["derived_seed"] == oracle.oracle_derive_gp_seed(
        expected_fp, "py-gp-mine-train", "py-gp-mine-validation", 0, 0
    )

    # Recommendation resolution & confidence tiering exact parity with oracle
    expected_resolved = oracle.oracle_resolve_recommended_expressions(
        res_a["candidates"], res_a["recommendations"]
    )
    assert res_a["resolved_recommendations"] == expected_resolved
    assert res_a["confidence"] == oracle.oracle_confidence_tier(len(res_a["recommendations"]))
    assert res_a["valid"] == (len(res_a["recommendations"]) > 0)

    # Cross-check exact lagged Rank IC of bare `1d:close` candidate if discovered
    close_train_ic, close_train_days = oracle.oracle_panel_mean_rank_ic(
        train_fields["close"], train_ret
    )
    assert close_train_days == 5 and math.isclose(close_train_ic, 1.0, abs_tol=1e-12)
    for cand in res_a["candidates"]:
        if cand["canonical_expression"] == "1d:close" and "Measured" in cand["train"]:
            assert math.isclose(
                cand["train"]["Measured"]["signed_mean_rank_ic"],
                close_train_ic,
                abs_tol=1e-12,
            )
            assert cand["train"]["Measured"]["measured_dates"] == close_train_days


def test_run_gp_mine_numeric_similarity_deduplication_and_oracle_clustering() -> None:
    """Verify ``|corr| >= 0.95`` numeric clustering on negated/collinear signals in Rust & oracle."""
    train_fields, train_ret, val_fields, val_ret = _synthetic_panels()
    # Add an exact linear twin (`twin = 2 * close + 10`) so `close`, `twin`, and `neg(close)` collide at |corr| == 1.0
    train_twin = [[2.0 * v + 10.0 for v in row] for row in train_fields["close"]]
    val_twin = [[2.0 * v + 10.0 for v in row] for row in val_fields["close"]]
    t_fields = {"close": train_fields["close"], "twin": train_twin}
    v_fields = {"close": val_fields["close"], "twin": val_twin}

    res = al.run_gp_mine(
        t_fields,
        train_ret,
        v_fields,
        val_ret,
        ["neg"],
        budget=20,
        seed=7,
    )
    dispositions = [c["equivalence"]["disposition"] for c in res["candidates"]]
    assert "Distinct" in dispositions
    assert "NumericEquivalent" in dispositions
    for cand in res["candidates"]:
        eq = cand["equivalence"]
        if eq["disposition"] == "NumericEquivalent":
            assert eq["numeric_representative"] is not None
            assert eq["similarity"] is not None
            assert abs(eq["similarity"]) >= 0.95
            assert cand["validation"] == {"Rejected": {"reason": "NotSelectedForValidation"}}

    # Verify independent oracle clustering, extreme scales, threshold boundary, and tie-breaking
    base = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    negated = [-v for v in base]
    scaled_tiny = [v * 1e-80 for v in base]
    scaled_huge = [v * 1e80 for v in base]
    assert math.isclose(oracle.oracle_pearson_corr_opt(base, negated) or 0.0, -1.0, abs_tol=1e-12)
    assert math.isclose(oracle.oracle_pearson_corr_opt(scaled_tiny, scaled_huge) or 0.0, 1.0, abs_tol=1e-12)
    # Near-constant dispersion guard rejects constant series
    assert oracle.oracle_pearson_corr_opt([1.0] * 8, base) is None
    assert oracle.oracle_pearson_corr_opt([1e8 + 1e-9 * i for i in range(8)], base) is None

    # Shuffled discovery order yields identical numeric leaders (lexicographic canonical order)
    drafts_a = [
        oracle.OracleDraft(0, "z_expr", "z_expr", 0.5, base),
        oracle.OracleDraft(1, "a_expr", "a_expr", 0.5, negated),
        oracle.OracleDraft(2, "z_dup", "z_expr", 0.5, base),
        oracle.OracleDraft(3, "b_indep", "b_indep", 0.3, [1.0, -2.0, 3.0, -4.0, 2.0, -1.0, 0.5, -0.5]),
    ]
    drafts_b = [drafts_a[1], drafts_a[3], drafts_a[0], drafts_a[2]]
    cl_a = {d.canonical_expression: eq for d, eq in oracle.oracle_numeric_equivalence_cluster(drafts_a) if eq.disposition != "CanonicalDuplicate"}
    cl_b = {d.canonical_expression: eq for d, eq in oracle.oracle_numeric_equivalence_cluster(drafts_b) if eq.disposition != "CanonicalDuplicate"}
    assert cl_a["a_expr"].disposition == cl_b["a_expr"].disposition == "Distinct"
    assert cl_a["z_expr"].disposition == cl_b["z_expr"].disposition == "NumericEquivalent"
    assert cl_a["z_expr"].numeric_representative == cl_b["z_expr"].numeric_representative == "a_expr"

    # Confidence tier boundary checks: 0 -> none, 1..4 -> medium, 5+ -> high
    assert oracle.oracle_confidence_tier(0) == "none"
    assert oracle.oracle_confidence_tier(1) == "medium"
    assert oracle.oracle_confidence_tier(4) == "medium"
    assert oracle.oracle_confidence_tier(5) == "high"
    assert oracle.oracle_confidence_tier(10) == "high"


def test_run_gp_mine_input_rejection() -> None:
    """Reject bad shapes, bool/inf cells, mismatched field keys, invalid budget, and tight memory caps."""
    train_fields, train_ret, val_fields, val_ret = _synthetic_panels()

    # Bool cell rejected
    bad_bool = {"close": [[True, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]], "volume": [[1.0] * 4, [2.0] * 4]}
    with pytest.raises(ValueError):
        al.run_gp_mine(bad_bool, train_ret[:2], val_fields, val_ret, ["add"])

    # Infinite cell rejected
    bad_inf = {"close": [[math.inf, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]], "volume": [[1.0] * 4, [2.0] * 4]}
    with pytest.raises(ValueError):
        al.run_gp_mine(bad_inf, train_ret[:2], val_fields, val_ret, ["add"])

    # Ragged rows rejected
    bad_ragged = {"close": [[1.0, 2.0], [1.0, 2.0, 3.0]], "volume": [[1.0, 2.0], [1.0, 2.0]]}
    with pytest.raises(ValueError):
        al.run_gp_mine(bad_ragged, [[0.1, 0.2], [0.1, 0.2]], val_fields, val_ret, ["add"])

    # Mismatched field keys rejected
    with pytest.raises(ValueError):
        al.run_gp_mine({"close": train_fields["close"]}, train_ret, val_fields, val_ret, ["add"])

    # Mismatched returns shape rejected
    with pytest.raises(ValueError):
        al.run_gp_mine(train_fields, train_ret[:3], val_fields, val_ret, ["add"])

    # Budget out of closed range / bool / unknown op / empty task_id / bare str operators
    with pytest.raises(ValueError):
        al.run_gp_mine(train_fields, train_ret, val_fields, val_ret, ["add"], budget=5)
    with pytest.raises(ValueError):
        al.run_gp_mine(train_fields, train_ret, val_fields, val_ret, ["add"], budget=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        al.run_gp_mine(train_fields, train_ret, val_fields, val_ret, ["nonexistent_op"])
    with pytest.raises(ValueError):
        al.run_gp_mine(train_fields, train_ret, val_fields, val_ret, ["add"], task_id="  ")
    with pytest.raises(TypeError):
        al.run_gp_mine(train_fields, train_ret, val_fields, val_ret, "add")

    # Tight allocation cap maps MineError::BudgetExceeded -> MemoryError
    with pytest.raises(MemoryError):
        al.run_gp_mine(
            train_fields,
            train_ret,
            val_fields,
            val_ret,
            ["add"],
            budget=20,
            max_task_allocation_bytes=1,
        )

    # NaN cells in train_fields are accepted as MissingReason::Missing without panicking
    nan_train = {
        "close": [[math.nan, 2.0, 4.0, 10.0], *train_fields["close"][1:]],
        "volume": train_fields["volume"],
    }
    res_nan = al.run_gp_mine(nan_train, train_ret, val_fields, val_ret, ["add"], budget=8, seed=1)
    assert res_nan["train_evaluations"] > 0


# ---------------------------------------------------------------------------
# 6. Family 5: Recommendation Bit-Exact Resolution & 3-State CAS Provider Protocol
# ---------------------------------------------------------------------------


def test_oracle_resolve_recommendations_and_provider_cas_state_machine() -> None:
    """Verify bit-exact ``+0.0`` vs ``-0.0`` resolution and all 3-state CAS transitions."""
    candidates = [
        {"expression": "1d:volume + 1d:close", "canonical_expression": "add(1d:close,1d:volume)", "validation_score": 0.25},
        {"expression": "1d:close + 1d:volume", "canonical_expression": "add(1d:close,1d:volume)", "validation_score": 0.25},
        {"expression": "neg(1d:close)", "canonical_expression": "neg(1d:close)", "validation_score": -0.0},
        {"expression": "1d:close", "canonical_expression": "1d:close", "validation_score": 0.0},
    ]
    resolved = oracle.oracle_resolve_recommended_expressions(
        candidates,
        [("add(1d:close,1d:volume)", 0.25), ("neg(1d:close)", -0.0), ("1d:close", 0.0)],
    )
    assert resolved == [
        ("add(1d:close,1d:volume)", "1d:close + 1d:volume", 0.25),
        ("neg(1d:close)", "neg(1d:close)", -0.0),
        ("1d:close", "1d:close", 0.0),
    ]
    with pytest.raises(ValueError):
        oracle.oracle_resolve_recommended_expressions(candidates, [("neg(1d:close)", 0.0)])
    with pytest.raises(ValueError):
        oracle.oracle_resolve_recommended_expressions(candidates, [("1d:close", math.nan)])
    with pytest.raises(ValueError):
        oracle.oracle_resolve_recommended_expressions(candidates, [("1d:high", 0.5)])

    # 3-State CAS: missing credential -> Absent (0 sends); transport error -> Running/Ambiguous (1 send, retry 0 sends)
    trace_ambig = oracle.oracle_provider_checkpoint_state_machine(
        [
            {"op": "complete", "has_credential": False},
            {"op": "complete", "has_credential": True, "wire_result": "transport_error"},
            {"op": "complete", "has_credential": False},
            {"op": "inspect"},
        ]
    )
    assert trace_ambig[0].state_after == "Absent" and trace_ambig[0].wire_sends_total == 0
    assert trace_ambig[1].state_after == "Running" and trace_ambig[1].requires_reconciliation is True
    assert trace_ambig[1].wire_sends_total == 1
    assert trace_ambig[2].error_kind == "Ambiguous" and trace_ambig[2].wire_sends_total == 1
    assert trace_ambig[3].state_after == "Running" and trace_ambig[3].requires_reconciliation is True

    # 3-State CAS: truncated / non-2xx -> Received (requires_reconciliation=False, retry 0 sends)
    trace_trunc = oracle.oracle_provider_checkpoint_state_machine(
        [
            {
                "op": "complete",
                "has_credential": True,
                "wire_result": {"status": 200, "body": b'{"partial":', "body_complete": False},
            },
            {"op": "complete", "has_credential": False},
        ]
    )
    assert trace_trunc[0].state_after == "Received" and trace_trunc[0].error_kind == "Resource"
    assert trace_trunc[0].requires_reconciliation is False and trace_trunc[0].wire_sends_total == 1
    assert trace_trunc[1].state_after == "Received" and trace_trunc[1].wire_sends_total == 1

    # 3-State CAS: valid receipt -> Completed, zero-credential replay, tamper detection
    valid_body = json.dumps(
        {
            "id": "resp-42",
            "model": "deepseek-v4-flash",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {
                                "candidates": [{"expression": "1d:close + 1d:volume", "rationale": "ok"}],
                                "error": None,
                            }
                        )
                    },
                }
            ],
        }
    ).encode("utf-8")
    trace_ok = oracle.oracle_provider_checkpoint_state_machine(
        [
            {
                "op": "complete",
                "has_credential": True,
                "wire_result": {"status": 200, "body": valid_body, "body_complete": True},
            },
            {"op": "complete", "has_credential": False},
            {"op": "tamper_completed_batch", "accepted_expressions": ["1d:close"]},
            {"op": "complete", "has_credential": False},
        ]
    )
    assert trace_ok[0].ok is True and trace_ok[0].state_after == "Completed"
    assert trace_ok[0].accepted_expressions == ["1d:close + 1d:volume"]
    assert trace_ok[1].ok is True and trace_ok[1].wire_sends_total == 1 and trace_ok[1].credential_reads_total == 1
    assert trace_ok[3].ok is False and trace_ok[3].error_kind == "Invalid"

    # Lost insert race never invokes the wire
    trace_race = oracle.oracle_provider_checkpoint_state_machine(
        [
            {
                "op": "complete",
                "has_credential": True,
                "lose_insert_race_to": {"state": "Running", "response": None, "source_batch": None},
            }
        ]
    )
    assert trace_race[0].error_kind == "Ambiguous" and trace_race[0].wire_sends_total == 0


# ---------------------------------------------------------------------------
# 7. Audited Repairs Across All 9 PyO3 Mining Classes & Closed-Lab Lifecycle
# ---------------------------------------------------------------------------


def test_repaired_mining_classes_docstrings_repr_getters_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify all 9 repaired PyO3 mining classes expose docstrings, deterministic __repr__, getters, and strict validation."""
    monkeypatch.setenv("HOME", str(tmp_path))

    # 1. MineProviderSelection: tilde expansion, non-empty validation, __repr__, docstring
    sel = al.MineProviderSelection("~/providers.toml", "deepseek_v4")
    assert sel.config_path == str(tmp_path / "providers.toml")
    assert sel.profile_name == "deepseek_v4"
    assert "MineProviderSelection(" in repr(sel) and "deepseek_v4" in repr(sel)
    assert al.MineProviderSelection.__doc__
    with pytest.raises(ValueError):
        al.MineProviderSelection("   ", "deepseek_v4")
    with pytest.raises(ValueError):
        al.MineProviderSelection("/tmp/providers.toml", "   ")

    # 2. MineConfig: all read-only getters, __repr__, docstring, bool/str rejection
    window = (("2024-01-01", "2024-02-29"), ("2024-03-01", "2024-03-29"), None)
    cfg = al.MineConfig("rank_ic", (1, 2, 3), ("add", "neg"), ("close",), window, 12, 1 << 22, "gp")
    assert cfg.objective == "rank_ic"
    assert cfg.universe == [1, 2, 3]
    assert cfg.operators == ["add", "neg"]
    assert cfg.fields == ["close"]
    assert cfg.window == window
    assert cfg.budget == 12
    assert cfg.max_task_allocation_bytes == 1 << 22
    assert cfg.source == "gp"
    assert cfg.external is None
    assert len(cfg.deterministic_fingerprint) == 64
    assert "MineConfig(" in repr(cfg) and "source=\"gp\"" in repr(cfg)
    assert al.MineConfig.__doc__

    ext_cfg = al.MineConfig(
        "rank_ic", [1, 2], ["add"], ["close"], window, 12, 1 << 22, "external_model", _sample_external_decl_json()
    )
    assert ext_cfg.source == "external_model"
    assert ext_cfg.external is not None and "deepseek-v4-flash" in ext_cfg.external

    with pytest.raises(ValueError):
        al.MineConfig("rank_ic", [1, 2], ["add"], ["close"], window, True, 1 << 22, "gp")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        al.MineConfig("rank_ic", [1, 2], ["add"], ["close"], window, 12, True, "gp")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        al.MineConfig("rank_ic", [True, 2], ["add"], ["close"], window, 12, 1 << 22, "gp")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        al.MineConfig("rank_ic", [1, 2], "add", ["close"], window, 12, 1 << 22, "gp")

    # 3. MineWorkflowDiscoveryRequest: __repr__, docstring, getters
    disc = al.MineWorkflowDiscoveryRequest(cfg, provider=sel)
    assert disc.request.deterministic_fingerprint == cfg.deterministic_fingerprint
    assert disc.provider is not None and disc.provider.profile_name == "deepseek_v4"
    assert "MineWorkflowDiscoveryRequest(" in repr(disc) and "deepseek_v4" in repr(disc)
    assert al.MineWorkflowDiscoveryRequest.__doc__

    # 4. MineWorkflowRequest: docstring, from_file tilde expansion, __repr__, to_dict
    assert al.MineWorkflowRequest.__doc__
    with pytest.raises((FileNotFoundError, OSError, RuntimeError, ValueError)):
        al.MineWorkflowRequest.from_file("~/nonexistent-mine-workflow.toml")

    profile_dict: dict[str, Any] = {
        "family_alias": "mine-core-offline",
        "family_description": "Synthetic offline workflow binding check",
        "market": "CN",
        "universe": "synth_u",
        "fdr_method": "BenjaminiYekutieli",
        "fdr_alpha": 0.05,
        "minimum_effect": 0.01,
        "desired_power": 0.8,
        "actor": "mine-core-test",
        "window": {
            "start": oracle.oracle_civil_to_days("2024-01-01"),
            "end": oracle.oracle_civil_to_days("2024-06-30"),
        },
        "folds": [
            {
                "train": {
                    "start": oracle.oracle_civil_to_days("2024-01-01"),
                    "end": oracle.oracle_civil_to_days("2024-02-29"),
                },
                "validation": {
                    "start": oracle.oracle_civil_to_days("2024-03-01"),
                    "end": oracle.oracle_civil_to_days("2024-03-29"),
                },
            }
        ],
        "final_holdout": {
            "start": oracle.oracle_civil_to_days("2024-04-01"),
            "end": oracle.oracle_civil_to_days("2024-06-30"),
        },
        "bins": 5,
        "booksize": 1_000_000.0,
        "capacity_booksize": 1_000_000.0,
        "participation_cap": 0.05,
        "max_task_allocation_bytes": 1 << 24,
        "deterministic_fingerprint": "",
    }
    profile_dict["deterministic_fingerprint"] = oracle.oracle_framed_sha256_json(
        b"alfars.factor-research-profile\x00", profile_dict
    )
    workflow_json = {
        "profile": profile_dict,
        "discovery_requests": [
            {
                "request": {
                    "objective": "rank_ic",
                    "universe": [1, 2, 3],
                    "operators": ["add", "neg"],
                    "fields": ["close"],
                    "train": {
                        "start": oracle.oracle_civil_to_days("2024-01-01"),
                        "end": oracle.oracle_civil_to_days("2024-02-29"),
                    },
                    "validation": {
                        "start": oracle.oracle_civil_to_days("2024-03-01"),
                        "end": oracle.oracle_civil_to_days("2024-03-29"),
                    },
                    "test": None,
                    "budget": 12,
                    "max_task_allocation_bytes": 1 << 22,
                    "source": "Gp",
                },
                "provider": None,
            }
        ],
        "seed": 7,
        "max_cache_bytes": 0,
        "max_task_allocation_bytes": 1 << 24,
        "max_directed_candidates": 4,
    }
    (tmp_path / "mine-workflow.json").write_text(json.dumps(workflow_json), encoding="utf-8")
    wf_from_tilde = al.MineWorkflowRequest.from_file("~/mine-workflow.json")
    assert "MineWorkflowRequest(" in repr(wf_from_tilde) and "seed=7" in repr(wf_from_tilde)
    wf_dict = wf_from_tilde.to_dict()
    assert isinstance(wf_dict, dict) and wf_dict["seed"] == 7
    profile = wf_from_tilde.profile
    wf_constructed = al.MineWorkflowRequest(
        profile,
        [disc],
        seed=9,
        max_cache_bytes=0,
        max_task_allocation_bytes=1 << 24,
        max_directed_candidates=4,
    )
    assert "MineWorkflowRequest(" in repr(wf_constructed) and "seed=9" in repr(wf_constructed)

    # 5-7. Docstrings and __repr__ on MineWorkflowStatus, MineWorkflowPreflight, MineRecommendations
    for cls in (al.MineWorkflowStatus, al.MineWorkflowPreflight, al.MineRecommendations):
        assert cls.__doc__, f"missing docstring on {cls.__name__}"
        assert "__repr__" in cls.__dict__, f"missing __repr__ on {cls.__name__}"

    # 8-9. MineNS & ClusterNS: __repr__, docstrings, ClusterNS validation & closed-lab rejection
    lab = al.AlfarsLab.from_env()
    mining = lab.mine
    cluster = lab.cluster
    assert repr(mining) == "MineNS()"
    assert repr(cluster) == "ClusterNS()"
    assert type(mining).__doc__
    assert type(cluster).__doc__
    for method_name in ("preflight", "plan", "discover", "freeze_and_evaluate", "resume", "status"):
        assert getattr(mining, method_name).__doc__, f"missing docstring on MineNS.{method_name}"
    for method_name in (
        "snapshot",
        "start",
        "stop",
        "create",
        "wave",
        "start_discovery",
        "workers",
        "drain",
        "close_discovery",
        "admit",
    ):
        assert getattr(cluster, method_name).__doc__, f"missing docstring on ClusterNS.{method_name}"

    with pytest.raises(ValueError, match="maximum"):
        cluster.workers(maximum=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="maximum"):
        cluster.workers(maximum=0)

    # Empty dataset rejected before coordinator lookup
    limits = al.DistributedTaskLimits(
        16, 1024, 1024, 32, 4, 8, 64, 32, 1024, 1024, 1024, 1024, 4, 2, 1024 * 1024
    )
    with pytest.raises(ValueError, match="dataset must be non-empty"):
        cluster.snapshot("   ", profile, limits)

    # Closed lab rejects retained MineNS & ClusterNS operations
    lab.close()
    with pytest.raises(RuntimeError, match="Lab is closed"):
        mining.status("0" * 64)
    with pytest.raises(RuntimeError, match="Lab is closed"):
        _ = mining.cluster
    with pytest.raises(RuntimeError, match="Lab is closed"):
        cluster.workers(maximum=1)
    assert os.path.isabs(sel.config_path)
