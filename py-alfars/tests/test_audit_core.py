"""Offline unit, oracle-parity, and governance/ops surface tests for L3 `alfars-audit` (ADR-017 Stage 3).

All fixtures in this module are 100% synthetic mathematical/governance contract vectors with
zero private lake reads, zero network calls, and zero optional third-party dependencies.
"""

from __future__ import annotations

import datetime
import hashlib
import importlib
import math
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

import alfars as al
from tests.oracles import audit_governance_oracle as oracle


class _CustomMapping(Mapping[str, Any]):
    """Minimal non-dict `collections.abc.Mapping` to test duck-typed target/fill extraction."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


def _sha256_label(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 1. Hermetic Stdlib-Only Isolation of `audit_governance_oracle`
# ---------------------------------------------------------------------------


def test_audit_governance_oracle_hermetic_isolation_under_import_blocker() -> None:
    """Verify `audit_governance_oracle` imports and runs using Python stdlib ONLY."""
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
    saved = sys.modules.pop("tests.oracles.audit_governance_oracle", None)
    sys.meta_path.insert(0, blocker)
    try:
        mod = importlib.import_module("tests.oracles.audit_governance_oracle")
        rep = mod.oracle_reconcile_plan_fills(
            [{"instrument": 1, "quantity": 100.0, "value": 1000.0}],
            [{"instrument": 1, "filled_qty": 80.0, "price": 10.1, "status": "filled"}],
        )
        assert abs(rep.fill_rate - 0.8) < 1e-12
        assert mod.oracle_utc_covers(0, 0, 0) is True
    finally:
        sys.meta_path.remove(blocker)
        if saved is not None:
            sys.modules["tests.oracles.audit_governance_oracle"] = saved


# ---------------------------------------------------------------------------
# 2. `alfars.reconcile_plan_fills` vs Independent Pure-Python Oracle
# ---------------------------------------------------------------------------


def test_reconcile_plan_fills_matches_oracle_across_gross_partial_rejected_and_sell_sign() -> None:
    """Cross-check `alfars.reconcile_plan_fills` against `oracle_reconcile_plan_fills` (atol=1e-12)."""
    # Synthetic golden scenario: mixed buy/sell gross qty, partials, opposite-side fill,
    # duplicate target rows (first-match ref_price), and excluded rejected fill on unknown inst.
    targets = [
        _CustomMapping({"instrument": 1, "quantity": 60.0, "value": 600.0}),  # first ref = 10.0
        {"instrument": 1, "quantity": 40.0, "value": 800.0},  # second row must NOT override ref=10.0
        {"instrument": 2, "quantity": -50.0, "value": -1000.0},  # sell leg ref = 20.0
        {"instrument": 3, "quantity": 50.0, "value": 1000.0},  # ref = 20.0
    ]
    fills = [
        _CustomMapping({"instrument": 1, "filled_qty": 40.0, "price": 10.1, "status": "partial"}),
        {"instrument": 1, "filled_qty": 30.0, "price": 10.2, "status": "partial", "fees": 1.5},
        # Sell leg filled at 20.2 > ref 20.0 => lab I-31 raw (price - ref_price) contributes +bps
        {"instrument": 2, "filled_qty": -50.0, "price": 20.2, "status": "filled", "order_id": 7},
        # Opposite-side execution on inst 3: -20 vs +50 => signed net deviation = |-20 - 50| = 70
        {"instrument": 3, "filled_qty": -20.0, "price": 19.8, "status": "filled"},
        # Rejected fill (even on unknown instrument 999) is excluded from qty/deviation/slippage
        {"instrument": 999, "filled_qty": 500.0, "price": 99.0, "status": "rejected"},
    ]

    got = al.reconcile_plan_fills(
        "plan-golden-1", targets, fills, format_version="v1", at=1_735_689_600_000_000
    )
    exp = oracle.oracle_reconcile_plan_fills(targets, fills)

    assert isinstance(got, al.ExecutionReconcileReport)
    assert got.plan_id == "plan-golden-1"
    assert got.format_version == "v1"
    assert got.at == 1_735_689_600_000_000
    assert got.expected_qty == pytest.approx(exp.expected_qty, abs=1e-12)
    assert got.actual_qty == pytest.approx(exp.actual_qty, abs=1e-12)
    assert got.fill_rate == pytest.approx(exp.fill_rate, abs=1e-12)
    assert got.deviation == pytest.approx(exp.deviation, abs=1e-12)
    assert got.slippage_bps == pytest.approx(exp.slippage_bps, abs=1e-12)
    assert "ExecutionReconcileReport(" in repr(got)
    assert "plan-golden-1" in repr(got)


def test_reconcile_plan_fills_nan_boundaries_and_fail_closed_validation() -> None:
    """Verify exact NaN boundaries and fail-closed ValueError/TypeError parity."""
    # Empty plan + empty fills => NaN fill_rate & slippage_bps
    rep_empty = al.reconcile_plan_fills("plan-empty", [], [])
    exp_empty = oracle.oracle_reconcile_plan_fills([], [])
    assert rep_empty.expected_qty == 0.0 and rep_empty.actual_qty == 0.0 and rep_empty.deviation == 0.0
    assert math.isnan(rep_empty.fill_rate) and math.isnan(exp_empty.fill_rate)
    assert math.isnan(rep_empty.slippage_bps) and math.isnan(exp_empty.slippage_bps)
    assert rep_empty.format_version == "v1" and rep_empty.at == 0

    # Non-empty plan with only rejected fills => fill_rate = 0.0, slippage_bps = NaN
    targets_one = [{"instrument": 1, "quantity": 50.0, "value": 500.0}]
    fills_rej = [{"instrument": 1, "filled_qty": 50.0, "price": 10.0, "status": "rejected"}]
    rep_rej = al.reconcile_plan_fills("plan-rej", targets_one, fills_rej)
    exp_rej = oracle.oracle_reconcile_plan_fills(targets_one, fills_rej)
    assert rep_rej.fill_rate == 0.0 == exp_rej.fill_rate
    assert rep_rej.deviation == pytest.approx(50.0, abs=1e-12)
    assert math.isnan(rep_rej.slippage_bps) and math.isnan(exp_rej.slippage_bps)

    # Fail-closed reference-price violations match oracle ValueError
    fail_cases: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = [
        # Unknown instrument fill
        (
            [{"instrument": 1, "quantity": 10.0, "value": 100.0}],
            [{"instrument": 2, "filled_qty": 10.0, "price": 10.0}],
        ),
        # Zero target quantity
        (
            [{"instrument": 1, "quantity": 0.0, "value": 0.0}],
            [{"instrument": 1, "filled_qty": 10.0, "price": 10.0}],
        ),
        # Negative ref_price (sign mismatch)
        (
            [{"instrument": 1, "quantity": -10.0, "value": 100.0}],
            [{"instrument": 1, "filled_qty": -10.0, "price": 10.0}],
        ),
        # Zero ref_price
        (
            [{"instrument": 1, "quantity": 10.0, "value": 0.0}],
            [{"instrument": 1, "filled_qty": 10.0, "price": 10.0}],
        ),
        # Non-finite target quantity / value / fill qty / fill price
        (
            [{"instrument": 1, "quantity": float("nan"), "value": 100.0}],
            [],
        ),
        (
            [{"instrument": 1, "quantity": 10.0, "value": float("inf")}],
            [{"instrument": 1, "filled_qty": 10.0, "price": 10.0}],
        ),
        (
            [{"instrument": 1, "quantity": 10.0, "value": 100.0}],
            [{"instrument": 1, "filled_qty": float("nan"), "price": 10.0}],
        ),
        (
            [{"instrument": 1, "quantity": 10.0, "value": 100.0}],
            [{"instrument": 1, "filled_qty": 10.0, "price": float("inf")}],
        ),
        # Unknown fill status
        (
            [{"instrument": 1, "quantity": 10.0, "value": 100.0}],
            [{"instrument": 1, "filled_qty": 10.0, "price": 10.0, "status": "bogus"}],
        ),
    ]
    for bad_targets, bad_fills in fail_cases:
        with pytest.raises(ValueError):
            oracle.oracle_reconcile_plan_fills(bad_targets, bad_fills)
        with pytest.raises(ValueError):
            al.reconcile_plan_fills("bad-plan", bad_targets, bad_fills)

    # Top-level argument validation
    with pytest.raises(ValueError, match="plan_id"):
        al.reconcile_plan_fills("   ", [], [])
    with pytest.raises(ValueError, match="format_version"):
        al.reconcile_plan_fills("p", [], [], format_version=" ")
    with pytest.raises(ValueError, match="at"):
        al.reconcile_plan_fills("p", [], [], at=-1)
    with pytest.raises(ValueError):
        al.reconcile_plan_fills("p", [{"instrument": True, "quantity": 1.0, "value": 1.0}], [])
    with pytest.raises(TypeError):
        al.reconcile_plan_fills("p", "not-a-seq", [])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        al.reconcile_plan_fills("p", [], "not-a-seq")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 3. `alfars.verify_audit_wal` vs Pure-Python WAL Builder/Verifier Oracle
# ---------------------------------------------------------------------------


def _synthetic_audit_events() -> list[dict[str, Any]]:
    """Build synthetic multi-event chain covering all 3 live `AuditPayload` variants."""
    return [
        {
            "event_id": 0,
            "kind": "ParamChange",
            "at": 1_735_689_600_000_001,
            "actor": "ops",
            "payload": {"Other": "cutoff:2025-01-01"},
            "signature": 0,
            "prev": None,
        },
        {
            "event_id": 1,
            "kind": "ResearchCoordination",
            "at": 1_735_689_600_000_002,
            "actor": "distributed-coordinator",
            "payload": {
                "Structured": {
                    "schema": "alfars.distributed.research_coordination.v1",
                    "payload_json": '{"format_version":1,"kind":"session_opened"}',
                }
            },
            "signature": 1,
            "prev": 0,
        },
        {
            "event_id": 2,
            "kind": "ArtifactPromotion",
            "at": 1_735_689_600_000_003,
            "actor": "release-bot",
            "payload": {
                "ArtifactPromotion": {
                    "closure_id": _sha256_label("closure-1"),
                    "kind": "model",
                    "payload_sha256": _sha256_label("payload-1"),
                    "source_namespace": "research-ns",
                    "target_namespace": "prod-ns",
                    "approval": 42,
                }
            },
            "signature": 2,
            "prev": 1,
        },
    ]


def test_verify_audit_wal_empty_and_multi_event_parity(tmp_path: Path) -> None:
    """Verify bit-exact `head_hash`, frame counts, byte offsets, and query_at on empty & populated WALs."""
    # 1. Empty valid WAL (16B header only)
    empty_wal = tmp_path / "empty.wal"
    built_empty = oracle.oracle_build_audit_wal(empty_wal, [])
    exp_empty = oracle.oracle_verify_audit_wal(empty_wal)
    got_empty = al.verify_audit_wal(empty_wal)

    assert built_empty == exp_empty
    assert got_empty == {
        "ok": True,
        "format_version": 1,
        "valid_frames": 0,
        "frame_count": 0,
        "valid_bytes": 16,
        "file_bytes": 16,
        "last_seq": None,
        "next_seq": 0,
        "head_hash": "0" * 64,
        "truncated_tail_bytes": 0,
        "event_count": 0,
        "first_event_at": None,
        "last_event_at": None,
        "query_at": 1,
    }

    # 2. Multi-event WAL spanning Other, Structured, and ArtifactPromotion payloads
    wal_path = tmp_path / "audit.wal"
    events = _synthetic_audit_events()
    built = oracle.oracle_build_audit_wal(wal_path, events)
    exp = oracle.oracle_verify_audit_wal(wal_path)
    assert built == exp

    got_path = al.verify_audit_wal(wal_path)
    got_str = al.verify_audit_wal(str(wal_path))
    got_custom = al.verify_audit_wal(
        wal_path, max_frame_bytes=65_536, max_file_bytes=1_048_576, max_json_depth=32
    )
    assert got_path == got_str == got_custom
    assert got_path["ok"] is True
    assert got_path["format_version"] == 1
    assert got_path["valid_frames"] == exp.valid_frames == 3
    assert got_path["frame_count"] == 3
    assert got_path["valid_bytes"] == exp.valid_bytes == wal_path.stat().st_size
    assert got_path["file_bytes"] == exp.valid_bytes
    assert got_path["last_seq"] == 2
    assert got_path["next_seq"] == 3
    assert got_path["head_hash"] == exp.head_hash
    assert got_path["truncated_tail_bytes"] == 0
    assert got_path["event_count"] == 3
    assert got_path["first_event_at"] == 1_735_689_600_000_001
    assert got_path["last_event_at"] == 1_735_689_600_000_003
    assert got_path["query_at"] == 1_735_689_600_000_003


def test_verify_audit_wal_fail_closed_on_tamper_torn_tail_logical_break_and_missing(
    tmp_path: Path,
) -> None:
    """Verify read-only fail-closed rejection with zero file mutation across all fault classes."""
    events = _synthetic_audit_events()

    # 1. 1-byte interior payload tamper (offset = 16B file header + 52B frame header + 5B)
    tamper_payload = tmp_path / "tamper_payload.wal"
    oracle.oracle_build_audit_wal(tamper_payload, events)
    size_before = tamper_payload.stat().st_size
    oracle.oracle_tamper_byte(tamper_payload, 16 + 52 + 5)
    with pytest.raises(oracle.WalVerificationError):
        oracle.oracle_verify_audit_wal(tamper_payload)
    with pytest.raises(al.AlfarsError):
        al.verify_audit_wal(tamper_payload)
    assert tamper_payload.stat().st_size == size_before

    # 2. 1-byte file header tamper (offset 0, magic byte)
    tamper_header = tmp_path / "tamper_header.wal"
    oracle.oracle_build_audit_wal(tamper_header, events)
    oracle.oracle_tamper_byte(tamper_header, 0)
    with pytest.raises(oracle.WalVerificationError):
        oracle.oracle_verify_audit_wal(tamper_header)
    with pytest.raises(al.AlfarsError):
        al.verify_audit_wal(tamper_header)

    # 3. 1-byte frame header tamper (offset 16, frame magic)
    tamper_frame_hdr = tmp_path / "tamper_frame_hdr.wal"
    oracle.oracle_build_audit_wal(tamper_frame_hdr, events)
    oracle.oracle_tamper_byte(tamper_frame_hdr, 16)
    with pytest.raises(oracle.WalVerificationError):
        oracle.oracle_verify_audit_wal(tamper_frame_hdr)
    with pytest.raises(al.AlfarsError):
        al.verify_audit_wal(tamper_frame_hdr)

    # 4. Torn tail under ReadOnlyStrict (13 bytes dropped off EOF) — fail closed, 0 truncation
    torn_wal = tmp_path / "torn_tail.wal"
    oracle.oracle_build_audit_wal(torn_wal, events)
    oracle.oracle_truncate_tail(torn_wal, 13)
    torn_len = torn_wal.stat().st_size
    with pytest.raises(oracle.WalVerificationError):
        oracle.oracle_verify_audit_wal(torn_wal)
    with pytest.raises(al.AlfarsError):
        al.verify_audit_wal(torn_wal)
    assert torn_wal.stat().st_size == torn_len

    # 5. Physically valid L1 WAL with broken L3 logical `prev` link
    bad_prev_wal = tmp_path / "bad_prev.wal"
    broken_events = [dict(events[0]), {**events[1], "prev": 99}]
    oracle.oracle_build_audit_wal(bad_prev_wal, broken_events)
    with pytest.raises(oracle.WalVerificationError):
        oracle.oracle_verify_audit_wal(bad_prev_wal)
    with pytest.raises(al.AlfarsError):
        al.verify_audit_wal(bad_prev_wal)

    # 6. Physically valid L1 WAL with duplicate JSON key / bad format_version
    dup_key_wal = tmp_path / "dup_key.wal"
    raw_dup = (
        b'{"format_version":1,"format_version":1,"event":'
        b'{"event_id":0,"kind":"ParamChange","at":1,"actor":"ops",'
        b'"payload":{"Other":"x"},"signature":0,"prev":null}}'
    )
    oracle.oracle_build_raw_wal(dup_key_wal, [raw_dup])
    with pytest.raises(oracle.WalVerificationError):
        oracle.oracle_verify_audit_wal(dup_key_wal)
    with pytest.raises(al.AlfarsError):
        al.verify_audit_wal(dup_key_wal)

    # 7. Nonexistent path -> FileNotFoundError
    with pytest.raises(FileNotFoundError):
        al.verify_audit_wal(tmp_path / "does_not_exist.wal")

    # 8. Invalid arguments -> ValueError / TypeError
    with pytest.raises(ValueError, match="path"):
        al.verify_audit_wal("")
    with pytest.raises(ValueError):
        al.verify_audit_wal("relative/audit.wal")
    with pytest.raises(ValueError, match="max_frame_bytes"):
        al.verify_audit_wal(empty_wal if (empty_wal := tmp_path / "x.wal") else tmp_path, max_frame_bytes=0)
    with pytest.raises(ValueError, match="max_file_bytes"):
        al.verify_audit_wal(tmp_path / "x.wal", max_frame_bytes=1024, max_file_bytes=500)
    with pytest.raises(ValueError, match="max_json_depth"):
        al.verify_audit_wal(tmp_path / "x.wal", max_json_depth=0)
    with pytest.raises(TypeError):
        al.verify_audit_wal(b"/tmp/raw.wal")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. Oracle Golden SHA-256 Vectors, Replay, UTC Coverage & Exchange Evidence
# ---------------------------------------------------------------------------


def test_oracle_factor_and_family_decision_golden_fips_vectors_and_replay() -> None:
    """Verify exact 0-bit-diff match against the 6 FIPS golden digests in `factor_decision.rs`."""
    # Golden vector #1: FactorDecisionEvent v1 Reserve
    reserve: dict[str, Any] = {
        "format_version": 1,
        "release_id": _sha256_label("golden-release"),
        "sequence": 1,
        "predecessor_event_id": None,
        "value_id": None,
        "performance_id": None,
        "phase_one_incomplete_fingerprint": None,
        "family_id": None,
        "policy_id": None,
        "cohort_id": None,
        "attempt_id": None,
        "from_lifecycle": None,
        "to_lifecycle": "Candidate",
        "from_freshness": None,
        "to_freshness": "Valid",
        "decision": "Reserve",
        "admission_rejections": [],
        "evidence_fingerprints": [],
        "actor": "researcher",
        "reason": "golden reserve",
        "at_micros": 100,
    }
    res_id, res_fp = oracle.oracle_factor_decision_digests(reserve)
    assert res_id == "a585dae2eabc0540056f7fda5834420c5c7ab827cd7219ad086f54f87f47073f"
    assert res_fp == "bc37cbba5bbbcea21d8b3fed7f0d220406342db9332160e24e9b2de6b5366405"
    reserve["id"] = res_id
    reserve["deterministic_fingerprint"] = res_fp

    # Golden vector #2: FactorDecisionEvent v2 incomplete Reject
    inc_fp = _sha256_label("golden-incomplete")
    v2_reject: dict[str, Any] = {
        "format_version": 2,
        "release_id": _sha256_label("golden-release"),
        "sequence": 2,
        "predecessor_event_id": res_id,
        "value_id": _sha256_label("golden-value"),
        "performance_id": None,
        "phase_one_incomplete_fingerprint": inc_fp,
        "family_id": _sha256_label("golden-family"),
        "policy_id": _sha256_label("golden-policy"),
        "cohort_id": _sha256_label("golden-cohort"),
        "attempt_id": _sha256_label("golden-attempt"),
        "from_lifecycle": "Candidate",
        "to_lifecycle": "Rejected",
        "from_freshness": "Valid",
        "to_freshness": "Valid",
        "decision": "Reject",
        "admission_rejections": ["MultipleTestingNotSelected", "PowerNotAdequate"],
        "evidence_fingerprints": [_sha256_label("golden-ev-1"), inc_fp],
        "actor": "researcher",
        "reason": "golden incomplete reject",
        "at_micros": 200,
    }
    rej_id, rej_fp = oracle.oracle_factor_decision_digests(v2_reject)
    assert rej_id == "38a7bcf8ed61ca5ff5fee4c1bacc09b54d7095f3cce34657d1cfc11c12685230"
    assert rej_fp == "1b83b82c26279e2acf76e9b292d48fa99b91657a9e5260debb323e3007c63e3d"
    v2_reject["id"] = rej_id
    v2_reject["deterministic_fingerprint"] = rej_fp

    # Shuffled + duplicated replay yields exact terminal Rejected state with attempt cleared
    replayed = oracle.oracle_replay_factor_decisions([v2_reject, reserve, v2_reject])
    assert len(replayed) == 1
    assert replayed[0].lifecycle == "Rejected"
    assert replayed[0].freshness == "Valid"
    assert replayed[0].current_admission_attempt_id is None
    assert replayed[0].last_sequence == 2
    assert replayed[0].last_event_id == rej_id

    # Fork at sequence 2 fails closed
    forked = {**v2_reject, "reason": "forked reason"}
    f_id, f_fp = oracle.oracle_factor_decision_digests(forked)
    forked["id"], forked["deterministic_fingerprint"] = f_id, f_fp
    with pytest.raises(ValueError, match="discontinuity"):
        oracle.oracle_replay_factor_decisions([reserve, v2_reject, forked])

    # Golden vector #3: FamilyDecisionEvent v1 Create
    fam_create: dict[str, Any] = {
        "format_version": 1,
        "family_id": _sha256_label("golden-family"),
        "sequence": 1,
        "predecessor_event_id": None,
        "alias_id": None,
        "prior_policy_id": None,
        "policy_id": _sha256_label("golden-policy"),
        "decision": "Create",
        "actor": "researcher",
        "reason": "golden family create",
        "at_micros": 300,
    }
    fam_id, fam_fp = oracle.oracle_family_decision_digests(fam_create)
    assert fam_id == "40f8c3ff17c19c0dac33d563d52717175a1eaf58bf37bcb6650da9e42d245e8c"
    assert fam_fp == "8194a1d34a78197b28d4092f979c1b5dd4e51a74667196b596eb1a3f34602735"
    fam_create["id"] = fam_id
    fam_create["deterministic_fingerprint"] = fam_fp

    fam_revise: dict[str, Any] = {
        "format_version": 1,
        "family_id": _sha256_label("golden-family"),
        "sequence": 2,
        "predecessor_event_id": fam_id,
        "alias_id": None,
        "prior_policy_id": _sha256_label("golden-policy"),
        "policy_id": _sha256_label("golden-policy-v2"),
        "decision": "RevisePolicy",
        "actor": "researcher",
        "reason": "revise family policy",
        "at_micros": 400,
    }
    rev_id, rev_fp = oracle.oracle_family_decision_digests(fam_revise)
    fam_revise["id"], fam_revise["deterministic_fingerprint"] = rev_id, rev_fp
    assert oracle.oracle_replay_family_decisions([fam_revise, fam_create]) == [
        (_sha256_label("golden-family"), _sha256_label("golden-policy-v2"))
    ]


def test_oracle_utc_covers_and_exchange_approval_evidence() -> None:
    """Verify UTC boundary projection (DEBT-044) and F-14 dual-control approval validation."""
    # Leap day 2024-02-29 is epoch day 19_782
    leap_day = (datetime.date(2024, 2, 29) - datetime.date(1970, 1, 1)).days
    assert leap_day == 19_782
    start_us = leap_day * oracle.MICROS_PER_DAY
    end_us = (leap_day + 1) * oracle.MICROS_PER_DAY - 1
    assert oracle.oracle_utc_covers(leap_day, leap_day, start_us - 1) is False
    assert oracle.oracle_utc_covers(leap_day, leap_day, start_us) is True
    assert oracle.oracle_utc_covers(leap_day, leap_day, end_us) is True
    assert oracle.oracle_utc_covers(leap_day, leap_day, end_us + 1) is False
    # Epoch genesis, inverted range, and u64::MAX fail closed
    assert oracle.oracle_utc_covers(0, 0, 0) is True
    assert oracle.oracle_utc_covers(0, 0, oracle.MICROS_PER_DAY - 1) is True
    assert oracle.oracle_utc_covers(0, 0, oracle.MICROS_PER_DAY) is False
    assert oracle.oracle_utc_covers(10, 5, 10 * oracle.MICROS_PER_DAY) is False
    assert oracle.oracle_utc_covers(0, leap_day, oracle.MAX_U64) is False

    # Exchange F-14 approval evidence
    good_ev = (
        '{"fingerprint_ref":"fp-1","release_diff_summary":"diff",'
        '"gate_conclusion_ref":"gate-ok","approver":"alice","at":42}'
    )
    assert oracle.oracle_exchange_approval_ok({"kind": "Publish", "actor": None, "evidence": None, "at": 1})
    assert oracle.oracle_exchange_approval_ok({"kind": "Pull", "actor": None, "evidence": None, "at": 1})
    assert oracle.oracle_exchange_approval_ok(
        {"kind": "Approval", "actor": "alice", "evidence": good_ev, "at": 42}
    )
    for bad_entry in (
        {"kind": "Approval", "actor": None, "evidence": good_ev, "at": 42},
        {"kind": "Approval", "actor": " alice", "evidence": good_ev, "at": 42},
        {"kind": "Approval", "actor": "bob", "evidence": good_ev, "at": 42},
        {"kind": "Approval", "actor": "alice", "evidence": good_ev, "at": 43},
        {"kind": "Approval", "actor": "alice", "evidence": None, "at": 42},
        {
            "kind": "Approval",
            "actor": "alice",
            "evidence": (
                '{"fingerprint_ref":"fp-1","release_diff_summary":"diff",'
                '"gate_conclusion_ref":"g","approver":"alice","at":true}'
            ),
            "at": 1,
        },
        {
            "kind": "Approval",
            "actor": "alice",
            "evidence": (
                '{"fingerprint_ref":"fp-1","release_diff_summary":"diff",'
                '"gate_conclusion_ref":"g","approver":"mallory","approver":"alice","at":42}'
            ),
            "at": 42,
        },
    ):
        assert oracle.oracle_exchange_approval_ok(bad_entry) is False


# ---------------------------------------------------------------------------
# 5. Repaired `tasks.rs` Governance/Ops Classes + Live Lab Ops Coverage
# ---------------------------------------------------------------------------


def test_repaired_tasks_classes_getters_validation_repr_and_docstrings() -> None:
    """Verify repaired getters, constructor validation, __repr__, and docstrings on all 14 tasks.rs classes."""
    retry = al.RetryPolicy("Retryable", max_attempts=2, backoff_micros=500)
    assert retry.error_class == "Retryable" and retry.max_attempts == 2 and retry.backoff_micros == 500
    assert "RetryPolicy(" in repr(retry)

    spec = al.TaskSpec(
        id="t-1",
        kind="ReportRun",
        inputs=["2024-01-01", "2024-01-31"],
        outputs=["audit-report"],
        retry=retry,
        depends_on=[],
    )
    assert "TaskSpec(" in repr(spec)

    graph = al.TaskGraph(tasks=[spec], edges=[], version="v1")
    assert "TaskGraph(" in repr(graph)

    batch = al.ResearchBatch(
        batch_id="batch-alpha",
        tasks=[spec],
        priority=5,
        cancel_policy="Graceful",
        preemption="PreemptQueued",
    )
    assert batch.batch_id == "batch-alpha"
    assert len(batch.tasks) == 1 and batch.tasks[0].id == "t-1"
    assert batch.priority == 5
    assert batch.cancel_policy == "Graceful"
    assert batch.preemption == "PreemptQueued"
    assert "ResearchBatch(" in repr(batch) and "batch-alpha" in repr(batch)

    with pytest.raises(ValueError, match="batch_id"):
        al.ResearchBatch(batch_id="   ", tasks=[])

    # ReleasePlan: accept date, datetime, str, int (YYYYMMDD and epoch micros) window endpoints
    for win in (
        (datetime.date(2024, 1, 2), datetime.date(2024, 1, 31)),
        (
            datetime.datetime(2024, 1, 2, tzinfo=datetime.UTC),
            datetime.datetime(2024, 1, 31, tzinfo=datetime.UTC),
        ),
        ("2024-01-02", "2024-01-31"),
        (20240102, 20240131),
        (1_704_153_600_000_000, 1_706_659_200_000_000),
    ):
        plan = al.ReleasePlan(
            release_id="rel-100",
            version="v1.0.0",
            config_version="cfg-100",
            target="prod-sim",
            window=win,
            shadow=True,
            takeover_steps=[("canary-1", "Canary"), ("cutover-2", "Cutover")],
            rollback=("error_rate>0.01", ["halt", "restore"], "backward-compat"),
            approval=77,
        )
        assert plan.release_id == "rel-100"
        assert plan.version == "v1.0.0"
        assert plan.config_version == "cfg-100"
        assert plan.target == "prod-sim"
        assert plan.shadow is True
        assert plan.takeover_steps == [
            ("canary-1", "Canary", "Pending"),
            ("cutover-2", "Cutover", "Pending"),
        ]
        assert plan.window == ("2024-01-02", "2024-01-31")
        assert plan.rollback == ("error_rate>0.01", ["halt", "restore"], "backward-compat")
        assert plan.approval == 77
        assert "ReleasePlan(" in repr(plan) and "rel-100" in repr(plan)

    for bad_kwargs in (
        {"release_id": " "},
        {"version": ""},
        {"config_version": "  "},
        {"target": ""},
        {"takeover_steps": [(" ", "Canary")]},
        {"window": ("2024-02-01", "2024-01-01")},
    ):
        base: dict[str, Any] = {
            "release_id": "r1",
            "version": "v1",
            "config_version": "c1",
            "target": "prod",
            "window": ("2024-01-01", "2024-01-31"),
        }
        base.update(bad_kwargs)
        with pytest.raises(ValueError):
            al.ReleasePlan(**base)

    # IncidentProtocol validation & getters
    proto = al.IncidentProtocol(
        protocol_id="inc-001",
        trigger="drawdown-breach",
        disposition="StopNewOrders",
        steps=["freeze-router", "notify-risk"],
        audit_id=9,
    )
    assert proto.protocol_id == "inc-001"
    assert proto.trigger == "drawdown-breach"
    assert proto.disposition == "StopNewOrders"
    assert proto.steps == ["freeze-router", "notify-risk"]
    assert proto.audit_id == 9
    assert "IncidentProtocol(" in repr(proto) and "inc-001" in repr(proto)

    with pytest.raises(ValueError, match="protocol_id"):
        al.IncidentProtocol(" ", "trigger", "Degrade", [])
    with pytest.raises(ValueError, match="trigger"):
        al.IncidentProtocol("inc-2", "   ", "Degrade", [])

    # Non-empty docstrings across all 14 tasks.rs classes, audit reports, and standalone functions
    for obj in (
        al.TaskGraph,
        al.TaskSpec,
        al.RetryPolicy,
        al.ResearchBatch,
        al.GateRequest,
        al.GateReport,
        al.PreflightCheck,
        al.PreflightReport,
        al.RunReport,
        al.ReleasePlan,
        al.DeploymentRecord,
        al.WatchdogReport,
        al.TelemetryEvent,
        al.IncidentProtocol,
        al.ExecutionReconcileReport,
        al.TruncationAuditReport,
        al.reconcile_plan_fills,
        al.verify_audit_wal,
    ):
        assert getattr(obj, "__doc__", None), f"{obj} missing docstring"


def test_live_lab_gate_preflight_telemetry_incident_and_deploy_ops() -> None:
    """End-to-end offline coverage for `lab.gate`, `lab.preflight`, `lab.telemetry`, `lab.incident`."""
    lab = al.AlfarsLab.from_env()

    # 1. SubmitGate blocks before cutoff/data_range and passes after configuration
    req_submit = al.GateRequest("SubmitGate", [])
    assert req_submit.kind == "SubmitGate" and req_submit.inputs == []
    assert "GateRequest(" in repr(req_submit)

    blocked = lab.gate(req_submit)
    assert blocked.verdict.startswith("Block:")
    assert blocked.request.kind == "SubmitGate"
    assert blocked.request.inputs == []
    assert blocked.at > 0
    assert len(blocked.checks) == 2
    assert "GateReport(" in repr(blocked)
    assert "PreflightCheck(" in repr(blocked.checks[0])

    lab.set_cutoff("2024-06-30")
    lab.set_data_range("2024-01-01", "2024-12-31")
    passed = lab.gate(req_submit)
    assert passed.verdict == "Pass"

    # ParamConsistency gate passes on unique key=value and blocks on duplicates
    req_params = al.GateRequest("ParamConsistency", ["alpha=1", "beta=2"])
    assert req_params.inputs == ["alpha=1", "beta=2"]
    assert lab.gate(req_params).verdict == "Pass"
    assert lab.gate(al.GateRequest("ParamConsistency", ["k=1", "k=2"])).verdict.startswith("Block:")

    # 2. Preflight over ResearchBatch reports check details and timestamp
    retry = al.RetryPolicy("NonRetryable", 0, 0)
    missing_task = al.TaskSpec("t-pre", "ReportRun", ["missing.artifact"], ["out"], retry, [])
    preflight = lab.preflight(al.ResearchBatch("batch-pre", [missing_task]))
    assert preflight.ok is False
    assert preflight.at > 0
    assert len(preflight.checks) == 1 and preflight.checks[0].status == "Fail"
    assert "PreflightReport(" in repr(preflight)

    # 3. Deploy + Watchdog + Telemetry emit real DeploymentRecord, WatchdogReport, TelemetryEvent
    plan = al.ReleasePlan(
        release_id="rel-ops-1",
        version="v2.0.0",
        config_version="cfg-200",
        target="research",
        window=("2024-01-01", "2024-06-30"),
    )
    dep = lab.deploy(plan)
    assert dep.release_id == "rel-ops-1"
    assert dep.version == "v2.0.0"
    assert dep.config_version == "cfg-200"
    assert dep.env_diff is None or isinstance(dep.env_diff, str)
    assert dep.at > 0
    assert "DeploymentRecord(" in repr(dep)

    wd = lab.watchdog()
    assert wd.self_ok is True
    assert wd.at > 0
    assert "WatchdogReport(" in repr(wd)

    telemetry = lab.telemetry()
    assert len(telemetry) >= 1
    ev = telemetry[-1]
    assert ev.module == "lab"
    assert ev.kind == "Throughput"
    assert ev.metric == "deploy"
    assert ev.value == 1.0
    assert ev.at > 0
    assert "TelemetryEvent(" in repr(ev)

    # 4. RunReport repr via task submission + rerun
    report_task = al.TaskSpec(
        "r-ops", "ReportRun", ["2024-01-01", "2024-01-31"], ["audit-report"], retry, []
    )
    gid = lab.submit(al.TaskGraph([report_task], [], "v1"))
    run_rep = lab.rerun(gid)
    assert run_rep.state == "Succeeded"
    assert "RunReport(" in repr(run_rep)

    # 5. Incident protocol records monotonic audit archive IDs
    inc_id_1 = lab.incident(
        al.IncidentProtocol("inc-ops-1", "feed-lag", "Degrade", ["switch-backup"])
    )
    inc_id_2 = lab.incident(
        al.IncidentProtocol("inc-ops-2", "risk-limit", "CancelInFlight", ["cancel-all"])
    )
    assert isinstance(inc_id_1, int) and isinstance(inc_id_2, int)
    assert inc_id_2 > inc_id_1
    lab.close()
