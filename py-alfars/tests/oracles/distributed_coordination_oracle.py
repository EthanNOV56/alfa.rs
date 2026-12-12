"""Independent strictly-stdlib-only pure-Python reference oracle for L3 ``alfars-distributed`` (ADR-021).

Hard independence contract (``docs/developer/algorithms/l3/alfars-distributed/protocol-fencing-http-and-oracle.md`` §5.3):
- Imports strictly Python standard library modules ONLY:
  ``collections.abc``, ``copy``, ``dataclasses``, ``datetime``, ``hashlib``, ``json``,
  ``socket``, ``struct``, ``typing``.
- ZERO ``alfars`` imports, ZERO ``numpy`` / ``scipy`` / ``pandas`` / ``polars`` / ``pyarrow`` /
  ``requests`` / ``httpx`` / ``lightgbm`` / ``clarabel`` / ``sklearn`` or any third-party package
  (verified hermetically under ``sys.meta_path`` import blocker in CI).
- Every fixture constructed by or passed to these helpers is an explicitly synthetic
  protocol/verification fixture (never live market evidence).

Implements all 5 independent verification families from first principles:
  1. Domain-separated canonical SHA-256 identity derivation (all 19 production tags, compact
     struct-declaration-order JSON & prefix-free ``identity_digest``), closed 15-bound
     ``DistributedTaskLimits`` validation, worker compatibility policy, 43-byte canonical unpadded
     base64url credential validation, and full-roster branchless constant-time auth.
  2. Loopback HTTP/1.1 framing, zero-``reqwest`` strict ``http://`` URI parser, $O(N)$ incremental
     ``\\r\\n\\r\\n`` header scanning with overflow prefix chaining, exact endpoint header allowlists,
     strict ``0x21..=0x7e`` Bearer grammar, 19-code HTTP status matrix, and live raw-TCP probes.
  3. Single-authority ``coordinator_generation`` reopen recovery, monotonic lease deadlines &
     strictly monotonic ``fencing_epoch``, strict 7-level fencing error precedence, physical
     ``FinalHoldout`` isolation, and worker ``active -> draining -> offline`` / re-registration FSM.
  4. Mining wave lifecycle (``draft -> discovering -> discovery_closed -> admitting -> published``
     and ``aborted``), checkpoint monotonicity vs. exact-payload idempotency, result first-commit vs.
     ``ResultReplay`` vs. ``nondeterministic_result``/``invalid_result`` wave abort, and CoW rollback.
  5. Fail-closed coordination audit replay verifier across all 16 ``ResearchCoordinationAuditKind``
     variants (10 unique transition tuples, 6 repeatable transitions) matching
     ``alfars.replay_coordination_audit`` / ``replay_research_coordination`` bit-for-bit.
"""

from __future__ import annotations

import copy
import hashlib
import json
import socket
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

# ---------------------------------------------------------------------------
# Protocol Constants & Closed Registries
# ---------------------------------------------------------------------------

FORMAT_VERSION: int = 1
LEASE_TTL_MICROS: int = 300_000_000
RENEW_AFTER_MICROS: int = 100_000_000
MAX_AUTHORITY_WORKERS: int = 1_024
MAX_COLLECTION_ITEMS: int = 1_000_000
MAX_JSON_DEPTH: int = 128
MAX_LEASE_BATCH: int = 4_096
MAX_MANIFEST_BYTES: int = 536_870_912
MAX_OWNER_BYTES: int = 68_719_476_736
MAX_SNAPSHOT_BYTES: int = 70_368_744_177_664

HEADER_BUFFER_BYTES: int = 4_608
HEADER_READ_CHUNK_BYTES: int = 1_024
START_LINE_BYTES: int = 512
HEADER_SECTION_BYTES: int = 4_096
MAX_HEADER_FIELDS: int = 16
MAX_HEADER_NAME_BYTES: int = 64
MAX_HEADER_VALUE_BYTES: int = 512
REGISTER_BODY_BYTES: int = 65_536
LEASE_BODY_BYTES: int = 4_096
TASK_BODY_BYTES: int = 16_777_216
ERROR_DETAIL_BYTES: int = 4_096
MAX_IN_FLIGHT_CONNECTIONS: int = 64
MAX_RESEARCH_AUDIT_BYTES: int = 1_048_576

RESEARCH_COORDINATION_AUDIT_SCHEMA: str = "alfars.distributed.research_coordination.v1"

SATURATED_503_BODY: bytes = (
    b'{"format_version":1,"code":"coordinator_unavailable",'
    b'"detail":"coordinator connection limit saturated"}'
)

# All 19 production domain tags (exact NUL-terminated wire bytes) + profile helper tag
DOMAIN_COORDINATOR_JOURNAL: bytes = b"alfars.research-coordinator-journal-v1\x00"
DOMAIN_WAREHOUSE_ROOT: bytes = b"alfars.research-coordinator-warehouse-root-v1\x00"
DOMAIN_TRANSFER_ROOT: bytes = b"alfars.research-coordinator-transfer-root-v1\x00"
DOMAIN_COORDINATOR_AUTHORITY: bytes = b"alfars.research-coordinator-authority-v1\x00"
DOMAIN_MINING_WAVE_SPEC: bytes = b"alfars.mining-wave-spec\x00"
DOMAIN_MINING_WAVE: bytes = b"alfars.mining-wave\x00"
DOMAIN_RESEARCH_TASK: bytes = b"alfars.research-task\x00"
DOMAIN_RESEARCH_TASK_ENVELOPE: bytes = b"alfars.research-task-envelope\x00"
DOMAIN_RESEARCH_WORKER: bytes = b"alfars.research-worker\x00"
DOMAIN_RESEARCH_WORKER_SESSION: bytes = b"alfars.research-worker-session\x00"
DOMAIN_RESEARCH_TASK_CHECKPOINT: bytes = b"alfars.research-task-checkpoint\x00"
DOMAIN_RESEARCH_TASK_RESULT_RECEIPT: bytes = b"alfars.research-task-result-receipt\x00"
DOMAIN_RESEARCH_WORKER_FEATURES: bytes = b"alfars.research-worker-features.v1\x00"
DOMAIN_WORKER_COMPATIBILITY_POLICY: bytes = b"alfars.research-worker-compatibility-policy\x00"
DOMAIN_WORKER_CREDENTIAL_SET: bytes = b"alfars.research-worker-credential-set\x00"
DOMAIN_DISTRIBUTED_MINE_SEMANTIC_TASK: bytes = b"alfars.distributed-mine-semantic-task\x00"
DOMAIN_DISTRIBUTED_UNIVERSE_SELECTION: bytes = b"alfars.distributed-universe-selection\x00"
DOMAIN_MINING_WAVE_FACTOR_BATCH: bytes = b"alfars.mining-wave-factor-batch\x00"
DOMAIN_MINING_WAVE_FACTOR_REPORT: bytes = b"alfars.mining-wave-factor-report\x00"
DOMAIN_FACTOR_RESEARCH_PROFILE: bytes = b"alfars.factor-research-profile\x00"

ALL_19_PRODUCTION_DOMAIN_TAGS: tuple[bytes, ...] = (
    DOMAIN_COORDINATOR_JOURNAL,
    DOMAIN_WAREHOUSE_ROOT,
    DOMAIN_TRANSFER_ROOT,
    DOMAIN_COORDINATOR_AUTHORITY,
    DOMAIN_MINING_WAVE_SPEC,
    DOMAIN_MINING_WAVE,
    DOMAIN_RESEARCH_TASK,
    DOMAIN_RESEARCH_TASK_ENVELOPE,
    DOMAIN_RESEARCH_WORKER,
    DOMAIN_RESEARCH_WORKER_SESSION,
    DOMAIN_RESEARCH_TASK_CHECKPOINT,
    DOMAIN_RESEARCH_TASK_RESULT_RECEIPT,
    DOMAIN_RESEARCH_WORKER_FEATURES,
    DOMAIN_WORKER_COMPATIBILITY_POLICY,
    DOMAIN_WORKER_CREDENTIAL_SET,
    DOMAIN_DISTRIBUTED_MINE_SEMANTIC_TASK,
    DOMAIN_DISTRIBUTED_UNIVERSE_SELECTION,
    DOMAIN_MINING_WAVE_FACTOR_BATCH,
    DOMAIN_MINING_WAVE_FACTOR_REPORT,
)

ALL_ERROR_CODES: tuple[str, ...] = (
    "invalid_request",
    "unsupported_version",
    "unsupported_capability",
    "authentication_failed",
    "scope_mismatch",
    "not_found",
    "integrity",
    "resource_limit",
    "authority_busy",
    "authority_binding_mismatch",
    "coordinator_unavailable",
    "lease_expired",
    "stale_session",
    "stale_generation",
    "stale_fence",
    "invalid_result",
    "nondeterministic_result",
    "conflict",
    "internal",
)

ALL_WAVE_STATES: tuple[str, ...] = (
    "draft",
    "discovering",
    "discovery_closed",
    "admitting",
    "published",
    "aborted",
)

ALL_WORKER_STATES: tuple[str, ...] = ("active", "draining", "offline")
ALL_WORKER_OS: tuple[str, ...] = ("linux", "windows")
ALL_WORKER_ARCH: tuple[str, ...] = ("x86_64",)
ALL_WORKER_COMPUTE: tuple[str, ...] = ("cpu",)
ALL_WORKER_CAPABILITIES: tuple[str, ...] = ("cpu_mine_data_cache_v1",)

ORACLE_ERROR_HTTP_STATUS: dict[str, int] = {
    "invalid_request": 400,
    "unsupported_version": 400,
    "unsupported_capability": 400,
    "scope_mismatch": 400,
    "authentication_failed": 401,
    "not_found": 404,
    "integrity": 409,
    "authority_binding_mismatch": 409,
    "lease_expired": 409,
    "stale_session": 409,
    "stale_generation": 409,
    "stale_fence": 409,
    "invalid_result": 409,
    "nondeterministic_result": 409,
    "conflict": 409,
    "resource_limit": 413,
    "authority_busy": 503,
    "coordinator_unavailable": 503,
    "internal": 503,
}

JSON_HEADERS: frozenset[str] = frozenset(
    {"authorization", "content-length", "content-type", "host"}
)
BLOB_GET_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "content-length",
        "host",
        "x-alfars-coordinator-generation",
        "x-alfars-fencing-epoch",
        "x-alfars-format-version",
        "x-alfars-task-fingerprint",
        "x-alfars-worker-session-id",
    }
)
BLOB_PUT_HEADERS: frozenset[str] = BLOB_GET_HEADERS | frozenset(
    {"content-type", "x-alfars-media-type", "x-alfars-sha256"}
)

RESEARCH_COORDINATION_AUDIT_KINDS: tuple[str, ...] = (
    "AuthorityOpened",
    "AuthorityRejected",
    "WaveTransition",
    "WorkerRegistered",
    "WorkerDraining",
    "WorkerOffline",
    "LeaseGranted",
    "LeaseRenewed",
    "LeaseExpired",
    "LeaseReassigned",
    "CheckpointCommitted",
    "ResultCommitted",
    "ResultReplay",
    "ResultNondeterministic",
    "ResultInvalid",
    "AdmissionCommitted",
)

UNIQUE_TRANSITION_AUDIT_KINDS: frozenset[str] = frozenset(
    {
        "AuthorityOpened",
        "AuthorityRejected",
        "WorkerRegistered",
        "LeaseGranted",
        "LeaseExpired",
        "LeaseReassigned",
        "ResultCommitted",
        "ResultNondeterministic",
        "ResultInvalid",
        "AdmissionCommitted",
    }
)

REPEATABLE_TRANSITION_AUDIT_KINDS: frozenset[str] = (
    frozenset(RESEARCH_COORDINATION_AUDIT_KINDS) - UNIQUE_TRANSITION_AUDIT_KINDS
)

_RESEARCH_AUDIT_FIELD_ORDER: tuple[str, ...] = (
    "format_version",
    "kind",
    "authority_id",
    "coordinator_generation",
    "wave_id",
    "worker_id",
    "session_id",
    "task_id",
    "fencing_epoch",
    "owner_ids",
    "error",
)

_HEX_LOWER: frozenset[str] = frozenset("0123456789abcdef")
_BASE64URL_ALPHABET: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
_BASE64URL_INDEX: dict[int, int] = {
    ord(ch): idx for idx, ch in enumerate(_BASE64URL_ALPHABET)
}
_UNIX_EPOCH: date = date(1970, 1, 1)


class DistributedOracleError(Exception):
    """Structured fail-closed error emitted by the distributed coordination oracle."""

    def __init__(self, code: str, detail: str) -> None:
        if code not in ORACLE_ERROR_HTTP_STATUS:
            raise ValueError(f"unknown distributed error code: {code!r}")
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class CoordinationAuditReplayError(Exception):
    """Fail-closed validation error matching ``AuditError::ValidationFailed``."""


# ---------------------------------------------------------------------------
# Family 1: Domain-Separated Canonical SHA-256 Identities, Policy & Credentials
# ---------------------------------------------------------------------------


def oracle_is_valid_sha256_hex(value: Any) -> bool:
    """Return True iff ``value`` is a 64-character lowercase hexadecimal SHA-256 string."""
    return isinstance(value, str) and len(value) == 64 and all(ch in _HEX_LOWER for ch in value)


def oracle_is_valid_git_hash(value: Any) -> bool:
    """Return True iff ``value`` is a 40-character lowercase hexadecimal Git SHA-1 string."""
    return isinstance(value, str) and len(value) == 40 and all(ch in _HEX_LOWER for ch in value)


def oracle_iso_to_epoch_days(iso_day: str) -> int:
    """Convert ``YYYY-MM-DD`` to integer epoch days matching ``alfars_core::time::Date``."""
    return (date.fromisoformat(iso_day) - _UNIX_EPOCH).days


def oracle_canonical_json_bytes(value: Any) -> bytes:
    """Serialize ``value`` as compact UTF-8 JSON preserving exact dict field declaration order."""
    return json.dumps(
        value,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def oracle_hash_canonical(domain: bytes, value: Any) -> str:
    """Compute ``SHA256(domain || be64(|J|) || J)`` matching ``error::hash_canonical``."""
    encoded = oracle_canonical_json_bytes(value)
    h = hashlib.sha256()
    h.update(domain)
    h.update(struct.pack(">Q", len(encoded)))
    h.update(encoded)
    return h.hexdigest()


def oracle_identity_digest(domain: bytes, fields: Sequence[bytes]) -> str:
    """Compute prefix-free ``SHA256(domain || be64(n) || concat(be64(|f_i|) || f_i))``."""
    h = hashlib.sha256()
    h.update(domain)
    h.update(struct.pack(">Q", len(fields)))
    for item in fields:
        h.update(struct.pack(">Q", len(item)))
        h.update(item)
    return h.hexdigest()


def oracle_worker_feature_fingerprint(*, gpu: bool = False) -> str:
    """Compute raw newline-delimited worker feature fingerprint (Tag #13)."""
    h = hashlib.sha256()
    h.update(DOMAIN_RESEARCH_WORKER_FEATURES)
    h.update(b"cpu_mine_data_cache_v1\n")
    if gpu:
        h.update(b"gpu\n")
    return h.hexdigest()


def oracle_derive_authority_binding(
    *,
    journal_root: bytes,
    journal_schema: str,
    warehouse_format_version: int,
    warehouse_research_namespace: str,
    warehouse_root: bytes,
    transfer_root: bytes,
    credential_set_fingerprint: str,
    worker_policy_fingerprint: str,
) -> dict[str, Any]:
    """Derive ``ResearchCoordinatorAuthorityBinding`` digests (Tags #1-#4)."""
    wfv_be = struct.pack(">H", warehouse_format_version)
    journal_id = oracle_identity_digest(
        DOMAIN_COORDINATOR_JOURNAL,
        [journal_root, journal_schema.encode("utf-8")],
    )
    warehouse_root_fp = oracle_identity_digest(
        DOMAIN_WAREHOUSE_ROOT,
        [warehouse_root, wfv_be, warehouse_research_namespace.encode("utf-8")],
    )
    transfer_root_fp = oracle_identity_digest(
        DOMAIN_TRANSFER_ROOT,
        [transfer_root],
    )
    authority_id = oracle_identity_digest(
        DOMAIN_COORDINATOR_AUTHORITY,
        [
            journal_id.encode("ascii"),
            journal_schema.encode("utf-8"),
            wfv_be,
            warehouse_research_namespace.encode("utf-8"),
            warehouse_root_fp.encode("ascii"),
            transfer_root_fp.encode("ascii"),
            credential_set_fingerprint.encode("ascii"),
            worker_policy_fingerprint.encode("ascii"),
        ],
    )
    return {
        "format_version": FORMAT_VERSION,
        "authority_id": authority_id,
        "journal_id": journal_id,
        "journal_schema": journal_schema,
        "warehouse_format_version": warehouse_format_version,
        "warehouse_research_namespace": warehouse_research_namespace,
        "warehouse_root_fingerprint": warehouse_root_fp,
        "transfer_root_fingerprint": transfer_root_fp,
        "credential_set_fingerprint": credential_set_fingerprint,
        "worker_policy_fingerprint": worker_policy_fingerprint,
    }


def oracle_derive_factor_research_profile_fingerprint(profile_dict: Mapping[str, Any]) -> str:
    """Compute ``FactorResearchProfile.deterministic_fingerprint`` (with empty placeholder)."""
    canonical = {
        "family_alias": profile_dict["family_alias"],
        "family_description": profile_dict["family_description"],
        "market": profile_dict["market"],
        "universe": profile_dict["universe"],
        "fdr_method": profile_dict["fdr_method"],
        "fdr_alpha": float(profile_dict["fdr_alpha"]),
        "minimum_effect": float(profile_dict["minimum_effect"]),
        "desired_power": float(profile_dict["desired_power"]),
        "actor": profile_dict["actor"],
        "window": profile_dict["window"],
        "folds": profile_dict["folds"],
        "final_holdout": profile_dict["final_holdout"],
        "bins": int(profile_dict["bins"]),
        "booksize": float(profile_dict["booksize"]),
        "capacity_booksize": float(profile_dict["capacity_booksize"]),
        "participation_cap": float(profile_dict["participation_cap"]),
        "max_task_allocation_bytes": int(profile_dict["max_task_allocation_bytes"]),
        "deterministic_fingerprint": "",
    }
    return oracle_hash_canonical(DOMAIN_FACTOR_RESEARCH_PROFILE, canonical)


def oracle_derive_mining_wave_spec_id(
    *,
    research_namespace: str,
    profile_dict: Mapping[str, Any],
    research_scope_id: str,
    data_snapshot_id: str,
    discovery_requests: Sequence[Mapping[str, Any]],
    limits_dict: Mapping[str, Any],
    format_version: int = FORMAT_VERSION,
) -> str:
    """Compute ``MiningWaveSpecId`` (Tag #5) matching ``types::MiningWaveSpec::recompute_id``."""
    identity = {
        "format_version": format_version,
        "research_namespace": research_namespace,
        "profile": dict(profile_dict),
        "research_scope_id": research_scope_id,
        "data_snapshot_id": data_snapshot_id,
        "discovery_requests": [dict(r) for r in discovery_requests],
        "limits": dict(limits_dict),
    }
    return oracle_hash_canonical(DOMAIN_MINING_WAVE_SPEC, identity)


def oracle_derive_mining_wave_id(research_namespace: str, sequence: int, spec_id: str) -> str:
    """Compute ``MiningWaveId`` (Tag #6)."""
    return oracle_hash_canonical(DOMAIN_MINING_WAVE, [research_namespace, sequence, spec_id])


def oracle_derive_research_task_id(
    wave_id: str,
    ordinal: int,
    input_owners: Sequence[Mapping[str, Any]],
    *,
    kind: str = "discovery_fold",
    capability: str = "cpu_mine_data_cache_v1",
) -> str:
    """Compute ``ResearchTaskId`` (Tag #7)."""
    return oracle_hash_canonical(
        DOMAIN_RESEARCH_TASK,
        [wave_id, kind, ordinal, [dict(o) for o in input_owners], capability],
    )


def oracle_derive_task_envelope_fingerprint(envelope: Mapping[str, Any]) -> str:
    """Compute ``ResearchTaskEnvelope.fingerprint`` (Tag #8) with empty ``""`` placeholder."""
    sealed = dict(envelope)
    sealed["fingerprint"] = ""
    return oracle_hash_canonical(DOMAIN_RESEARCH_TASK_ENVELOPE, sealed)


def oracle_derive_worker_id(node_name: str, credential_sha256: str) -> str:
    """Compute ``ResearchWorkerId`` (Tag #9)."""
    return oracle_hash_canonical(DOMAIN_RESEARCH_WORKER, [node_name, credential_sha256])


def oracle_derive_worker_session_id(
    worker_id: str, coordinator_generation: int, ordinal: int
) -> str:
    """Compute ``ResearchWorkerSessionId`` (Tag #10)."""
    return oracle_hash_canonical(
        DOMAIN_RESEARCH_WORKER_SESSION,
        [worker_id, coordinator_generation, ordinal],
    )


def oracle_derive_checkpoint_id(
    *,
    task_id: str,
    sequence: int,
    task_fingerprint: str,
    payload_sha256: str,
    worker_session_id: str,
    fencing_epoch: int,
) -> str:
    """Compute ``ResearchTaskCheckpointId`` (Tag #11)."""
    return oracle_hash_canonical(
        DOMAIN_RESEARCH_TASK_CHECKPOINT,
        [task_id, sequence, task_fingerprint, payload_sha256, worker_session_id, fencing_epoch],
    )


def oracle_derive_result_receipt_id(
    *,
    task_id: str,
    task_fingerprint: str,
    semantic_owner_id: str,
    semantic_owner_sha256: str,
    worker_session_id: str,
    fencing_epoch: int,
) -> str:
    """Compute ``ResearchTaskReceiptId`` (Tag #12)."""
    return oracle_hash_canonical(
        DOMAIN_RESEARCH_TASK_RESULT_RECEIPT,
        [
            task_id,
            task_fingerprint,
            semantic_owner_id,
            semantic_owner_sha256,
            worker_session_id,
            fencing_epoch,
        ],
    )


def oracle_derive_compatibility_policy_fingerprint(
    *,
    code_git_hash: str,
    cargo_lock_sha256: str,
    rustc_semver: str,
    feature_fingerprint: str,
    allowed_binaries: Sequence[Mapping[str, Any]],
    format_version: int = FORMAT_VERSION,
) -> str:
    """Compute ``ResearchWorkerCompatibilityPolicy.deterministic_fingerprint`` (Tag #14)."""
    return oracle_hash_canonical(
        DOMAIN_WORKER_COMPATIBILITY_POLICY,
        [
            format_version,
            code_git_hash,
            cargo_lock_sha256,
            rustc_semver,
            feature_fingerprint,
            [dict(b) for b in allowed_binaries],
        ],
    )


def oracle_derive_credential_set_fingerprint(roster: Sequence[tuple[str, str]]) -> str:
    """Compute ``credential_set_fingerprint`` (Tag #15) over sorted unique ``(node, sha256)`` pairs."""
    sorted_pairs = sorted((str(n), str(h)) for n, h in roster)
    return oracle_hash_canonical(
        DOMAIN_WORKER_CREDENTIAL_SET,
        [[n, h] for n, h in sorted_pairs],
    )


def oracle_derive_semantic_task_fingerprint(
    *,
    data_snapshot_id: str,
    request_ordinal: int,
    request_fingerprint: str,
    deterministic_seed: int,
    max_task_allocation_bytes: int,
    format_version: int = FORMAT_VERSION,
) -> str:
    """Compute ``payload.task_fingerprint`` (Tag #16)."""
    return oracle_hash_canonical(
        DOMAIN_DISTRIBUTED_MINE_SEMANTIC_TASK,
        [
            format_version,
            data_snapshot_id,
            request_ordinal,
            request_fingerprint,
            deterministic_seed,
            max_task_allocation_bytes,
        ],
    )


def oracle_derive_universe_selection_fingerprint(
    resolved_base: Any,
    sorted_excludes: Sequence[str],
    participation: Any,
    instrument_ids: Sequence[int],
) -> str:
    """Compute ``universe_selection_fingerprint`` (Tag #17)."""
    return oracle_hash_canonical(
        DOMAIN_DISTRIBUTED_UNIVERSE_SELECTION,
        [resolved_base, list(sorted_excludes), participation, list(instrument_ids)],
    )


def oracle_derive_factor_batch_fingerprint(batch_request: Any) -> str:
    """Compute ``admission.request_fingerprint`` (Tag #18)."""
    return oracle_hash_canonical(DOMAIN_MINING_WAVE_FACTOR_BATCH, batch_request)


def oracle_derive_factor_report_fingerprint(batch_report: Any) -> str:
    """Compute ``admission.report_fingerprint`` (Tag #19)."""
    return oracle_hash_canonical(DOMAIN_MINING_WAVE_FACTOR_REPORT, batch_report)


def oracle_validate_distributed_task_limits(limits: Mapping[str, int]) -> None:
    """Validate all 15 closed v1 ``DistributedTaskLimits`` bounds (fail closed: ``resource_limit``)."""
    counts = (
        limits["max_manifest_members"],
        limits["max_wave_tasks"],
        limits["max_task_inputs"],
        limits["max_directed_candidates"],
    )
    byte_caps = (
        limits["max_task_bytes"],
        limits["max_checkpoint_bytes"],
        limits["max_result_bytes"],
        limits["max_transfer_blob_bytes"],
        limits["max_task_allocation_bytes"],
    )
    bad = (
        any(v <= 0 or v > MAX_COLLECTION_ITEMS for v in counts)
        or not (1 <= limits["max_workers"] <= MAX_AUTHORITY_WORKERS)
        or not (1 <= limits["max_json_depth"] <= MAX_JSON_DEPTH)
        or not (1 <= limits["max_lease_batch"] <= MAX_LEASE_BATCH)
        or not (1 <= limits["max_concurrent_tasks_per_worker"] <= MAX_LEASE_BATCH)
        or not (1 <= limits["max_manifest_bytes"] <= MAX_MANIFEST_BYTES)
        or not (1 <= limits["max_snapshot_bytes"] <= MAX_SNAPSHOT_BYTES)
        or any(v <= 0 or v > MAX_OWNER_BYTES for v in byte_caps)
        or limits["max_manifest_bytes"] > limits["max_snapshot_bytes"]
        or limits["max_task_bytes"] > limits["max_transfer_blob_bytes"]
        or limits["max_checkpoint_bytes"] > limits["max_transfer_blob_bytes"]
        or limits["max_result_bytes"] > limits["max_transfer_blob_bytes"]
        or limits["max_lease_batch"] > limits["max_wave_tasks"]
        or limits["max_concurrent_tasks_per_worker"] > limits["max_wave_tasks"]
    )
    if bad:
        raise DistributedOracleError(
            "resource_limit", "distributed task limits violate the v1 closed bounds"
        )


def oracle_is_valid_base64url_credential_43(raw: bytes) -> bool:
    """Return True iff ``raw`` is an exact 43-byte canonical unpadded RFC 4648 §5 base64url 32B secret."""
    if len(raw) != 43:
        return False
    for b in raw:
        if b not in _BASE64URL_INDEX:
            return False
    return (_BASE64URL_INDEX[raw[42]] & 0b11) == 0


def oracle_authenticate_credential_roster(
    roster: Sequence[tuple[str, bytes]],
    presented_sha256: bytes,
) -> tuple[str | None, int]:
    """Full-roster branchless bitwise XOR/OR credential scan matching ``authority::CredentialRoster``."""
    if len(presented_sha256) != 32:
        return (None, 0)
    matched_idx = 0
    found_mask = 0
    scanned = 0
    for idx, (_node, expected) in enumerate(roster):
        if len(expected) != 32:
            raise DistributedOracleError("invalid_request", "roster digest must be 32 bytes")
        diff = 0
        for a, b in zip(expected, presented_sha256, strict=True):
            diff |= a ^ b
        # Branchless zero-test: 1 iff diff == 0 else 0
        is_match = (((diff - 1) & 0xFFFF) >> 8) & 1
        select_mask = -is_match
        matched_idx = (matched_idx & ~select_mask) | (idx & select_mask)
        found_mask |= is_match
        scanned += 1
    if found_mask != 0:
        return (roster[matched_idx][0], scanned)
    return (None, scanned)


def oracle_worker_policy_admits(
    policy: Mapping[str, Any],
    declaration: Mapping[str, Any],
) -> bool:
    """Evaluate closed ``ResearchWorkerCompatibilityPolicy::admits`` rules."""
    build = declaration.get("build", {})
    plat = declaration.get("platform", {})
    if (
        declaration.get("format_version") != FORMAT_VERSION
        or build.get("code_git_hash") != policy["code_git_hash"]
        or build.get("cargo_lock_sha256") != policy["cargo_lock_sha256"]
        or build.get("rustc_semver") != policy["rustc_semver"]
        or build.get("feature_fingerprint") != policy["feature_fingerprint"]
        or plat.get("operating_system") not in ALL_WORKER_OS
        or plat.get("architecture") != "x86_64"
        or plat.get("pointer_width") != 64
        or plat.get("compute") != "cpu"
        or list(declaration.get("capabilities", ())) != ["cpu_mine_data_cache_v1"]
    ):
        return False
    candidate = {
        "operating_system": plat["operating_system"],
        "architecture": plat["architecture"],
        "pointer_width": plat["pointer_width"],
        "compute": plat["compute"],
        "binary_sha256": build.get("binary_sha256"),
    }
    return any(dict(entry) == candidate for entry in policy["allowed_binaries"])


# ---------------------------------------------------------------------------
# Family 2: Loopback HTTP/1.1 Framing, URI Grammar & Raw TCP Security Probes
# ---------------------------------------------------------------------------


def oracle_parse_loopback_http_endpoint(raw: str) -> dict[str, Any]:
    """Strict zero-``reqwest`` loopback ``http://`` URI parser matching ``config.rs``."""
    raw_bytes = raw.encode("utf-8", errors="surrogatepass")
    if any(not (0x21 <= b < 0x7F) or b in (ord("@"), ord("?"), ord("#")) for b in raw_bytes):
        raise DistributedOracleError("invalid_request", "worker endpoint contains forbidden URI chars")
    if not raw.startswith("http://"):
        raise DistributedOracleError("invalid_request", "worker endpoint must use lowercase http://")
    rest = raw[len("http://") :]
    if "/" in rest:
        authority, trailing = rest.split("/", 1)
        if trailing != "":
            raise DistributedOracleError("invalid_request", "worker endpoint must not contain path")
    else:
        authority = rest

    def _parse_port(port_str: str) -> int:
        if not port_str or port_str.startswith("0") or not port_str.isascii() or not port_str.isdigit():
            raise DistributedOracleError("invalid_request", "port must be canonical non-zero decimal")
        port_val = int(port_str)
        if not (1 <= port_val <= 65_535):
            raise DistributedOracleError("invalid_request", "port out of range")
        return port_val

    if authority.startswith("[::1]"):
        after_v6 = authority[len("[::1]") :]
        if after_v6 == "":
            port = 80
        elif after_v6.startswith(":"):
            port = _parse_port(after_v6[1:])
        else:
            raise DistributedOracleError("invalid_request", "invalid IPv6 loopback authority")
        return {
            "host": "ipv6",
            "port": port,
            "socket_addrs": [("::1", port)],
            "host_header": f"[::1]:{port}",
        }
    if authority.startswith("["):
        raise DistributedOracleError("invalid_request", "IPv6 endpoint must be [::1]")
    if ":" in authority:
        host_str, port_str = authority.split(":", 1)
        if ":" in port_str:
            raise DistributedOracleError("invalid_request", "malformed colons in authority")
        port = _parse_port(port_str)
    else:
        host_str = authority
        port = 80

    if host_str == "127.0.0.1":
        return {
            "host": "ipv4",
            "port": port,
            "socket_addrs": [("127.0.0.1", port)],
            "host_header": f"127.0.0.1:{port}",
        }
    if host_str == "localhost":
        return {
            "host": "localhost",
            "port": port,
            "socket_addrs": [("127.0.0.1", port), ("::1", port)],
            "host_header": f"127.0.0.1:{port}",
        }
    raise DistributedOracleError("invalid_request", "host must be loopback (127.0.0.1, localhost, [::1])")


def oracle_incremental_scan_http_head(
    chunks: Sequence[bytes],
    *,
    max_header_bytes: int = HEADER_BUFFER_BYTES,
) -> tuple[bytes, bytes, int]:
    """Incremental $O(N)$ ``\\r\\n\\r\\n`` scanner matching ``http::read_request_head_from``."""
    buf = bytearray()
    total_window_checks = 0
    for chunk in chunks:
        if not chunk:
            raise DistributedOracleError("invalid_request", "HTTP request ended before its header")
        remaining = max_header_bytes - len(buf)
        if remaining == 0:
            raise DistributedOracleError("resource_limit", "HTTP header exceeds fixed buffer")
        take = chunk[: min(HEADER_READ_CHUNK_BYTES, remaining)]
        prev_len = len(buf)
        buf.extend(take)
        scan_start = max(0, prev_len - 3)
        search_slice = bytes(buf[scan_start:])
        total_window_checks += max(0, len(search_slice) - 3)
        rel = search_slice.find(b"\r\n\r\n")
        if rel >= 0:
            end = scan_start + rel + 4
            # Preserve any extra bytes from this chunk plus remaining unconsumed chunks as prefix
            remainder_in_chunk = chunk[len(take) :]
            overflow = bytes(buf[end:]) + remainder_in_chunk
            return (bytes(buf[:end]), overflow, total_window_checks)
    if len(buf) >= max_header_bytes:
        raise DistributedOracleError("resource_limit", "HTTP header exceeds fixed buffer")
    raise DistributedOracleError("invalid_request", "HTTP request ended before its header")


def _match_blob_parts(path: str) -> tuple[str, str] | None:
    parts = path.split("/")
    if (
        len(parts) == 6
        and parts[0] == ""
        and parts[1] == "v1"
        and parts[2] == "tasks"
        and parts[4] == "blobs"
        and oracle_is_valid_sha256_hex(parts[3])
        and oracle_is_valid_sha256_hex(parts[5])
    ):
        return (parts[3], parts[5])
    return None


def oracle_match_route(method: str, path: str) -> tuple[str, int, frozenset[str], str | None] | None:
    """Match closed endpoint route table before any body read/allocation."""
    if method == "POST":
        if path == "/v1/workers/register":
            return ("register", REGISTER_BODY_BYTES, JSON_HEADERS, "application/json")
        if path == "/v1/tasks/lease":
            return ("lease", LEASE_BODY_BYTES, JSON_HEADERS, "application/json")
        if path in ("/v1/tasks/renew", "/v1/tasks/checkpoint", "/v1/tasks/commit", "/v1/tasks/status"):
            return (path.rsplit("/", 1)[-1], TASK_BODY_BYTES, JSON_HEADERS, "application/json")
        return None
    if method == "GET" and _match_blob_parts(path) is not None:
        return ("get_blob", 0, BLOB_GET_HEADERS, None)
    if method == "PUT" and _match_blob_parts(path) is not None:
        return ("put_blob", MAX_OWNER_BYTES, BLOB_PUT_HEADERS, "application/octet-stream")
    return None


def oracle_validate_http_request_head(
    raw_head: bytes,
    *,
    expected_host: str,
) -> dict[str, Any]:
    """Validate raw HTTP/1.1 request head (start line, closed grammar, Bearer auth, route, allowlist)."""
    if len(raw_head) > HEADER_BUFFER_BYTES or not raw_head.endswith(b"\r\n\r\n"):
        raise DistributedOracleError("resource_limit", "HTTP header exceeds bound or missing terminator")
    try:
        text = raw_head[:-4].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DistributedOracleError("invalid_request", "HTTP header is not UTF-8 ASCII") from exc
    lines = text.split("\r\n")
    start = lines[0]
    if len(start.encode("utf-8")) > START_LINE_BYTES or not start.isascii():
        raise DistributedOracleError("resource_limit", "HTTP start line exceeds bound")
    parts = start.split(" ")
    if len(parts) != 3 or parts[0] not in ("GET", "PUT", "POST") or not parts[1].startswith("/") or parts[2] != "HTTP/1.1":
        raise DistributedOracleError("invalid_request", "unsupported HTTP start line")
    method, path, _version = parts

    headers: dict[str, str] = {}
    auth_token: bytes | None = None
    serialized_headers = 2
    for line in lines[1:]:
        serialized_headers += len(line.encode("utf-8")) + 2
        if (len(headers) + (1 if auth_token is not None else 0)) >= MAX_HEADER_FIELDS or serialized_headers > HEADER_SECTION_BYTES:
            raise DistributedOracleError("resource_limit", "HTTP header section exceeds bound")
        if ":" not in line:
            raise DistributedOracleError("invalid_request", "malformed HTTP header")
        name, rest = line.split(":", 1)
        if not rest.startswith(" "):
            raise DistributedOracleError("invalid_request", "HTTP header requires single separator space")
        value = rest[1:]
        if (
            not name
            or len(name) > MAX_HEADER_NAME_BYTES
            or len(value) > MAX_HEADER_VALUE_BYTES
            or not all(ch.isascii() and (ch.isalnum() or ch == "-") for ch in name)
        ):
            raise DistributedOracleError("invalid_request", "HTTP header violates closed ASCII grammar")
        lower = name.lower()
        if lower == "authorization":
            if auth_token is not None:
                raise DistributedOracleError("invalid_request", "duplicate HTTP header")
            raw_val = value.encode("utf-8")
            if (
                len(raw_val) != 50
                or raw_val[:7] != b"Bearer "
                or not all(0x21 <= b <= 0x7E for b in raw_val[7:])
            ):
                raise DistributedOracleError(
                    "authentication_failed",
                    "Authorization violates closed printable ASCII Bearer grammar",
                )
            auth_token = raw_val[7:]
            continue
        if not all(0x21 <= ord(ch) <= 0x7E for ch in value):
            raise DistributedOracleError("invalid_request", "HTTP header violates closed ASCII grammar")
        if lower in headers:
            raise DistributedOracleError("invalid_request", "duplicate HTTP header")
        headers[lower] = value

    # Route match happens strictly before reading body bytes (Defect #5)
    route_spec = oracle_match_route(method, path)
    if route_spec is None:
        raise DistributedOracleError("not_found", f"unknown distributed route {method} {path}")
    route_name, max_body, allowed_headers, required_ct = route_spec

    present_keys = set(headers.keys()) | ({"authorization"} if auth_token is not None else set())
    if present_keys != set(allowed_headers):
        raise DistributedOracleError("invalid_request", "HTTP headers do not match closed endpoint roster")
    if headers.get("host") != expected_host:
        raise DistributedOracleError("invalid_request", "HTTP Host mismatch")
    if required_ct is not None and headers.get("content-type") != required_ct:
        raise DistributedOracleError("invalid_request", "unexpected Content-Type")
    cl_raw = headers.get("content-length", "")
    if not cl_raw.isdigit():
        raise DistributedOracleError("invalid_request", "invalid Content-Length")
    content_length = int(cl_raw)
    if content_length > max_body:
        raise DistributedOracleError("resource_limit", "Content-Length exceeds route bound")
    assert auth_token is not None
    return {
        "route": route_name,
        "method": method,
        "path": path,
        "content_length": content_length,
        "auth_sha256": hashlib.sha256(auth_token).hexdigest(),
        "headers": headers,
    }


def oracle_raw_tcp_http_request(
    host: str,
    port: int,
    payload: bytes,
    *,
    timeout: float = 5.0,
) -> tuple[int, dict[str, str], bytes]:
    """Send raw HTTP/1.1 bytes over a stdlib TCP socket and parse status, headers, and body."""
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.sendall(payload)
        chunks: list[bytes] = []
        while True:
            try:
                data = sock.recv(4096)
            except TimeoutError:
                break
            if not data:
                break
            chunks.append(data)
    raw = b"".join(chunks)
    sep = raw.find(b"\r\n\r\n")
    if sep < 0:
        raise AssertionError(f"server returned non-HTTP response: {raw!r}")
    head_lines = raw[:sep].decode("utf-8", errors="replace").split("\r\n")
    status_code = int(head_lines[0].split(" ", 2)[1])
    headers: dict[str, str] = {}
    for line in head_lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return (status_code, headers, raw[sep + 4 :])


def oracle_http_security_probe_matrix(
    host: str,
    port: int,
    *,
    valid_token: str,
    worker_declaration: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute live raw-TCP HTTP/1.1 security & registration probes against ``CoordinatorServerHandle``."""
    host_hdr = f"[{host}]:{port}" if ":" in host and not host.startswith("[") else f"{host}:{port}"

    # 1. Unknown POST route with 16 MiB Content-Length -> immediate 404 before body allocation
    s_404, h_404, b_404 = oracle_raw_tcp_http_request(
        host,
        port,
        (
            f"POST /v1/nonexistent HTTP/1.1\r\n"
            f"Authorization: Bearer {valid_token}\r\n"
            f"Content-Length: 16777216\r\n"
            f"Content-Type: application/json\r\n"
            f"Host: {host_hdr}\r\n\r\n"
        ).encode("ascii"),
    )
    assert s_404 == 404 and h_404.get("connection") == "close"
    assert json.loads(b_404)["code"] == "not_found"

    # 2. Control byte (0x7f DEL) inside Bearer token -> 401 authentication_failed
    bad_ctrl_req = (
        f"POST /v1/tasks/lease HTTP/1.1\r\nAuthorization: Bearer {'A' * 42}".encode("ascii")
        + b"\x7f"
        + f"\r\nContent-Length: 2\r\nContent-Type: application/json\r\nHost: {host_hdr}\r\n\r\n{{}}".encode(
            "ascii"
        )
    )
    s_ctrl, h_ctrl, b_ctrl = oracle_raw_tcp_http_request(host, port, bad_ctrl_req)
    assert s_ctrl == 401 and h_ctrl.get("connection") == "close"
    assert json.loads(b_ctrl)["code"] == "authentication_failed"

    # 3. Unknown valid-shape 43B Bearer token -> 401 authentication_failed
    unknown_token = "E" * 43
    assert unknown_token != valid_token
    s_unauth, h_unauth, b_unauth = oracle_raw_tcp_http_request(
        host,
        port,
        (
            f"POST /v1/tasks/lease HTTP/1.1\r\n"
            f"Authorization: Bearer {unknown_token}\r\n"
            f"Content-Length: 2\r\n"
            f"Content-Type: application/json\r\n"
            f"Host: {host_hdr}\r\n\r\n{{}}"
        ).encode("ascii"),
    )
    assert s_unauth == 401 and h_unauth.get("connection") == "close"
    assert json.loads(b_unauth)["code"] == "authentication_failed"

    # 4. Host header mismatch -> 400 invalid_request
    s_host, h_host, b_host = oracle_raw_tcp_http_request(
        host,
        port,
        (
            f"POST /v1/tasks/lease HTTP/1.1\r\n"
            f"Authorization: Bearer {valid_token}\r\n"
            f"Content-Length: 2\r\n"
            f"Content-Type: application/json\r\n"
            f"Host: evil.example:{port}\r\n\r\n{{}}"
        ).encode("ascii"),
    )
    assert s_host == 400 and h_host.get("connection") == "close"
    assert json.loads(b_host)["code"] == "invalid_request"

    # 5. Extra non-allowlisted header -> 400 invalid_request
    s_extra, h_extra, b_extra = oracle_raw_tcp_http_request(
        host,
        port,
        (
            f"POST /v1/tasks/lease HTTP/1.1\r\n"
            f"Authorization: Bearer {valid_token}\r\n"
            f"Content-Length: 2\r\n"
            f"Content-Type: application/json\r\n"
            f"Host: {host_hdr}\r\n"
            f"X-Injected: forbidden\r\n\r\n{{}}"
        ).encode("ascii"),
    )
    assert s_extra == 400 and h_extra.get("connection") == "close"
    assert json.loads(b_extra)["code"] == "invalid_request"

    results: dict[str, Any] = {
        "unknown_post_16mib_status": s_404,
        "bearer_control_byte_status": s_ctrl,
        "unknown_bearer_status": s_unauth,
        "host_mismatch_status": s_host,
        "extra_header_status": s_extra,
    }

    if worker_declaration is not None:
        reg_body = oracle_canonical_json_bytes(worker_declaration)
        s_reg, h_reg, b_reg = oracle_raw_tcp_http_request(
            host,
            port,
            (
                f"POST /v1/workers/register HTTP/1.1\r\n"
                f"Authorization: Bearer {valid_token}\r\n"
                f"Content-Length: {len(reg_body)}\r\n"
                f"Content-Type: application/json\r\n"
                f"Host: {host_hdr}\r\n\r\n"
            ).encode("ascii")
            + reg_body,
        )
        assert s_reg == 200 and h_reg.get("connection") == "close", (
            f"expected 200 register, got {s_reg} body={b_reg!r}"
        )
        results["register_status"] = s_reg
        results["registered_session"] = json.loads(b_reg.decode("utf-8"))

    return results


# ---------------------------------------------------------------------------
# Families 3 & 4: Fencing, Lease/Drain FSM, FinalHoldout & Wave Lifecycle Oracle
# ---------------------------------------------------------------------------


@dataclass
class OracleTaskRecord:
    task_id: str
    wave_id: str
    ordinal: int
    envelope: dict[str, Any]
    state: str = "ready"
    worker_session_id: str | None = None
    fencing_epoch: int = 0
    checkpoint: dict[str, Any] | None = None
    checkpoint_request: dict[str, Any] | None = None
    result_receipt: dict[str, Any] | None = None
    result_request: dict[str, Any] | None = None
    terminal_error: str | None = None


@dataclass
class OracleWaveRecord:
    wave_id: str
    spec_id: str
    sequence: int
    research_namespace: str
    fold_count: int
    state: str = "draft"
    coordinator_generation: int = 1
    discovery_task_ids: list[str] = field(default_factory=list)
    completed_count: int = 0
    directed_candidates: list[str] = field(default_factory=list)
    admission_state: str | None = None
    warehouse_batch_id: str | None = None
    report_fingerprint: str | None = None
    terminal_error: str | None = None


@dataclass
class OracleWorkerSession:
    worker_id: str
    node_name: str
    session_id: str
    coordinator_generation: int
    state: str
    max_concurrent_tasks: int


class OracleCoordinatorStateMachine:
    """Independent reference implementation of ADR-021 Families 3 & 4."""

    def __init__(
        self,
        *,
        authority_id: str,
        policy: Mapping[str, Any],
        credential_roster: Sequence[tuple[str, str]],
    ) -> None:
        if not oracle_is_valid_sha256_hex(authority_id):
            raise DistributedOracleError("invalid_request", "authority_id must be sha256 hex")
        self.authority_id = authority_id
        self.policy = dict(policy)
        self.credential_roster: list[tuple[str, bytes]] = [
            (node, bytes.fromhex(hex_digest)) for node, hex_digest in credential_roster
        ]
        self.coordinator_generation: int = 1
        self.next_wave_sequence: int = 1
        self.last_monotonic_tick: int = 0
        self.monotonic_deadlines: dict[str, int] = {}
        self.sessions: dict[str, OracleWorkerSession] = {}
        self.session_ordinals: dict[str, int] = {}
        self.drain_receipts: dict[str, dict[str, Any]] = {}
        self.waves: dict[str, OracleWaveRecord] = {}
        self.spec_to_wave: dict[str, str] = {}
        self.tasks: dict[str, OracleTaskRecord] = {}
        self.snapshot_members: dict[str, dict[str, tuple[str, int | None]]] = {}
        self.audit_events: list[dict[str, Any]] = []
        self._next_event_id: int = 0
        self._append_audit("AuthorityOpened")

    def _append_audit(
        self,
        kind: str,
        *,
        wave_id: str | None = None,
        worker_id: str | None = None,
        session_id: str | None = None,
        task_id: str | None = None,
        fencing_epoch: int | None = None,
        owner_ids: Sequence[str] = (),
        error: str | None = None,
    ) -> None:
        payload = oracle_make_coordination_audit_payload(
            kind=kind,
            authority_id=self.authority_id,
            coordinator_generation=self.coordinator_generation,
            wave_id=wave_id,
            worker_id=worker_id,
            session_id=session_id,
            task_id=task_id,
            fencing_epoch=fencing_epoch,
            owner_ids=sorted(set(owner_ids)),
            error=error,
        )
        prev = None if self._next_event_id == 0 else self._next_event_id - 1
        ev = oracle_make_signed_audit_event(
            event_id=self._next_event_id,
            prev=prev,
            payload_obj=payload,
            at=1_000 + self._next_event_id,
        )
        self.audit_events.append(ev)
        self._next_event_id += 1

    def advance_clock(self, now_micros: int) -> int:
        """Enforce monotonic clock progression (fail closed: ``integrity`` on backward jump)."""
        if now_micros < 0 or now_micros < self.last_monotonic_tick:
            raise DistributedOracleError("integrity", "monotonic clock moved backwards")
        self.last_monotonic_tick = now_micros
        return now_micros

    def reopen(self) -> int:
        """Increment ``coordinator_generation``, release active leases (preserving fence & checkpoint), mark sessions offline."""
        self.coordinator_generation += 1
        released_by_worker: dict[str, int] = {}
        session_to_worker = {s.session_id: wid for wid, s in self.sessions.items()}
        for task in self.tasks.values():
            if task.state in ("leased", "checkpointed"):
                if task.worker_session_id and task.worker_session_id in session_to_worker:
                    wid = session_to_worker[task.worker_session_id]
                    released_by_worker[wid] = released_by_worker.get(wid, 0) + 1
                task.state = "ready"
                task.worker_session_id = None
        for wid, sess in self.sessions.items():
            if sess.state != "offline":
                sess.state = "offline"
                self.drain_receipts[wid] = {
                    "format_version": FORMAT_VERSION,
                    "worker_id": wid,
                    "session_id": sess.session_id,
                    "state": "offline",
                    "active_task_count": 0,
                    "released_task_count": released_by_worker.get(wid, 0),
                }
        self.monotonic_deadlines.clear()
        self.last_monotonic_tick = 0
        self._append_audit("AuthorityOpened")
        return self.coordinator_generation

    def register_worker(
        self,
        *,
        bearer_token: bytes,
        declaration: Mapping[str, Any],
    ) -> OracleWorkerSession:
        """Authenticate via full-roster constant-time check, admit policy, supersede prior session if any."""
        if not oracle_is_valid_base64url_credential_43(bearer_token):
            raise DistributedOracleError("authentication_failed", "invalid 43B base64url credential")
        cred_digest = hashlib.sha256(bearer_token).digest()
        node_name, _scanned = oracle_authenticate_credential_roster(
            self.credential_roster, cred_digest
        )
        if node_name is None or node_name != declaration.get("node_name"):
            raise DistributedOracleError("authentication_failed", "worker credential not admitted")
        if not oracle_worker_policy_admits(self.policy, declaration):
            raise DistributedOracleError("unsupported_capability", "worker build/platform rejected")

        worker_id = oracle_derive_worker_id(node_name, cred_digest.hex())
        if worker_id not in self.sessions and len(self.sessions) >= MAX_AUTHORITY_WORKERS:
            raise DistributedOracleError("resource_limit", "authority worker limit exceeded")

        previous = self.sessions.get(worker_id)
        if previous is not None:
            released: list[str] = []
            for task in self.tasks.values():
                if task.worker_session_id == previous.session_id and task.state in (
                    "leased",
                    "checkpointed",
                ):
                    task.state = "ready"
                    task.worker_session_id = None
                    self.monotonic_deadlines.pop(task.task_id, None)
                    released.append(task.task_id)
            self.drain_receipts[worker_id] = {
                "format_version": FORMAT_VERSION,
                "worker_id": worker_id,
                "session_id": previous.session_id,
                "state": "offline",
                "active_task_count": 0,
                "released_task_count": len(released),
            }
            self._append_audit(
                "WorkerOffline",
                worker_id=worker_id,
                session_id=previous.session_id,
                owner_ids=released,
            )

        ordinal = self.session_ordinals.get(worker_id, 0) + 1
        self.session_ordinals[worker_id] = ordinal
        session_id = oracle_derive_worker_session_id(
            worker_id, self.coordinator_generation, ordinal
        )
        session = OracleWorkerSession(
            worker_id=worker_id,
            node_name=node_name,
            session_id=session_id,
            coordinator_generation=self.coordinator_generation,
            state="active",
            max_concurrent_tasks=int(declaration["max_concurrent_tasks"]),
        )
        self.sessions[worker_id] = session
        self._append_audit(
            "WorkerRegistered",
            worker_id=worker_id,
            session_id=session_id,
            owner_ids=[declaration["build"]["binary_sha256"]],
        )
        return session

    def register_synthetic_snapshot(
        self,
        snapshot_id: str,
        fold_count: int,
    ) -> dict[str, tuple[str, int | None]]:
        """Register synthetic ``2F + 1`` snapshot blobs (``Train``/``Validation`` per fold + ``FinalHoldout``)."""
        members: dict[str, tuple[str, int | None]] = {}
        for k in range(fold_count):
            t_sha = hashlib.sha256(f"{snapshot_id}:train:{k}".encode()).hexdigest()
            v_sha = hashlib.sha256(f"{snapshot_id}:val:{k}".encode()).hexdigest()
            members[t_sha] = ("train", k)
            members[v_sha] = ("validation", k)
        h_sha = hashlib.sha256(f"{snapshot_id}:final_holdout".encode()).hexdigest()
        members[h_sha] = ("final_holdout", None)
        self.snapshot_members[snapshot_id] = members
        return members

    def create_wave(
        self,
        *,
        spec_id: str,
        research_namespace: str,
        fold_count: int,
    ) -> OracleWaveRecord:
        """Transition ``None -> draft`` (idempotent on existing ``spec_id``)."""
        if spec_id in self.spec_to_wave:
            return self.waves[self.spec_to_wave[spec_id]]
        seq = self.next_wave_sequence
        self.next_wave_sequence += 1
        wave_id = oracle_derive_mining_wave_id(research_namespace, seq, spec_id)
        wave = OracleWaveRecord(
            wave_id=wave_id,
            spec_id=spec_id,
            sequence=seq,
            research_namespace=research_namespace,
            fold_count=fold_count,
            state="draft",
            coordinator_generation=self.coordinator_generation,
        )
        self.waves[wave_id] = wave
        self.spec_to_wave[spec_id] = wave_id
        self._append_audit("WaveTransition", wave_id=wave_id, owner_ids=[spec_id])
        return wave

    def start_discovery(self, wave_id: str, snapshot_id: str) -> OracleWaveRecord:
        """Transition ``draft -> discovering`` (idempotent), sealing fold-scoped ``permitted_date_images``."""
        wave = self.waves.get(wave_id)
        if wave is None:
            raise DistributedOracleError("not_found", "unknown wave")
        if wave.state == "discovering":
            return wave
        if wave.state != "draft":
            raise DistributedOracleError("conflict", f"wave cannot start discovery from {wave.state}")
        if snapshot_id not in self.snapshot_members:
            raise DistributedOracleError("not_found", "unknown snapshot")

        manifest_sha = hashlib.sha256(f"manifest:{snapshot_id}".encode()).hexdigest()
        for k in range(wave.fold_count):
            payload_sha = hashlib.sha256(f"payload:{wave_id}:{k}".encode()).hexdigest()
            owners = [{"kind": "data_snapshot", "owner_id": snapshot_id, "owner_sha256": manifest_sha}]
            task_id = oracle_derive_research_task_id(wave_id, k, owners)
            envelope: dict[str, Any] = {
                "format_version": FORMAT_VERSION,
                "task_id": task_id,
                "wave_id": wave_id,
                "kind": "discovery_fold",
                "ordinal": k,
                "data_snapshot_id": snapshot_id,
                "data_manifest_sha256": manifest_sha,
                "permitted_date_images": [("train", k), ("validation", k)],
                "payload_sha256": payload_sha,
                "fingerprint": "",
            }
            envelope["fingerprint"] = oracle_derive_task_envelope_fingerprint(envelope)
            self.tasks[task_id] = OracleTaskRecord(
                task_id=task_id,
                wave_id=wave_id,
                ordinal=k,
                envelope=envelope,
            )
            wave.discovery_task_ids.append(task_id)

        wave.state = "discovering"
        self._append_audit("WaveTransition", wave_id=wave_id, owner_ids=[wave.spec_id])
        return wave

    def _find_session_by_id(self, session_id: str) -> OracleWorkerSession | None:
        for sess in self.sessions.values():
            if sess.session_id == session_id:
                return sess
        return None

    def _expire_overdue_leases(self, now_micros: int) -> list[str]:
        expired: list[str] = []
        for task_id in sorted(self.tasks.keys()):
            task = self.tasks[task_id]
            deadline = self.monotonic_deadlines.get(task_id)
            if (
                task.state in ("leased", "checkpointed")
                and deadline is not None
                and now_micros >= deadline
            ):
                prev_session = task.worker_session_id
                task.state = "ready"
                task.worker_session_id = None
                self.monotonic_deadlines.pop(task_id, None)
                expired.append(task_id)
                self._append_audit(
                    "LeaseExpired",
                    wave_id=task.wave_id,
                    session_id=prev_session,
                    task_id=task_id,
                    fencing_epoch=task.fencing_epoch,
                    error="lease_expired",
                )
        return expired

    def lease_tasks(
        self,
        *,
        session_id: str,
        maximum: int,
        now_micros: int,
    ) -> dict[str, Any]:
        """Sweep expired leases, enforce drain transition, and grant up to ``maximum`` leases."""
        now = self.advance_clock(now_micros)
        self._expire_overdue_leases(now)
        sess = self._find_session_by_id(session_id)
        if sess is None or sess.coordinator_generation != self.coordinator_generation:
            raise DistributedOracleError("stale_session", "unknown or stale worker session")

        active_count = sum(
            1
            for t in self.tasks.values()
            if t.worker_session_id == session_id and t.state in ("leased", "checkpointed")
        )
        if sess.state == "offline":
            return {
                "directive": "drain",
                "leases": [],
                "drain_receipt": self.drain_receipts.get(sess.worker_id),
            }
        if sess.state == "draining":
            if active_count == 0:
                sess.state = "offline"
                receipt = {
                    "format_version": FORMAT_VERSION,
                    "worker_id": sess.worker_id,
                    "session_id": sess.session_id,
                    "state": "offline",
                    "active_task_count": 0,
                    "released_task_count": 0,
                }
                self.drain_receipts[sess.worker_id] = receipt
                self._append_audit(
                    "WorkerOffline",
                    worker_id=sess.worker_id,
                    session_id=sess.session_id,
                )
                return {"directive": "drain", "leases": [], "drain_receipt": receipt}
            return {"directive": "drain", "leases": [], "drain_receipt": None}

        capacity = max(0, min(maximum, sess.max_concurrent_tasks - active_count))
        leases: list[dict[str, Any]] = []
        for task_id in sorted(self.tasks.keys()):
            if len(leases) >= capacity:
                break
            task = self.tasks[task_id]
            wave = self.waves[task.wave_id]
            if task.state != "ready" or wave.state != "discovering":
                continue
            task.fencing_epoch += 1
            task.state = "leased"
            task.worker_session_id = session_id
            self.monotonic_deadlines[task_id] = now + LEASE_TTL_MICROS
            audit_kind = "LeaseGranted" if task.fencing_epoch == 1 else "LeaseReassigned"
            self._append_audit(
                audit_kind,
                wave_id=task.wave_id,
                worker_id=sess.worker_id,
                session_id=session_id,
                task_id=task_id,
                fencing_epoch=task.fencing_epoch,
            )
            leases.append(
                {
                    "format_version": FORMAT_VERSION,
                    "envelope": copy.deepcopy(task.envelope),
                    "worker_session_id": session_id,
                    "fencing_epoch": task.fencing_epoch,
                    "coordinator_generation": self.coordinator_generation,
                    "lease_ttl_micros": LEASE_TTL_MICROS,
                    "renew_after_micros": RENEW_AFTER_MICROS,
                }
            )
        return {"directive": "continue", "leases": leases, "drain_receipt": None}

    def validate_live_lease(
        self,
        lease: Mapping[str, Any],
        *,
        now_micros: int,
    ) -> tuple[OracleTaskRecord, OracleWorkerSession]:
        """Strict 7-level fencing error precedence matching ``coordinator/sessions::validate_live_lease``.

        Precedence order:
        1. ``integrity`` (format_version / fixed timing / envelope mismatch)
        2. ``stale_generation``
        3. ``stale_session`` (session registry)
        4. ``not_found`` (task missing)
        5. ``stale_session`` (task owner mismatch — strictly before ``stale_fence``)
        6. ``stale_fence``
        7. ``conflict`` (task state not in ``{leased, checkpointed}``)
        8. ``lease_expired`` (missing deadline or ``now >= deadline``)
        """
        task_id = lease["envelope"]["task_id"]
        committed_task = self.tasks.get(task_id)
        if (
            lease.get("format_version") != FORMAT_VERSION
            or lease.get("lease_ttl_micros") != LEASE_TTL_MICROS
            or lease.get("renew_after_micros") != RENEW_AFTER_MICROS
            or (committed_task is not None and committed_task.envelope != lease["envelope"])
        ):
            raise DistributedOracleError("integrity", "lease format, timing, or envelope mismatch")
        if lease.get("coordinator_generation") != self.coordinator_generation:
            raise DistributedOracleError("stale_generation", "lease coordinator generation is stale")
        sess = self._find_session_by_id(lease["worker_session_id"])
        if sess is None or sess.state == "offline":
            raise DistributedOracleError("stale_session", "worker session is missing or offline")
        if committed_task is None:
            raise DistributedOracleError("not_found", "research task not found")
        if committed_task.worker_session_id != lease["worker_session_id"]:
            raise DistributedOracleError("stale_session", "task is not owned by worker session")
        if committed_task.fencing_epoch != lease["fencing_epoch"]:
            raise DistributedOracleError("stale_fence", "lease fencing epoch is stale")
        if committed_task.state not in ("leased", "checkpointed"):
            raise DistributedOracleError("conflict", f"task state {committed_task.state} is not live")
        now = self.advance_clock(now_micros)
        deadline = self.monotonic_deadlines.get(task_id)
        if deadline is None or now >= deadline:
            raise DistributedOracleError("lease_expired", "task lease deadline expired")
        return (committed_task, sess)

    def validate_blob_download(
        self,
        *,
        task_id: str,
        digest: str,
        coordinator_generation: int,
        worker_session_id: str,
        fencing_epoch: int,
        task_fingerprint: str,
        now_micros: int,
        format_version: int = FORMAT_VERSION,
    ) -> str:
        """Enforce companion blob auth precedence & physical ``FinalHoldout`` / cross-fold ``scope_mismatch``."""
        if format_version != FORMAT_VERSION or coordinator_generation != self.coordinator_generation:
            raise DistributedOracleError("stale_generation", "stale blob authorization generation")
        task = self.tasks.get(task_id)
        if task is None:
            raise DistributedOracleError("not_found", "blob task not found")
        if (
            task.envelope["fingerprint"] != task_fingerprint
            or task.worker_session_id != worker_session_id
            or task.fencing_epoch != fencing_epoch
            or task.state not in ("leased", "checkpointed")
        ):
            raise DistributedOracleError("stale_fence", "blob fence mismatch")
        now = self.advance_clock(now_micros)
        deadline = self.monotonic_deadlines.get(task_id)
        if deadline is None or now >= deadline:
            raise DistributedOracleError("lease_expired", "blob authorization lease expired")

        if digest in (task.envelope["data_manifest_sha256"], task.envelope["payload_sha256"]):
            return "allowed_control_blob"
        snap_members = self.snapshot_members.get(task.envelope["data_snapshot_id"], {})
        image = snap_members.get(digest)
        if image is None or image not in task.envelope["permitted_date_images"]:
            raise DistributedOracleError(
                "scope_mismatch",
                "blob digest outside task permitted_date_images (FinalHoldout / cross-fold blocked)",
            )
        return "allowed_data_member"

    def renew_task(self, lease: Mapping[str, Any], *, now_micros: int) -> dict[str, Any]:
        """Extend deadline by ``+300s`` iff ``active``; do NOT extend when ``draining``."""
        task, sess = self.validate_live_lease(lease, now_micros=now_micros)
        if sess.state == "active":
            self.monotonic_deadlines[task.task_id] = self.last_monotonic_tick + LEASE_TTL_MICROS
            directive = "continue"
        else:
            directive = "drain"
        self._append_audit(
            "LeaseRenewed",
            wave_id=task.wave_id,
            worker_id=sess.worker_id,
            session_id=sess.session_id,
            task_id=task.task_id,
            fencing_epoch=task.fencing_epoch,
        )
        return {"directive": directive, "deadline": self.monotonic_deadlines[task.task_id]}

    def drain_worker(self, worker_id: str) -> dict[str, Any]:
        """Transition ``active -> draining`` (if tasks active) or directly to ``offline``."""
        sess = self.sessions.get(worker_id)
        if sess is None:
            raise DistributedOracleError("not_found", "worker not found")
        active_count = sum(
            1
            for t in self.tasks.values()
            if t.worker_session_id == sess.session_id and t.state in ("leased", "checkpointed")
        )
        if sess.state == "offline" or active_count == 0:
            sess.state = "offline"
            receipt = {
                "format_version": FORMAT_VERSION,
                "worker_id": worker_id,
                "session_id": sess.session_id,
                "state": "offline",
                "active_task_count": 0,
                "released_task_count": 0,
            }
            self.drain_receipts[worker_id] = receipt
            self._append_audit("WorkerOffline", worker_id=worker_id, session_id=sess.session_id)
            return receipt
        sess.state = "draining"
        self._append_audit("WorkerDraining", worker_id=worker_id, session_id=sess.session_id)
        return {
            "format_version": FORMAT_VERSION,
            "worker_id": worker_id,
            "session_id": sess.session_id,
            "state": "draining",
            "active_task_count": active_count,
            "released_task_count": 0,
        }

    def checkpoint_task(
        self,
        lease: Mapping[str, Any],
        *,
        sequence: int,
        payload_sha256: str,
        now_micros: int,
    ) -> dict[str, Any]:
        """Enforce checkpoint exact-payload idempotency vs. strictly increasing monotonicity."""
        task, sess = self.validate_live_lease(lease, now_micros=now_micros)
        req = {
            "task_id": task.task_id,
            "sequence": sequence,
            "task_fingerprint": task.envelope["fingerprint"],
            "payload_sha256": payload_sha256,
        }
        if task.checkpoint is not None:
            existing = task.checkpoint
            if (
                existing["sequence"] == sequence
                and existing["payload_sha256"] == payload_sha256
                and task.checkpoint_request == req
            ):
                return existing
            if sequence <= existing["sequence"]:
                raise DistributedOracleError("conflict", "checkpoint sequence is not strictly increasing")

        ckpt_id = oracle_derive_checkpoint_id(
            task_id=task.task_id,
            sequence=sequence,
            task_fingerprint=task.envelope["fingerprint"],
            payload_sha256=payload_sha256,
            worker_session_id=sess.session_id,
            fencing_epoch=task.fencing_epoch,
        )
        receipt = {
            "format_version": FORMAT_VERSION,
            "checkpoint_id": ckpt_id,
            "task_id": task.task_id,
            "worker_session_id": sess.session_id,
            "fencing_epoch": task.fencing_epoch,
            "sequence": sequence,
            "payload_sha256": payload_sha256,
        }
        task.state = "checkpointed"
        task.checkpoint = receipt
        task.checkpoint_request = req
        self._append_audit(
            "CheckpointCommitted",
            wave_id=task.wave_id,
            worker_id=sess.worker_id,
            session_id=sess.session_id,
            task_id=task.task_id,
            fencing_epoch=task.fencing_epoch,
            owner_ids=[payload_sha256],
        )
        return receipt

    def commit_task(
        self,
        lease: Mapping[str, Any],
        *,
        semantic_owner_id: str,
        semantic_owner_sha256: str,
        payload_valid: bool = True,
        now_micros: int,
        inject_audit_failure: bool = False,
    ) -> dict[str, Any]:
        """Handle first commit, idempotent ``ResultReplay``, ``nondeterministic_result`` & ``invalid_result`` aborts, and CoW rollback."""
        # Post-commit path precedes validate_live_lease (deadline removed after ResultCommitted)
        if lease.get("coordinator_generation") != self.coordinator_generation:
            raise DistributedOracleError("stale_generation", "commit generation is stale")
        task_id = lease["envelope"]["task_id"]
        task = self.tasks.get(task_id)
        if task is None:
            raise DistributedOracleError("not_found", "commit task not found")
        if (
            lease.get("format_version") != FORMAT_VERSION
            or lease.get("lease_ttl_micros") != LEASE_TTL_MICROS
            or lease.get("renew_after_micros") != RENEW_AFTER_MICROS
            or task.envelope != lease["envelope"]
        ):
            raise DistributedOracleError("integrity", "commit lease integrity failure")

        req = {
            "task_id": task_id,
            "semantic_owner_id": semantic_owner_id,
            "semantic_owner_sha256": semantic_owner_sha256,
        }
        if task.state == "result_committed":
            if task.result_receipt is None:
                raise DistributedOracleError("integrity", "missing committed receipt")
            if task.result_receipt["worker_session_id"] != lease["worker_session_id"]:
                raise DistributedOracleError("stale_session", "post-commit session mismatch")
            if task.result_receipt["fencing_epoch"] != lease["fencing_epoch"]:
                raise DistributedOracleError("stale_fence", "post-commit fence mismatch")
            if task.result_request == req:
                self._append_audit(
                    "ResultReplay",
                    wave_id=task.wave_id,
                    session_id=lease["worker_session_id"],
                    task_id=task_id,
                    fencing_epoch=task.fencing_epoch,
                    owner_ids=[semantic_owner_sha256],
                )
                return task.result_receipt
            # Differing result on already-committed task -> NondeterministicResult aborts wave!
            wave = self.waves[task.wave_id]
            task.state = "nondeterministic"
            task.terminal_error = "nondeterministic_result"
            wave.state = "aborted"
            wave.terminal_error = "nondeterministic_result"
            self.monotonic_deadlines.pop(task_id, None)
            self._append_audit(
                "ResultNondeterministic",
                wave_id=task.wave_id,
                session_id=lease["worker_session_id"],
                task_id=task_id,
                fencing_epoch=task.fencing_epoch,
                owner_ids=[semantic_owner_sha256],
                error="nondeterministic_result",
            )
            raise DistributedOracleError(
                "nondeterministic_result", "conflicting replay result aborted wave"
            )

        # Live commit path
        task, sess = self.validate_live_lease(lease, now_micros=now_micros)
        wave = self.waves[task.wave_id]
        if not payload_valid:
            task.state = "invalid_result"
            task.terminal_error = "invalid_result"
            wave.state = "aborted"
            wave.terminal_error = "invalid_result"
            self.monotonic_deadlines.pop(task_id, None)
            self._append_audit(
                "ResultInvalid",
                wave_id=task.wave_id,
                worker_id=sess.worker_id,
                session_id=sess.session_id,
                task_id=task_id,
                fencing_epoch=task.fencing_epoch,
                error="invalid_result",
            )
            raise DistributedOracleError("invalid_result", "invalid first-commit result aborted wave")

        # Copy-on-write audit barrier simulation (Defect #8)
        if inject_audit_failure:
            raise DistributedOracleError(
                "internal", "injected audit append failure rolled back journal cleanly"
            )

        receipt_id = oracle_derive_result_receipt_id(
            task_id=task_id,
            task_fingerprint=task.envelope["fingerprint"],
            semantic_owner_id=semantic_owner_id,
            semantic_owner_sha256=semantic_owner_sha256,
            worker_session_id=sess.session_id,
            fencing_epoch=task.fencing_epoch,
        )
        receipt = {
            "format_version": FORMAT_VERSION,
            "receipt_id": receipt_id,
            "task_id": task_id,
            "worker_session_id": sess.session_id,
            "fencing_epoch": task.fencing_epoch,
            "semantic_owner_id": semantic_owner_id,
            "semantic_owner_sha256": semantic_owner_sha256,
        }
        task.state = "result_committed"
        task.result_receipt = receipt
        task.result_request = req
        wave.completed_count += 1
        self.monotonic_deadlines.pop(task_id, None)
        self._append_audit(
            "ResultCommitted",
            wave_id=task.wave_id,
            worker_id=sess.worker_id,
            session_id=sess.session_id,
            task_id=task_id,
            fencing_epoch=task.fencing_epoch,
            owner_ids=[semantic_owner_sha256],
        )
        return receipt

    def close_discovery(self, wave_id: str, candidates: Sequence[str]) -> OracleWaveRecord:
        """Transition ``discovering -> discovery_closed`` (idempotent)."""
        wave = self.waves.get(wave_id)
        if wave is None:
            raise DistributedOracleError("not_found", "unknown wave")
        if wave.state == "discovery_closed":
            return wave
        if wave.state != "discovering":
            raise DistributedOracleError("conflict", f"cannot close discovery from {wave.state}")
        if wave.completed_count != wave.fold_count or any(
            self.tasks[tid].state != "result_committed" for tid in wave.discovery_task_ids
        ):
            raise DistributedOracleError("conflict", "not all discovery tasks are result_committed")
        if not candidates:
            raise DistributedOracleError("invalid_result", "no recommended expressions resolved")
        wave.directed_candidates = list(candidates)
        wave.state = "discovery_closed"
        self._append_audit("WaveTransition", wave_id=wave_id, owner_ids=[wave.spec_id])
        return wave

    def admit_wave(
        self,
        wave_id: str,
        *,
        warehouse_batch_id: str,
        report_obj: Any,
    ) -> OracleWaveRecord:
        """Transition ``discovery_closed -> admitting (prepared->submitted->committed) -> published``."""
        wave = self.waves.get(wave_id)
        if wave is None:
            raise DistributedOracleError("not_found", "unknown wave")
        report_fp = oracle_derive_factor_report_fingerprint(report_obj)
        if wave.state == "published":
            if (
                wave.admission_state != "committed"
                or wave.warehouse_batch_id != warehouse_batch_id
                or wave.report_fingerprint != report_fp
            ):
                raise DistributedOracleError("integrity", "published wave report mismatch")
            return wave
        if wave.state not in ("discovery_closed", "admitting"):
            raise DistributedOracleError("conflict", f"cannot admit wave from {wave.state}")
        wave.state = "admitting"
        wave.admission_state = "prepared"
        wave.admission_state = "submitted"
        wave.admission_state = "committed"
        wave.warehouse_batch_id = warehouse_batch_id
        wave.report_fingerprint = report_fp
        wave.state = "published"
        self._append_audit(
            "AdmissionCommitted",
            wave_id=wave_id,
            owner_ids=[warehouse_batch_id, report_fp],
        )
        return wave

    def stop_coordinator(self) -> None:
        """Fail closed with ``conflict`` unless all waves are terminal and all workers are ``offline``."""
        if any(w.state not in ("published", "aborted") for w in self.waves.values()):
            raise DistributedOracleError("conflict", "non-terminal mining wave remains active")
        if any(s.state != "offline" for s in self.sessions.values()):
            raise DistributedOracleError("conflict", "online or draining worker remains active")


# ---------------------------------------------------------------------------
# Family 5: Coordination Audit Schema & Fail-Closed Deterministic Replay Verifier
# ---------------------------------------------------------------------------


def oracle_make_coordination_audit_payload(
    *,
    kind: str,
    authority_id: str,
    coordinator_generation: int,
    wave_id: str | None = None,
    worker_id: str | None = None,
    session_id: str | None = None,
    task_id: str | None = None,
    fencing_epoch: int | None = None,
    owner_ids: Sequence[str] = (),
    error: str | None = None,
    format_version: int = FORMAT_VERSION,
) -> dict[str, Any]:
    """Construct a ``ResearchCoordinationAudit`` dict in exact Rust struct declaration field order."""
    return {
        "format_version": format_version,
        "kind": kind,
        "authority_id": authority_id,
        "coordinator_generation": coordinator_generation,
        "wave_id": wave_id,
        "worker_id": worker_id,
        "session_id": session_id,
        "task_id": task_id,
        "fencing_epoch": fencing_epoch,
        "owner_ids": list(owner_ids),
        "error": error,
    }


def oracle_make_signed_audit_event(
    *,
    event_id: int,
    prev: int | None,
    payload_obj: Mapping[str, Any] | None = None,
    payload_json_override: str | None = None,
    kind: str = "ResearchCoordination",
    schema: str = RESEARCH_COORDINATION_AUDIT_SCHEMA,
    actor: str = "distributed-coordinator",
    at: int = 1_000,
    signature: int | None = None,
    other_payload: str | None = None,
) -> dict[str, Any]:
    """Construct a synthetic ``SignedAuditEvent`` mapping compatible with ``alfars.replay_coordination_audit``."""
    if other_payload is not None:
        payload: dict[str, Any] = {"Other": other_payload}
    else:
        if payload_json_override is not None:
            raw_json = payload_json_override
        else:
            assert payload_obj is not None
            raw_json = oracle_canonical_json_bytes(payload_obj).decode("utf-8")
        payload = {
            "Structured": {
                "schema": schema,
                "payload_json": raw_json,
            }
        }
    return {
        "event_id": event_id,
        "kind": kind,
        "at": at,
        "actor": actor,
        "payload": payload,
        "signature": event_id if signature is None else signature,
        "prev": prev,
    }


def _check_audit_kind_shape(payload: Mapping[str, Any]) -> bool:
    kind = payload["kind"]
    if kind in ("AuthorityOpened", "AuthorityRejected"):
        return (
            payload["wave_id"] is None
            and payload["worker_id"] is None
            and payload["session_id"] is None
            and payload["task_id"] is None
            and payload["fencing_epoch"] is None
        )
    if kind in ("WaveTransition", "AdmissionCommitted"):
        return payload["wave_id"] is not None
    if kind in ("WorkerRegistered", "WorkerDraining", "WorkerOffline"):
        return payload["worker_id"] is not None and payload["session_id"] is not None
    if kind in (
        "LeaseGranted",
        "LeaseRenewed",
        "LeaseExpired",
        "LeaseReassigned",
        "CheckpointCommitted",
        "ResultCommitted",
        "ResultReplay",
        "ResultNondeterministic",
        "ResultInvalid",
    ):
        return (
            payload["session_id"] is not None
            and payload["task_id"] is not None
            and payload["fencing_epoch"] is not None
        )
    return False


def _strict_no_dup_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise CoordinationAuditReplayError(f"duplicate JSON key: {k!r}")
        out[k] = v
    return out


def oracle_replay_research_coordination(
    events: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Independent fail-closed verifier matching ``coordination_audit::replay_research_coordination``."""
    prior_event: int | None = None
    seen_event_ids: set[int] = set()
    seen_transitions: set[tuple[Any, ...]] = set()
    authority: str | None = None
    generation: int = 0
    replayed: list[dict[str, Any]] = []

    for event in events:
        ev_id = event["event_id"]
        if isinstance(ev_id, bool) or not isinstance(ev_id, int) or ev_id < 0:
            raise CoordinationAuditReplayError("invalid event_id")
        if event.get("prev") != prior_event or ev_id in seen_event_ids:
            raise CoordinationAuditReplayError("broken prev linkage or duplicate event_id")
        seen_event_ids.add(ev_id)
        prior_event = ev_id

        kind = event.get("kind")
        payload = event.get("payload")
        is_structured = isinstance(payload, Mapping) and set(payload.keys()) == {"Structured"}
        structured = payload["Structured"] if is_structured else None
        schema = structured.get("schema") if isinstance(structured, Mapping) else None

        if kind == "ResearchCoordination":
            if not is_structured or schema != RESEARCH_COORDINATION_AUDIT_SCHEMA:
                raise CoordinationAuditReplayError("ResearchCoordination requires exact structured schema")
            payload_json = structured.get("payload_json")
            if not isinstance(payload_json, str):
                raise CoordinationAuditReplayError("payload_json must be str")
            raw_bytes = payload_json.encode("utf-8")
            if len(raw_bytes) > MAX_RESEARCH_AUDIT_BYTES:
                raise CoordinationAuditReplayError("payload_json exceeds 1 MiB cap")
            try:
                parsed = json.loads(payload_json, object_pairs_hook=_strict_no_dup_object_pairs)
            except (json.JSONDecodeError, ValueError) as exc:
                raise CoordinationAuditReplayError("malformed payload_json") from exc
            if not isinstance(parsed, dict) or tuple(parsed.keys()) != _RESEARCH_AUDIT_FIELD_ORDER:
                raise CoordinationAuditReplayError("field set or canonical field order violation")

            # Strict field type & domain validation
            fv = parsed["format_version"]
            akind = parsed["kind"]
            auth_id = parsed["authority_id"]
            cgen = parsed["coordinator_generation"]
            wave_id = parsed["wave_id"]
            worker_id = parsed["worker_id"]
            session_id = parsed["session_id"]
            task_id = parsed["task_id"]
            fence = parsed["fencing_epoch"]
            owner_ids = parsed["owner_ids"]
            err = parsed["error"]

            if isinstance(fv, bool) or fv != 1:
                raise CoordinationAuditReplayError("format_version must be 1")
            if akind not in RESEARCH_COORDINATION_AUDIT_KINDS:
                raise CoordinationAuditReplayError(f"unknown audit kind {akind!r}")
            if not oracle_is_valid_sha256_hex(auth_id):
                raise CoordinationAuditReplayError("invalid authority_id")
            if isinstance(cgen, bool) or not isinstance(cgen, int) or cgen < 0:
                raise CoordinationAuditReplayError("invalid coordinator_generation")
            for opt_id in (wave_id, worker_id, session_id, task_id):
                if opt_id is not None and not oracle_is_valid_sha256_hex(opt_id):
                    raise CoordinationAuditReplayError("invalid optional domain id")
            if fence is not None and (isinstance(fence, bool) or not isinstance(fence, int) or fence < 0):
                raise CoordinationAuditReplayError("invalid fencing_epoch")
            if not isinstance(owner_ids, list) or not all(isinstance(x, str) for x in owner_ids):
                raise CoordinationAuditReplayError("owner_ids must be list[str]")
            if err is not None and err not in ALL_ERROR_CODES:
                raise CoordinationAuditReplayError(f"unknown error code {err!r}")

            # Byte-for-byte canonical JSON identity
            if oracle_canonical_json_bytes(parsed) != raw_bytes:
                raise CoordinationAuditReplayError("non-canonical payload_json bytes")

            # Strictly ascending unique owner_ids, single authority, monotonic generation
            if any(owner_ids[i] >= owner_ids[i + 1] for i in range(len(owner_ids) - 1)):
                raise CoordinationAuditReplayError("owner_ids must be strictly ascending and unique")
            if authority is not None and authority != auth_id:
                raise CoordinationAuditReplayError("authority_id switched mid-stream")
            if cgen < generation:
                raise CoordinationAuditReplayError("coordinator_generation regressed")
            authority = auth_id
            generation = cgen

            if not _check_audit_kind_shape(parsed):
                raise CoordinationAuditReplayError(f"invalid field shape for {akind}")

            if akind in UNIQUE_TRANSITION_AUDIT_KINDS:
                tx_key = (akind, cgen, wave_id, worker_id, session_id, task_id, fence)
                if tx_key in seen_transitions:
                    raise CoordinationAuditReplayError(f"duplicate unique transition {tx_key!r}")
                seen_transitions.add(tx_key)

            replayed.append(parsed)
        elif is_structured and schema == RESEARCH_COORDINATION_AUDIT_SCHEMA:
            raise CoordinationAuditReplayError("coordination schema under non-ResearchCoordination kind")

    return replayed
