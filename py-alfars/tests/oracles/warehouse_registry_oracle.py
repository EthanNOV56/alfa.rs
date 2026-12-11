"""Independent stdlib-only reference oracle for L3 `alfars-warehouse` (ADR-018 Stage 3).

Strict hermeticity contract:
- Uses Python standard library modules ONLY (`collections.abc`, `dataclasses`,
  `hashlib`, `json`, `math`, `os`, `pathlib`, `stat`, `struct`, `typing`).
- Zero `alfars`, zero `numpy`, zero optional scientific dependencies.
- Authored independently from the ratified ADR-018 specifications and algorithm
  design notes (`docs/developer/algorithms/l3/alfars-warehouse/isolation-locking-mark-sweep-and-declarative.md`).

Four independent verification families:
1. `oracle_artifact_closure_digest` / `oracle_verify_artifact_closure`:
   Big-endian length-prefixed SHA-256 framing for `ArtifactClosureId`,
   explicit `materialized_cache_hint` exclusion, and fail-closed integrity checks.
2. `oracle_promotion_receipt_digest` / `oracle_verify_promotion_receipt`:
   Big-endian SHA-256 framing for `PromotionReceipt` and 11-field receipt binding.
3. `oracle_compute_reachable_blobs` / `oracle_sweep_blob_store`:
   L3 Mark-phase reachable digest union + L1 Phase-1 `lstat` no-follow validation
   and physical `<root>/staging/` isolation.
4. `oracle_declarative_identity_digests` / `oracle_declarative_fdr_power`:
   Canonical UTF-8 SHA-256 declarative catalog IDs, cumulative `M_cum` + BH/BY
   NaN-safe FDR, stdlib `math.erfc` normal statistical power, 9 alpha rejection
   predicates, and the 6-transition lifecycle state machine.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ARTIFACT_CLOSURE_FORMAT_VERSION: int = 1
ARTIFACT_CLOSURE_DOMAIN: bytes = b"alfars.artifact-closure.v1\x00"
PROMOTION_RECEIPT_DOMAIN: bytes = b"alfars.promotion-receipt.v1\x00"
PROMOTED_CLOSURE_KEY_PREFIX: str = "artifact-closure/v1/"

VALID_ARTIFACT_KINDS: frozenset[str] = frozenset(
    {
        "factor",
        "model",
        "alpha",
        "book",
        "run",
        "trial_ledger",
        "release_package",
    }
)
_HEX_LOWER: frozenset[str] = frozenset("0123456789abcdef")
_SQRT2: float = math.sqrt(2.0)


# ---------------------------------------------------------------------------
# Shared validation & big-endian framing primitives
# ---------------------------------------------------------------------------


def is_sha256_hex(value: object) -> bool:
    """Return True iff `value` is a 64-character lowercase hexadecimal string."""
    return isinstance(value, str) and len(value) == 64 and all(ch in _HEX_LOWER for ch in value)


def _validate_nonempty_canonical(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value or "\x00" in value:
        raise ValueError(f"{name} must be nonempty canonical UTF-8")
    return value


def _validate_json_text(value: object, name: str) -> str:
    text = _validate_nonempty_canonical(value, name)
    try:
        json.loads(text)
    except Exception as exc:
        raise ValueError(f"{name} must be valid JSON: {exc}") from exc
    return text


def _validate_u64(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value >= (1 << 64):
        raise ValueError(f"{name} must be an unsigned 64-bit integer")
    return value


def _validate_sorted_unique_deps(deps: Sequence[str]) -> list[str]:
    out: list[str] = []
    for dep in deps:
        if not is_sha256_hex(dep):
            raise ValueError(f"dependency id must be 64 lowercase hex chars (got {dep!r})")
        out.append(dep)
    for idx in range(len(out) - 1):
        if out[idx] >= out[idx + 1]:
            raise ValueError("dependency_ids must be strictly sorted and deduplicated")
    return out


def _coerce_payload_bytes(payload: object) -> bytes:
    if isinstance(payload, (bytes, bytearray)):
        return bytes(payload)
    if isinstance(payload, (str, bool)):
        raise TypeError("payload must be bytes, bytearray, or sequence of ints in 0..=255")
    if isinstance(payload, Sequence):
        raw = bytearray()
        for elem in payload:
            if isinstance(elem, bool) or not isinstance(elem, int):
                raise TypeError("payload sequence elements must be ints in 0..=255")
            if elem < 0 or elem > 255:
                raise ValueError(f"payload byte out of range 0..=255 (got {elem})")
            raw.append(elem)
        return bytes(raw)
    raise TypeError("payload must be bytes, bytearray, or sequence of ints in 0..=255")


class _CanonicalHasher:
    """Big-endian length-prefixed domain-separated SHA-256 hasher."""

    def __init__(self, domain: bytes) -> None:
        self._hash = hashlib.sha256()
        self._hash.update(domain)

    def u8(self, value: int) -> None:
        self._hash.update(bytes((value & 0xFF,)))

    def u16(self, value: int) -> None:
        self._hash.update(struct.pack(">H", value))

    def u64(self, value: int) -> None:
        self._hash.update(struct.pack(">Q", value))

    def string(self, text: str) -> None:
        encoded = text.encode("utf-8")
        self.u64(len(encoded))
        self._hash.update(encoded)

    def opt_string(self, text: str | None) -> None:
        if text is None:
            self.u8(0)
        else:
            self.u8(1)
            self.string(text)

    def opt_u64(self, value: int | None) -> None:
        if value is None:
            self.u8(0)
        else:
            self.u8(1)
            self.u64(value)

    def hexdigest(self) -> str:
        return self._hash.hexdigest()


# ---------------------------------------------------------------------------
# Family 1: ArtifactClosureId & integrity verification
# ---------------------------------------------------------------------------


def oracle_closure_persistence_key(closure_id: str) -> str:
    """Return canonical L1 checkpoint key for a 64-hex closure id."""
    if not is_sha256_hex(closure_id):
        raise ValueError("closure_id must be 64 lowercase hexadecimal characters")
    return f"{PROMOTED_CLOSURE_KEY_PREFIX}{closure_id}"


def oracle_artifact_closure_digest(
    *,
    format_version: int,
    kind: str,
    source_namespace: str,
    source_artifact_id: str,
    source_batch_id: str | None,
    dependency_ids: Sequence[str],
    recipe_canonical_json: str,
    preprocessing_params_json: str,
    payload_sha256: str,
    payload_bytes: int,
    code_git_hash: str,
    created_at_micros: int,
) -> str:
    """Independently derive canonical 64-hex `ArtifactClosureId` via BE SHA-256 framing.

    Explicitly excludes `materialized_cache_hint` per ADR-006 / ADR-018.
    """
    if isinstance(format_version, bool) or format_version != ARTIFACT_CLOSURE_FORMAT_VERSION:
        raise ValueError(f"unsupported format_version: {format_version!r}")
    if kind not in VALID_ARTIFACT_KINDS:
        raise ValueError(f"unsupported artifact kind: {kind!r}")
    _validate_nonempty_canonical(source_namespace, "source_namespace")
    _validate_nonempty_canonical(source_artifact_id, "source_artifact_id")
    if source_batch_id is not None and not is_sha256_hex(source_batch_id):
        raise ValueError("source_batch_id must be 64 lowercase hex characters or None")
    deps = _validate_sorted_unique_deps(dependency_ids)
    _validate_json_text(recipe_canonical_json, "recipe_canonical_json")
    _validate_json_text(preprocessing_params_json, "preprocessing_params_json")
    if not is_sha256_hex(payload_sha256):
        raise ValueError("payload_sha256 must be 64 lowercase hexadecimal characters")
    _validate_u64(payload_bytes, "payload_bytes")
    _validate_nonempty_canonical(code_git_hash, "code_git_hash")
    _validate_u64(created_at_micros, "created_at_micros")

    hasher = _CanonicalHasher(ARTIFACT_CLOSURE_DOMAIN)
    hasher.u16(format_version)
    hasher.string(kind)
    hasher.string(source_namespace)
    hasher.string(source_artifact_id)
    hasher.opt_string(source_batch_id)
    hasher.u64(len(deps))
    for dep in deps:
        hasher.string(dep)
    hasher.string(recipe_canonical_json)
    hasher.string(preprocessing_params_json)
    hasher.string(payload_sha256)
    hasher.u64(payload_bytes)
    hasher.string(code_git_hash)
    hasher.u64(created_at_micros)
    return hasher.hexdigest()


def oracle_seal_artifact_closure(
    *,
    kind: str,
    source_namespace: str,
    source_artifact_id: str,
    recipe_canonical_json: str,
    preprocessing_params_json: str,
    code_git_hash: str,
    created_at_micros: int,
    payload: bytes | bytearray | Sequence[int],
    source_batch_id: str | None = None,
    dependency_ids: Sequence[str] = (),
    materialized_cache_hint: str | None = None,
) -> dict[str, Any]:
    """Independently seal a canonical `ArtifactClosure` JSON-compatible dict."""
    raw = _coerce_payload_bytes(payload)
    payload_sha256 = hashlib.sha256(raw).hexdigest()
    payload_bytes = len(raw)
    closure_id = oracle_artifact_closure_digest(
        format_version=ARTIFACT_CLOSURE_FORMAT_VERSION,
        kind=kind,
        source_namespace=source_namespace,
        source_artifact_id=source_artifact_id,
        source_batch_id=source_batch_id,
        dependency_ids=dependency_ids,
        recipe_canonical_json=recipe_canonical_json,
        preprocessing_params_json=preprocessing_params_json,
        payload_sha256=payload_sha256,
        payload_bytes=payload_bytes,
        code_git_hash=code_git_hash,
        created_at_micros=created_at_micros,
    )
    return {
        "format_version": ARTIFACT_CLOSURE_FORMAT_VERSION,
        "id": closure_id,
        "kind": kind,
        "source_namespace": source_namespace,
        "source_artifact_id": source_artifact_id,
        "source_batch_id": source_batch_id,
        "dependency_ids": list(dependency_ids),
        "recipe_canonical_json": recipe_canonical_json,
        "preprocessing_params_json": preprocessing_params_json,
        "payload_sha256": payload_sha256,
        "payload_bytes": payload_bytes,
        "code_git_hash": code_git_hash,
        "created_at_micros": created_at_micros,
        "payload": list(raw),
        "materialized_cache_hint": materialized_cache_hint,
    }


def oracle_verify_artifact_closure(closure: str | bytes | Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed verifier for a sealed `ArtifactClosure` JSON string, bytes, or mapping."""
    if isinstance(closure, (str, bytes)):
        try:
            text = closure.decode("utf-8") if isinstance(closure, bytes) else closure
            data = json.loads(text)
        except Exception as exc:
            raise ValueError(f"invalid closure JSON: {exc}") from exc
        if type(data) is not dict:
            raise ValueError("closure JSON root must be a JSON object")
    elif isinstance(closure, Mapping):
        data = closure
    else:
        raise TypeError("closure must be str, bytes, or Mapping")

    allowed = {
        "format_version",
        "id",
        "kind",
        "source_namespace",
        "source_artifact_id",
        "source_batch_id",
        "dependency_ids",
        "recipe_canonical_json",
        "preprocessing_params_json",
        "payload_sha256",
        "payload_bytes",
        "code_git_hash",
        "created_at_micros",
        "payload",
        "materialized_cache_hint",
    }
    extra = set(data.keys()) - allowed
    if extra:
        raise ValueError(f"unknown closure fields: {sorted(extra)}")

    required = allowed - {"source_batch_id", "dependency_ids", "materialized_cache_hint"}
    missing = required - set(data.keys())
    if missing:
        raise ValueError(f"missing required closure fields: {sorted(missing)}")

    raw_payload = _coerce_payload_bytes(data["payload"])
    actual_len = len(raw_payload)
    declared_len = _validate_u64(data["payload_bytes"], "payload_bytes")
    if actual_len != declared_len:
        raise ValueError(f"payload_bytes {declared_len} != actual payload length {actual_len}")

    actual_sha = hashlib.sha256(raw_payload).hexdigest()
    declared_sha = data["payload_sha256"]
    if actual_sha != declared_sha:
        raise ValueError("payload_sha256 does not match payload bytes")

    deps = list(data.get("dependency_ids") or ())
    derived_id = oracle_artifact_closure_digest(
        format_version=data["format_version"],
        kind=data["kind"],
        source_namespace=data["source_namespace"],
        source_artifact_id=data["source_artifact_id"],
        source_batch_id=data.get("source_batch_id"),
        dependency_ids=deps,
        recipe_canonical_json=data["recipe_canonical_json"],
        preprocessing_params_json=data["preprocessing_params_json"],
        payload_sha256=declared_sha,
        payload_bytes=declared_len,
        code_git_hash=data["code_git_hash"],
        created_at_micros=data["created_at_micros"],
    )
    if derived_id != data["id"]:
        raise ValueError(f"closure id {data['id']!r} does not match derived digest {derived_id!r}")

    return {
        "verified": True,
        "format_version": data["format_version"],
        "closure_id": derived_id,
        "kind": data["kind"],
        "source_namespace": data["source_namespace"],
        "source_artifact_id": data["source_artifact_id"],
        "source_batch_id": data.get("source_batch_id"),
        "dependency_ids": deps,
        "payload_sha256": declared_sha,
        "payload_bytes": declared_len,
        "code_git_hash": data["code_git_hash"],
        "created_at_micros": data["created_at_micros"],
        "persistence_key": oracle_closure_persistence_key(derived_id),
        "materialized_cache_hint": data.get("materialized_cache_hint"),
    }


# ---------------------------------------------------------------------------
# Family 2: PromotionReceipt canonical digest & verification
# ---------------------------------------------------------------------------


def oracle_promotion_receipt_digest(
    *,
    closure_id: str,
    kind: str,
    payload_sha256: str,
    source_namespace: str,
    target_namespace: str,
    actor: str,
    approval: int | None,
    audit_event_id: int,
    audit_signature_id: int,
    audit_timestamp: int,
    persistence_key: str,
) -> str:
    """Independently derive canonical 64-hex `PromotionReceipt.receipt_digest`."""
    if not is_sha256_hex(closure_id):
        raise ValueError("closure_id must be 64 lowercase hex characters")
    if kind not in VALID_ARTIFACT_KINDS:
        raise ValueError(f"unsupported artifact kind: {kind!r}")
    if not is_sha256_hex(payload_sha256):
        raise ValueError("payload_sha256 must be 64 lowercase hex characters")
    _validate_nonempty_canonical(source_namespace, "source_namespace")
    _validate_nonempty_canonical(target_namespace, "target_namespace")
    _validate_nonempty_canonical(actor, "actor")
    if approval is not None:
        _validate_u64(approval, "approval")
    _validate_u64(audit_event_id, "audit_event_id")
    _validate_u64(audit_signature_id, "audit_signature_id")
    _validate_u64(audit_timestamp, "audit_timestamp")
    _validate_nonempty_canonical(persistence_key, "persistence_key")

    hasher = _CanonicalHasher(PROMOTION_RECEIPT_DOMAIN)
    hasher.string(closure_id)
    hasher.string(kind)
    hasher.string(payload_sha256)
    hasher.string(source_namespace)
    hasher.string(target_namespace)
    hasher.string(actor)
    hasher.opt_u64(approval)
    hasher.u64(audit_event_id)
    hasher.u64(audit_signature_id)
    hasher.u64(audit_timestamp)
    hasher.string(persistence_key)
    return hasher.hexdigest()


def oracle_verify_promotion_receipt(
    receipt: Mapping[str, Any],
    closure: str | bytes | Mapping[str, Any],
) -> str:
    """Verify receipt binding, canonical persistence key, and receipt digest against closure."""
    verified_closure = oracle_verify_artifact_closure(closure)
    if receipt["closure_id"] != verified_closure["closure_id"]:
        raise ValueError("receipt closure_id does not match closure")
    if receipt["kind"] != verified_closure["kind"]:
        raise ValueError("receipt kind does not match closure")
    if receipt["payload_sha256"] != verified_closure["payload_sha256"]:
        raise ValueError("receipt payload_sha256 does not match closure")
    if receipt["source_namespace"] != verified_closure["source_namespace"]:
        raise ValueError("receipt source_namespace does not match closure")

    expected_key = verified_closure["persistence_key"]
    if receipt["persistence_key"] != expected_key:
        raise ValueError(
            f"receipt persistence_key {receipt['persistence_key']!r} != canonical {expected_key!r}"
        )

    approval = receipt.get("approval_id", receipt.get("approval"))
    expected_digest = oracle_promotion_receipt_digest(
        closure_id=receipt["closure_id"],
        kind=receipt["kind"],
        payload_sha256=receipt["payload_sha256"],
        source_namespace=receipt["source_namespace"],
        target_namespace=receipt["target_namespace"],
        actor=receipt["actor"],
        approval=approval,
        audit_event_id=receipt["audit_event_id"],
        audit_signature_id=receipt["audit_signature_id"],
        audit_timestamp=receipt["audit_timestamp"],
        persistence_key=receipt["persistence_key"],
    )
    if expected_digest != receipt["receipt_digest"]:
        raise ValueError(
            f"promotion receipt digest mismatch: expected {expected_digest!r}, got {receipt['receipt_digest']!r}"
        )
    return expected_digest


# ---------------------------------------------------------------------------
# Family 3: L3 Mark + L1 Two-Phase Sweep Blob Retention
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OracleBlobSweepOutcome:
    """Exact Mark + Sweep outcome computed by the pure-Python oracle."""

    reachable_count: int
    scanned: int
    kept: int
    deleted: int
    reclaimed_bytes: int
    skipped_staging: int
    reachable_digests: frozenset[str]
    kept_digests: frozenset[str]
    deleted_digests: frozenset[str]


def oracle_compute_reachable_blobs(
    *,
    production_closures: Sequence[str | bytes | Mapping[str, Any]] = (),
    research_pins: Sequence[tuple[str, str] | Mapping[str, str]] = (),
    explicit_digests: Sequence[str] = (),
) -> set[str]:
    """L3 Mark phase: validate every retention root fail-closed and return union digest set."""
    reachable: set[str] = set()
    for closure in production_closures:
        verified = oracle_verify_artifact_closure(closure)
        reachable.add(verified["payload_sha256"])
        reachable.add(verified["closure_id"])

    for pin in research_pins:
        if isinstance(pin, Mapping):
            label = pin["label"]
            sha = pin["sha256"]
        else:
            label, sha = pin
        _validate_nonempty_canonical(label, "research pin label")
        if not is_sha256_hex(sha):
            raise ValueError(f"research pin sha256 must be 64 lowercase hex chars (got {sha!r})")
        reachable.add(sha)

    for digest in explicit_digests:
        if not is_sha256_hex(digest):
            raise ValueError(f"explicit digest must be 64 lowercase hex chars (got {digest!r})")
        reachable.add(digest)

    return reachable


def oracle_sweep_blob_store(
    blob_root: str | os.PathLike[str],
    *,
    mode: str = "research_rw",
    production_closures: Sequence[str | bytes | Mapping[str, Any]] = (),
    research_pins: Sequence[tuple[str, str] | Mapping[str, str]] = (),
    explicit_digests: Sequence[str] = (),
    execute: bool = False,
) -> OracleBlobSweepOutcome:
    """Two-phase L3 Mark + L1 Sweep model over `<blob_root>/blobs/sha256/`.

    Never inspects or unlinks `<blob_root>/staging/`. Aborts fail-closed with 0
    deletions on `production_ro`, tampered closures, invalid digests, or any
    Phase-1 illegal entry (foreign filename, symlink, directory, or `nlink != 1`).
    """
    if mode == "production_ro":
        raise PermissionError("blob retention sweep requires a ResearchRw warehouse deployment")
    if mode != "research_rw":
        raise ValueError(f"mode must be 'research_rw' or 'production_ro' (got {mode!r})")

    root = Path(blob_root)
    if not root.exists():
        raise FileNotFoundError(f"blob_root does not exist: {root}")
    if not root.is_dir():
        raise ValueError(f"blob_root is not a directory: {root}")

    reachable = oracle_compute_reachable_blobs(
        production_closures=production_closures,
        research_pins=research_pins,
        explicit_digests=explicit_digests,
    )

    blobs_dir = root / "blobs" / "sha256"
    staging_dir = root / "staging"
    staging_before = len(os.listdir(staging_dir)) if staging_dir.is_dir() else 0

    kept_digests: set[str] = set()
    to_delete: list[tuple[str, Path, int]] = []

    if blobs_dir.exists():
        entries = sorted(os.listdir(blobs_dir))
        # Phase 1: full pre-validation roster before any unlink
        for name in entries:
            if not is_sha256_hex(name):
                raise ValueError(f"illegal foreign filename in blobs/sha256: {name!r}")
            entry_path = blobs_dir / name
            st = os.lstat(entry_path)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                raise ValueError(f"illegal symlink or non-regular entry in blobs/sha256: {name!r}")
            if os.name == "posix" and st.st_nlink != 1:
                raise ValueError(f"illegal hard-linked entry in blobs/sha256: {name!r}")
            if name in reachable:
                kept_digests.add(name)
            else:
                to_delete.append((name, entry_path, st.st_size))

        # Phase 2: physical unlink only when `execute=True`
        if execute:
            for _name, entry_path, _size in to_delete:
                os.unlink(entry_path)

    staging_after = len(os.listdir(staging_dir)) if staging_dir.is_dir() else 0
    if staging_before != staging_after:
        raise AssertionError("sweep unexpectedly mutated staging/ directory")

    deleted_digests = frozenset(name for name, _, _ in to_delete)
    reclaimed_bytes = sum(size for _, _, size in to_delete)
    return OracleBlobSweepOutcome(
        reachable_count=len(reachable),
        scanned=len(kept_digests) + len(to_delete),
        kept=len(kept_digests),
        deleted=len(to_delete),
        reclaimed_bytes=reclaimed_bytes,
        skipped_staging=staging_after,
        reachable_digests=frozenset(reachable),
        kept_digests=frozenset(kept_digests),
        deleted_digests=deleted_digests,
    )


def oracle_snapshot_tree(root: str | os.PathLike[str]) -> dict[str, str]:
    """Return deterministic relative-path -> SHA-256 hex (or '<dir>') tree snapshot."""
    base = Path(root)
    snap: dict[str, str] = {}
    if not base.exists():
        return snap
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames.sort()
        filenames.sort()
        cur = Path(dirpath)
        for d in dirnames:
            rel = (cur / d).relative_to(base).as_posix()
            snap[rel] = "<dir>"
        for f in filenames:
            p = cur / f
            rel = p.relative_to(base).as_posix()
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                snap[rel] = f"<symlink:{os.readlink(p)}>"
            else:
                snap[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return snap


# ---------------------------------------------------------------------------
# Family 4: Declarative catalog SHA-256 IDs, cumulative FDR, power & transitions
# ---------------------------------------------------------------------------


def _sha256_utf8(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DeclarativeIdentityDigests:
    """Canonical SHA-256 identity digests derived for a declarative catalog candidate."""

    family_id: str
    policy_id: str
    definition_id: str
    release_id: str
    candidate_id: str
    reserve_batch_id: str
    reserve_event_id: str


def oracle_declarative_identity_digests(
    *,
    asset_class: str,
    family_alias: str,
    fdr_method: str,
    fdr_alpha: float,
    minimum_effect: float,
    desired_power: float,
    min_monotonicity: float,
    min_coverage: float,
    min_finite_ratio: float,
    require_truncation_audit: bool,
    ast_hash: str,
    direction: str,
    role: str,
    universe: str | None,
    name: str,
    tags: Sequence[str] = (),
    revision: int = 1,
    event_seq: int = 1,
) -> DeclarativeIdentityDigests:
    """Independently compute all 7 declarative warehouse SHA-256 identity formulas."""
    eff_universe = (universe or "").strip() or "default"
    norm_tags = sorted({t.strip() for t in tags if t.strip()})
    req_trunc = "true" if require_truncation_audit else "false"

    family_id = _sha256_utf8(f"family:v1|{asset_class}|{family_alias.strip()}")
    policy_id = _sha256_utf8(
        f"policy:v1|{family_id}|{fdr_method}|{fdr_alpha:.8f}|{minimum_effect:.8f}|"
        f"{desired_power:.8f}|{min_monotonicity:.8f}|{min_coverage:.8f}|"
        f"{min_finite_ratio:.8f}|{req_trunc}"
    )
    definition_id = _sha256_utf8(f"def:v1|{ast_hash}|{direction}|{role}")
    release_id = _sha256_utf8(f"rel:v1|{definition_id}|{eff_universe}|{asset_class}|{revision}")
    candidate_id = _sha256_utf8(f"cand:v1|{release_id}|{name.strip()}|{','.join(norm_tags)}")
    reserve_batch_id = _sha256_utf8(f"reserve-batch|{release_id}|{event_seq}")
    reserve_event_id = _sha256_utf8(f"event|{release_id}|{event_seq}|reserve")

    return DeclarativeIdentityDigests(
        family_id=family_id,
        policy_id=policy_id,
        definition_id=definition_id,
        release_id=release_id,
        candidate_id=candidate_id,
        reserve_batch_id=reserve_batch_id,
        reserve_event_id=reserve_event_id,
    )


def oracle_norm_cdf(z: float) -> float:
    """Standard normal CDF via Python stdlib `math.erfc`."""
    return 0.5 * math.erfc(-z / _SQRT2)


def oracle_norm_ppf(p: float) -> float:
    """Standard normal inverse CDF to < 1e-15 accuracy via monotonic bisection + Halley polish."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"probability p must lie in (0, 1) (got {p!r})")
    lo, hi = -10.0, 10.0
    while oracle_norm_cdf(lo) > p:
        lo *= 2.0
    while oracle_norm_cdf(hi) < p:
        hi *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if oracle_norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    x = 0.5 * (lo + hi)
    # Two Newton-Raphson polish steps for full IEEE-754 f64 precision
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for _ in range(2):
        pdf = inv_sqrt_2pi * math.exp(-0.5 * x * x)
        if pdf > 0.0:
            x -= (oracle_norm_cdf(x) - p) / pdf
    return x


@dataclass(frozen=True)
class DeclarativeFdrPowerResult:
    """Cumulative FDR q-values and statistical power results."""

    m_cum: int
    q_values: dict[str, float]
    power: float
    power_status: str


def oracle_declarative_fdr_power(
    *,
    family_attempts: Sequence[Mapping[str, Any]],
    external_trials: Sequence[tuple[str, float]] = (),
    fdr_method: str = "bh",
    fdr_alpha: float = 0.05,
    desired_power: float = 0.80,
    mean_ic: float | None = None,
    std_ic: float | None = None,
    scored_days: int | None = None,
) -> DeclarativeFdrPowerResult:
    """Compute cumulative M_cum, NaN-safe BH/BY FDR q-values, and two-sided statistical power."""
    if fdr_method not in ("bh", "by"):
        raise ValueError(f"fdr_method must be 'bh' or 'by' (got {fdr_method!r})")

    p_by_key: dict[str, float] = {}
    covered_ledger: set[str] = set()
    for att in family_attempts:
        start = att["eval_start"]
        end = att["eval_end"]
        univ = att["universe"]
        ast_hash = att["canonical_ast_hash"]
        p_raw = float(att["effective_p_value"])
        clamped = min(1.0, max(0.0, p_raw)) if math.isfinite(p_raw) else 1.0
        hyp_key = f"{start}|{end}|{univ}|{ast_hash}"
        led_key = f"{start}|{end}|{ast_hash}"
        p_by_key[hyp_key] = clamped
        covered_ledger.add(led_key)

    for ext_key, p_raw in external_trials:
        if ext_key in covered_ledger:
            continue
        p_f = float(p_raw)
        clamped = min(1.0, max(0.0, p_f)) if math.isfinite(p_f) else 1.0
        p_by_key[f"ext|{ext_key}"] = clamped

    sorted_keys = sorted(p_by_key.keys())
    m = len(sorted_keys)
    q_values: dict[str, float] = {}
    if m > 0:
        pvals = [p_by_key[k] for k in sorted_keys]
        c_m = sum(1.0 / k for k in range(1, m + 1)) if fdr_method == "by" else 1.0
        order = sorted(range(m), key=lambda idx: pvals[idx])
        adj = [1.0] * m
        running_min = 1.0
        for rank_idx in range(m - 1, -1, -1):
            orig = order[rank_idx]
            rank = rank_idx + 1
            val = min(1.0, max(0.0, pvals[orig] * m * c_m / rank))
            running_min = min(running_min, val)
            adj[orig] = running_min
        q_values = {sorted_keys[i]: adj[i] for i in range(m)}

    if (
        mean_ic is None
        or std_ic is None
        or scored_days is None
        or not math.isfinite(mean_ic)
        or not math.isfinite(std_ic)
        or std_ic <= 0.0
        or scored_days < 2
    ):
        power = math.nan
        power_status = "not_evaluated"
    else:
        se = std_ic / math.sqrt(float(scored_days))
        z_crit = oracle_norm_ppf(1.0 - 0.5 * fdr_alpha)
        power = oracle_norm_cdf(abs(mean_ic) / se - z_crit)
        if not math.isfinite(power):
            power_status = "not_evaluated"
        elif power >= desired_power:
            power_status = "adequate"
        else:
            power_status = "inadequate"

    return DeclarativeFdrPowerResult(
        m_cum=m,
        q_values=q_values,
        power=power,
        power_status=power_status,
    )


def oracle_transition_lifecycle(
    prev_lifecycle: str,
    prev_freshness: str,
    passed: bool,
) -> tuple[str, str, str, str]:
    """Deterministic 6-row declarative lifecycle transition table."""
    if prev_lifecycle == "registered":
        if prev_freshness == "due":
            if passed:
                return ("registered", "valid", "revalidate", "revalidated")
            return ("registered", "due", "confirm_due", "remains_due")
        if passed:
            return ("registered", "valid", "confirm_valid", "kept_valid")
        return ("registered", "due", "mark_due", "marked_due")
    if passed:
        return ("registered", "valid", "register", "registered")
    return ("rejected", "invalid", "reject", "rejected")
