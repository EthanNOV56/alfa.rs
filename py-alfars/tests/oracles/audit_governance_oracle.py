"""Independent pure-Python governance & audit verification oracle (ADR-017 Stage 3).

Hard Independence Discipline:
- Python standard library ONLY (`dataclasses`, `datetime`, `hashlib`, `json`, `math`,
  `pathlib`, `struct`, `typing`, `collections.abc`).
- ZERO `alfars` imports and ZERO third-party numerical/ML/solver dependencies
  (`numpy`, `scipy`, `pandas`, `polars`, `statsmodels`, `sklearn`, `cvxpy`,
  `clarabel`, `lightgbm`, `vectorbt`).

Every fixture constructed against this oracle represents synthetic mathematical/governance
test vectors (never live market data).
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants matching L1 WAL & L3 Audit wire specifications
# ---------------------------------------------------------------------------

WAL_FILE_MAGIC = b"AFWAL001"
WAL_FILE_HEADER_BYTES = 16
WAL_FILE_FORMAT_VERSION = 1

WAL_FRAME_MAGIC = b"WFRM"
WAL_FRAME_VERSION = 1
WAL_FRAME_HEADER_BYTES = 52
WAL_FRAME_TRAILER_BYTES = 32
WAL_FRAME_OVERHEAD_BYTES = WAL_FRAME_HEADER_BYTES + WAL_FRAME_TRAILER_BYTES  # 84
WAL_FRAME_HASH_DOMAIN = b"alfars.wal.frame.v1\x00"

AUDIT_WAL_FORMAT_VERSION = 1
DEFAULT_AUDIT_MAX_FRAME_BYTES = 1_048_576
DEFAULT_AUDIT_MAX_JSON_DEPTH = 64

VALID_EVENT_KINDS = frozenset(
    {
        "ParamChange",
        "IncidentReview",
        "DataConfigChange",
        "ResearchCoordination",
        "ArtifactPromotion",
    }
)
VALID_ARTIFACT_KINDS = frozenset(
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

EPOCH_DATE = datetime.date(1970, 1, 1)
MICROS_PER_DAY = 86_400_000_000
MAX_U64 = (1 << 64) - 1
MAX_I64 = (1 << 63) - 1

FACTOR_EVENT_ID_DOMAIN = b"alfars.factor-decision-event\x00"
FACTOR_EVENT_PAYLOAD_DOMAIN = b"alfars.factor-decision-event-payload\x00"
FAMILY_EVENT_ID_DOMAIN = b"alfars.family-decision-event\x00"
FAMILY_EVENT_PAYLOAD_DOMAIN = b"alfars.family-decision-event-payload\x00"

LIFECYCLE_TAGS: dict[str, int] = {
    "Sandbox": 0,
    "Candidate": 1,
    "Registered": 2,
    "Rejected": 3,
    "Retired": 4,
    "Invalidated": 5,
}
FRESHNESS_TAGS: dict[str, int] = {
    "Valid": 1,
    "Due": 2,
    "Invalid": 3,
}
FACTOR_DECISION_TAGS: dict[str, int] = {
    "Reserve": 1,
    "Register": 2,
    "Reject": 3,
    "MarkDue": 4,
    "Revalidate": 5,
    "ConfirmValid": 6,
    "ConfirmDue": 7,
    "Invalidate": 8,
    "Retire": 9,
}
FAMILY_DECISION_TAGS: dict[str, int] = {
    "Create": 1,
    "AddAlias": 2,
    "RevisePolicy": 3,
}
ADMISSION_REJECTION_RANKS: dict[str, int] = {
    "MultipleTestingNotSelected": 1,
    "HoldoutNotFresh": 2,
    "MinimumEffectNotMet": 3,
    "PowerNotAdequate": 4,
}


# ---------------------------------------------------------------------------
# Strict JSON helpers (duplicate-key rejection & nesting depth guard)
# ---------------------------------------------------------------------------


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON object key: {k!r}")
        out[k] = v
    return out


def _check_json_depth(value: Any, max_depth: int, current: int = 0) -> None:
    if isinstance(value, dict):
        next_depth = current + 1
        if next_depth > max_depth:
            raise ValueError(f"JSON nesting depth exceeded ceiling {max_depth}")
        for child in value.values():
            _check_json_depth(child, max_depth, next_depth)
    elif isinstance(value, list):
        next_depth = current + 1
        if next_depth > max_depth:
            raise ValueError(f"JSON nesting depth exceeded ceiling {max_depth}")
        for child in value:
            _check_json_depth(child, max_depth, next_depth)


def _loads_strict_json(raw: bytes | str, *, max_bytes: int, max_depth: int) -> Any:
    raw_bytes = raw.encode("utf-8") if isinstance(raw, str) else raw
    if len(raw_bytes) > max_bytes:
        raise ValueError(f"JSON payload size {len(raw_bytes)} exceeds ceiling {max_bytes}")
    text = raw_bytes.decode("utf-8")
    parsed = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    _check_json_depth(parsed, max_depth)
    return parsed


def _is_sha256_hex(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _is_canonical_text(value: Any, *, allow_nul: bool = False) -> bool:
    if not isinstance(value, str) or not value or value.strip() != value:
        return False
    if not allow_nul and "\x00" in value:
        return False
    return not any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


# ---------------------------------------------------------------------------
# Family 1: Post-Trade Plan-vs-Fills Gross Reconciliation (recon / lab I-31)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OracleReconcileReport:
    """Pure-Python reconciliation result matching `alfars_audit::recon::ExecutionReconcileReport`."""

    expected_qty: float
    actual_qty: float
    fill_rate: float
    slippage_bps: float
    deviation: float


def oracle_reconcile_plan_fills(
    targets: Sequence[Mapping[str, Any]],
    fills: Sequence[Mapping[str, Any]],
) -> OracleReconcileReport:
    """Independently compute gross quantities, fill rate, signed-net L1 deviation, and slippage bps.

    Mirrors the exact equations of Algorithm §4 (`lab I-31`):
    - Gross expected/actual quantity summation over `|qty|`.
    - Active fill filter: `status in {"filled", "partial"}` (excludes `"rejected"`).
    - Per-instrument signed net aggregation with deterministic ascending-ID L1 deviation.
    - First-match plan target reference price `ref_price = value / quantity > 0` (fail-closed).
    - Unsigned-weight raw price difference `|filled_qty| * (price - ref_price)` for slippage bps.
    """
    first_target: dict[int, tuple[float, float]] = {}
    exp_net: dict[int, float] = {}
    expected_qty = 0.0

    for t in targets:
        inst = t["instrument"]
        qty = float(t["quantity"])
        val = float(t["value"])
        if not isinstance(inst, int) or isinstance(inst, bool) or inst < 0:
            raise ValueError(f"invalid target instrument: {inst!r}")
        if not math.isfinite(qty):
            raise ValueError(f"non-finite target quantity: {qty!r}")
        if inst not in first_target:
            first_target[inst] = (qty, val)
        exp_net[inst] = exp_net.get(inst, 0.0) + qty
        expected_qty += abs(qty)

    act_net: dict[int, float] = {}
    actual_qty = 0.0
    slip_num = 0.0
    slip_den = 0.0

    for f in fills:
        status = f.get("status", "filled")
        if status not in ("filled", "partial", "rejected"):
            raise ValueError(f"unknown fill status: {status!r}")
        if status == "rejected":
            continue
        inst = f["instrument"]
        qty = float(f["filled_qty"])
        price = float(f["price"])
        if not isinstance(inst, int) or isinstance(inst, bool) or inst < 0:
            raise ValueError(f"invalid fill instrument: {inst!r}")
        if not math.isfinite(qty) or not math.isfinite(price):
            raise ValueError("non-finite fill quantity or price")
        if inst not in first_target:
            raise ValueError(f"fill instrument {inst} absent from plan targets")
        t_qty, t_val = first_target[inst]
        if t_qty == 0.0 or not math.isfinite(t_val):
            raise ValueError("fail-closed: target quantity is zero or value is non-finite")
        ref_price = t_val / t_qty
        if not math.isfinite(ref_price) or ref_price <= 0.0:
            raise ValueError(f"fail-closed: non-positive or non-finite ref_price={ref_price!r}")

        abs_q = abs(qty)
        actual_qty += abs_q
        act_net[inst] = act_net.get(inst, 0.0) + qty
        slip_num += abs_q * (price - ref_price)
        slip_den += abs_q * ref_price

    fill_rate = actual_qty / expected_qty if expected_qty > 0.0 else math.nan
    all_keys = sorted(set(exp_net.keys()) | set(act_net.keys()))
    deviation = sum(abs(act_net.get(k, 0.0) - exp_net.get(k, 0.0)) for k in all_keys)
    slippage_bps = (slip_num / slip_den) * 10_000.0 if slip_den > 0.0 else math.nan

    return OracleReconcileReport(
        expected_qty=expected_qty,
        actual_qty=actual_qty,
        fill_rate=fill_rate,
        slippage_bps=slippage_bps,
        deviation=deviation,
    )


# ---------------------------------------------------------------------------
# Family 2: Physical L1 WAL & L3 Audit Envelope Builder / Verifier
# ---------------------------------------------------------------------------


class WalVerificationError(ValueError):
    """Structured fail-closed WAL verification error emitted by `oracle_verify_audit_wal`."""

    def __init__(self, kind: str, offset: int, seq: int | None, detail: str) -> None:
        super().__init__(f"{kind} at offset={offset}, seq={seq}: {detail}")
        self.kind = kind
        self.offset = offset
        self.seq = seq
        self.detail = detail


@dataclass(frozen=True)
class OracleWalReport:
    """Verified WAL chain summary returned by `oracle_build_audit_wal` / `oracle_verify_audit_wal`."""

    valid_frames: int
    valid_bytes: int
    head_hash: str
    events: list[dict[str, Any]]


def _wal_frame_hash(
    ver: int,
    flags: int,
    seq: int,
    payload_len: int,
    prev_hash: bytes,
    payload: bytes,
) -> bytes:
    h = hashlib.sha256()
    h.update(WAL_FRAME_HASH_DOMAIN)
    h.update(struct.pack("<HHQI", ver, flags, seq, payload_len))
    h.update(prev_hash)
    h.update(payload)
    return h.digest()


def _validate_promotion_binding(binding: Any) -> bool:
    if not isinstance(binding, dict):
        return False
    expected_keys = {
        "closure_id",
        "kind",
        "payload_sha256",
        "source_namespace",
        "target_namespace",
        "approval",
    }
    if set(binding.keys()) != expected_keys:
        return False
    if not _is_sha256_hex(binding["closure_id"]):
        return False
    if binding["kind"] not in VALID_ARTIFACT_KINDS:
        return False
    if not _is_sha256_hex(binding["payload_sha256"]):
        return False
    src = binding["source_namespace"]
    dst = binding["target_namespace"]
    if not isinstance(src, str) or not src or src.strip() != src:
        return False
    if not isinstance(dst, str) or not dst or dst.strip() != dst:
        return False
    if src == dst:
        return False
    approval = binding["approval"]
    return approval is None or (type(approval) is int and 0 <= approval <= MAX_U64)


def _validate_audit_payload(payload: Any) -> bool:
    if not isinstance(payload, dict) or len(payload) != 1:
        return False
    if "Other" in payload:
        return isinstance(payload["Other"], str)
    if "ArtifactPromotion" in payload:
        return _validate_promotion_binding(payload["ArtifactPromotion"])
    if "Structured" in payload:
        inner = payload["Structured"]
        if not isinstance(inner, dict) or set(inner.keys()) != {"schema", "payload_json"}:
            return False
        schema = inner["schema"]
        payload_json = inner["payload_json"]
        if not _is_canonical_text(schema) or len(schema.encode("utf-8")) > 256:
            return False
        if (
            not isinstance(payload_json, str)
            or not payload_json
            or payload_json.strip() != payload_json
            or len(payload_json.encode("utf-8")) > DEFAULT_AUDIT_MAX_FRAME_BYTES
        ):
            return False
        try:
            _loads_strict_json(
                payload_json,
                max_bytes=DEFAULT_AUDIT_MAX_FRAME_BYTES,
                max_depth=DEFAULT_AUDIT_MAX_JSON_DEPTH,
            )
        except ValueError:
            return False
        return True
    return False


def oracle_build_raw_wal(path: str | Path, raw_payloads: Sequence[bytes]) -> OracleWalReport:
    """Build a physically valid L1 hash-chained WAL file over arbitrary opaque payload bytes."""
    buf = bytearray(struct.pack("<8sHHI", WAL_FILE_MAGIC, WAL_FILE_FORMAT_VERSION, 0, 0))
    prev_hash = b"\x00" * 32
    for seq, payload in enumerate(raw_payloads):
        payload_len = len(payload)
        frame_hash = _wal_frame_hash(
            WAL_FRAME_VERSION, 0, seq, payload_len, prev_hash, payload
        )
        buf.extend(
            struct.pack(
                "<4sHHQI32s",
                WAL_FRAME_MAGIC,
                WAL_FRAME_VERSION,
                0,
                seq,
                payload_len,
                prev_hash,
            )
        )
        buf.extend(payload)
        buf.extend(frame_hash)
        prev_hash = frame_hash

    target = Path(path)
    target.write_bytes(bytes(buf))
    return OracleWalReport(
        valid_frames=len(raw_payloads),
        valid_bytes=len(buf),
        head_hash=prev_hash.hex(),
        events=[],
    )


def oracle_build_audit_wal(
    path: str | Path,
    events: Sequence[Mapping[str, Any]],
) -> OracleWalReport:
    """Build a byte-for-byte valid L1 WAL containing canonical JSON v1 `AuditWalEnvelope` records.

    Each event dict matches Rust `SignedAuditEvent`:
    ``{"event_id": int, "kind": str, "at": int, "actor": str, "payload": dict, "signature": int, "prev": int | None}``.
    """
    payloads: list[bytes] = []
    event_copies: list[dict[str, Any]] = []
    for ev in events:
        ordered_event = {
            "event_id": ev["event_id"],
            "kind": ev["kind"],
            "at": ev["at"],
            "actor": ev["actor"],
            "payload": ev["payload"],
            "signature": ev["signature"],
            "prev": ev["prev"],
        }
        envelope = {
            "format_version": AUDIT_WAL_FORMAT_VERSION,
            "event": ordered_event,
        }
        encoded = json.dumps(envelope, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        payloads.append(encoded)
        event_copies.append(ordered_event)

    built = oracle_build_raw_wal(path, payloads)
    return OracleWalReport(
        valid_frames=built.valid_frames,
        valid_bytes=built.valid_bytes,
        head_hash=built.head_hash,
        events=event_copies,
    )


def oracle_tamper_byte(path: str | Path, offset: int, xor_mask: int = 0x01) -> None:
    """Flip bits at a specific byte offset inside a WAL file for tamper-detection tests."""
    target = Path(path)
    data = bytearray(target.read_bytes())
    if not (0 <= offset < len(data)):
        raise IndexError(f"offset {offset} out of range for file size {len(data)}")
    data[offset] ^= xor_mask & 0xFF
    target.write_bytes(bytes(data))


def oracle_truncate_tail(path: str | Path, drop_bytes: int) -> None:
    """Truncate `drop_bytes` off the end of a WAL file to simulate an incomplete torn tail."""
    target = Path(path)
    data = target.read_bytes()
    if drop_bytes <= 0 or drop_bytes > len(data):
        raise ValueError(f"invalid drop_bytes={drop_bytes} for file size {len(data)}")
    target.write_bytes(data[:-drop_bytes])


def oracle_verify_audit_wal(
    path: str | Path,
    *,
    max_frame_payload_bytes: int = DEFAULT_AUDIT_MAX_FRAME_BYTES,
    max_json_depth: int = DEFAULT_AUDIT_MAX_JSON_DEPTH,
) -> OracleWalReport:
    """Independently verify both L1 physical SHA-256 WAL framing and L3 audit envelope invariants."""
    raw = Path(path).read_bytes()
    file_len = len(raw)
    if file_len < WAL_FILE_HEADER_BYTES:
        raise WalVerificationError("wal_corruption", 0, None, "file smaller than 16B header")

    magic, fver, fflags, freserved = struct.unpack("<8sHHI", raw[:WAL_FILE_HEADER_BYTES])
    if magic != WAL_FILE_MAGIC or fver != WAL_FILE_FORMAT_VERSION or fflags != 0 or freserved != 0:
        raise WalVerificationError("unsupported_format", 0, None, "invalid AFWAL001 file header")

    offset = WAL_FILE_HEADER_BYTES
    expected_seq = 0
    prev_hash = b"\x00" * 32
    expected_prev_event: int | None = None
    events: list[dict[str, Any]] = []

    while offset < file_len:
        if file_len - offset < WAL_FRAME_HEADER_BYTES:
            raise WalVerificationError(
                "wal_corruption", offset, expected_seq, "truncated frame header at EOF"
            )
        fmagic, ver, flags, seq, payload_len, frame_prev = struct.unpack(
            "<4sHHQI32s", raw[offset : offset + WAL_FRAME_HEADER_BYTES]
        )
        if fmagic != WAL_FRAME_MAGIC:
            raise WalVerificationError("wal_corruption", offset, expected_seq, "bad frame magic")
        if ver != WAL_FRAME_VERSION or flags != 0:
            raise WalVerificationError(
                "wal_corruption", offset, expected_seq, "invalid frame version/flags"
            )
        if seq != expected_seq:
            raise WalVerificationError(
                "wal_corruption",
                offset,
                seq,
                f"sequence discontinuity: expected {expected_seq}, found {seq}",
            )
        if frame_prev != prev_hash:
            raise WalVerificationError("wal_corruption", offset, seq, "prev_hash chain mismatch")
        if payload_len > max_frame_payload_bytes:
            raise WalVerificationError(
                "wal_corruption", offset, seq, "payload exceeds max_frame_payload_bytes"
            )

        frame_end = offset + WAL_FRAME_OVERHEAD_BYTES + payload_len
        if frame_end > file_len:
            raise WalVerificationError(
                "wal_corruption", offset, seq, "truncated frame payload/trailer at EOF"
            )

        payload_start = offset + WAL_FRAME_HEADER_BYTES
        payload_end = payload_start + payload_len
        payload = raw[payload_start:payload_end]
        stored_hash = raw[payload_end:frame_end]
        computed_hash = _wal_frame_hash(ver, flags, seq, payload_len, frame_prev, payload)
        if computed_hash != stored_hash:
            raise WalVerificationError("wal_corruption", offset, seq, "SHA-256 frame hash mismatch")

        try:
            env = _loads_strict_json(
                payload, max_bytes=max_frame_payload_bytes, max_depth=max_json_depth
            )
        except ValueError as exc:
            raise WalVerificationError("codec", offset, seq, str(exc)) from exc

        if not isinstance(env, dict) or set(env.keys()) != {"format_version", "event"}:
            raise WalVerificationError("audit_invariant", offset, seq, "invalid envelope keys")
        if type(env["format_version"]) is not int or env["format_version"] != AUDIT_WAL_FORMAT_VERSION:
            raise WalVerificationError(
                "audit_invariant", offset, seq, "unsupported envelope format_version"
            )
        ev = env["event"]
        if not isinstance(ev, dict):
            raise WalVerificationError("audit_invariant", offset, seq, "event must be JSON object")
        req_ev_keys = {"event_id", "kind", "at", "actor", "payload", "signature", "prev"}
        if set(ev.keys()) != req_ev_keys:
            raise WalVerificationError("audit_invariant", offset, seq, "invalid event keys")

        actor = ev["actor"]
        if not isinstance(actor, str) or not actor or actor.strip() != actor or "\x00" in actor:
            raise WalVerificationError("audit_invariant", offset, seq, "invalid actor")
        if type(ev["event_id"]) is not int or ev["event_id"] != seq:
            raise WalVerificationError("audit_invariant", offset, seq, "event_id != seq")
        if ev["prev"] != expected_prev_event:
            raise WalVerificationError("audit_invariant", offset, seq, "event prev mismatch")
        if ev["kind"] not in VALID_EVENT_KINDS:
            raise WalVerificationError("audit_invariant", offset, seq, "unknown AuditEventKind")
        if type(ev["at"]) is not int or ev["at"] < 0 or ev["at"] > MAX_U64:
            raise WalVerificationError("audit_invariant", offset, seq, "invalid timestamp")
        if type(ev["signature"]) is not int or ev["signature"] < 0 or ev["signature"] > MAX_U64:
            raise WalVerificationError("audit_invariant", offset, seq, "invalid signature")
        if not _validate_audit_payload(ev["payload"]):
            raise WalVerificationError("audit_invariant", offset, seq, "invalid audit payload")

        events.append(ev)
        expected_prev_event = seq
        prev_hash = stored_hash
        offset = frame_end
        expected_seq += 1

    return OracleWalReport(
        valid_frames=expected_seq,
        valid_bytes=offset,
        head_hash=prev_hash.hex(),
        events=events,
    )


# ---------------------------------------------------------------------------
# Family 3: Factor & Family Decision Canonical Binary Hashing & Replay
# ---------------------------------------------------------------------------


class _CanonicalHasher:
    """Big-endian domain-separated streaming SHA-256 encoder (Algorithm §1.1)."""

    def __init__(self, domain: bytes) -> None:
        self._h = hashlib.sha256()
        self._h.update(domain)

    def u8(self, value: int) -> None:
        self._h.update(struct.pack(">B", value))

    def u16(self, value: int) -> None:
        self._h.update(struct.pack(">H", value))

    def u64(self, value: int) -> None:
        self._h.update(struct.pack(">Q", value))

    def string(self, value: str) -> None:
        raw = value.encode("utf-8")
        self.u64(len(raw))
        self._h.update(raw)

    def strings(self, values: Sequence[str]) -> None:
        self.u64(len(values))
        for item in values:
            self.string(item)

    def option_string(self, value: str | None) -> None:
        if value is None:
            self.u8(0)
        else:
            self.u8(1)
            self.string(value)

    def option_u16(self, value: int | None) -> None:
        if value is None:
            self.u8(0)
        else:
            self.u8(1)
            self.u16(value)

    def hexdigest(self) -> str:
        return self._h.hexdigest()


def _encode_factor_event_into(h: _CanonicalHasher, event: Mapping[str, Any]) -> None:
    fmt_ver = event["format_version"]
    h.u16(fmt_ver)
    h.string(event["release_id"])
    h.u64(event["sequence"])
    h.option_string(event.get("predecessor_event_id"))
    h.option_string(event.get("value_id"))
    h.option_string(event.get("performance_id"))
    h.option_string(event.get("family_id"))
    h.option_string(event.get("policy_id"))
    h.option_string(event.get("cohort_id"))
    h.option_string(event.get("attempt_id"))
    from_lc = event.get("from_lifecycle")
    h.option_u16(None if from_lc is None else LIFECYCLE_TAGS[from_lc])
    h.u16(LIFECYCLE_TAGS[event["to_lifecycle"]])
    from_fr = event.get("from_freshness")
    h.option_u16(None if from_fr is None else FRESHNESS_TAGS[from_fr])
    h.u16(FRESHNESS_TAGS[event["to_freshness"]])
    h.u16(FACTOR_DECISION_TAGS[event["decision"]])
    rejections = event.get("admission_rejections", ())
    h.u64(len(rejections))
    for rej in rejections:
        h.u16(ADMISSION_REJECTION_RANKS[rej])
    h.strings(event.get("evidence_fingerprints", ()))
    h.string(event["actor"])
    h.string(event["reason"])
    h.u64(event["at_micros"])
    if fmt_ver == 2:
        h.option_string(event.get("phase_one_incomplete_fingerprint"))


def _encode_family_event_into(h: _CanonicalHasher, event: Mapping[str, Any]) -> None:
    h.u16(event["format_version"])
    h.string(event["family_id"])
    h.u64(event["sequence"])
    h.option_string(event.get("predecessor_event_id"))
    h.option_string(event.get("alias_id"))
    h.option_string(event.get("prior_policy_id"))
    h.string(event["policy_id"])
    h.u16(FAMILY_DECISION_TAGS[event["decision"]])
    h.string(event["actor"])
    h.string(event["reason"])
    h.u64(event["at_micros"])


def oracle_factor_decision_digests(event: Mapping[str, Any]) -> tuple[str, str]:
    """Compute bit-exact `(id, deterministic_fingerprint)` SHA-256 hex digests for a factor decision."""
    h_id = _CanonicalHasher(FACTOR_EVENT_ID_DOMAIN)
    _encode_factor_event_into(h_id, event)
    event_id = h_id.hexdigest()

    h_fp = _CanonicalHasher(FACTOR_EVENT_PAYLOAD_DOMAIN)
    h_fp.string(event_id)
    _encode_factor_event_into(h_fp, event)
    fingerprint = h_fp.hexdigest()
    return event_id, fingerprint


def oracle_family_decision_digests(event: Mapping[str, Any]) -> tuple[str, str]:
    """Compute bit-exact `(id, deterministic_fingerprint)` SHA-256 hex digests for a family decision."""
    h_id = _CanonicalHasher(FAMILY_EVENT_ID_DOMAIN)
    _encode_family_event_into(h_id, event)
    event_id = h_id.hexdigest()

    h_fp = _CanonicalHasher(FAMILY_EVENT_PAYLOAD_DOMAIN)
    h_fp.string(event_id)
    _encode_family_event_into(h_fp, event)
    fingerprint = h_fp.hexdigest()
    return event_id, fingerprint


def _validate_factor_event(ev: Mapping[str, Any]) -> None:
    fmt = ev["format_version"]
    if fmt not in (1, 2):
        raise ValueError(f"unsupported factor decision format_version={fmt}")
    if ev["sequence"] < 1 or ev["at_micros"] < 1:
        raise ValueError("sequence and at_micros must be >= 1")
    from_lc = ev.get("from_lifecycle")
    from_fr = ev.get("from_freshness")
    if (from_lc is None) != (from_fr is None):
        raise ValueError("from_lifecycle and from_freshness must be paired")
    if not _is_canonical_text(ev["actor"]) or not _is_canonical_text(ev["reason"]):
        raise ValueError("actor and reason must be non-empty canonical text")

    decision = ev["decision"]
    rejections = list(ev.get("admission_rejections", ()))
    if (decision == "Reject") != bool(rejections):
        raise ValueError("admission_rejections must be non-empty iff decision == Reject")
    prev_rank = 0
    for rej in rejections:
        rank = ADMISSION_REJECTION_RANKS[rej]
        if rank <= prev_rank:
            raise ValueError("admission_rejections must be strictly ascending by rank")
        prev_rank = rank

    ev_fps = list(ev.get("evidence_fingerprints", ()))
    max_fps = 8 if fmt == 1 else 9
    if decision == "Reserve":
        if ev_fps:
            raise ValueError("Reserve event must have empty evidence_fingerprints")
    else:
        if not ev_fps or len(ev_fps) > max_fps:
            raise ValueError("invalid evidence_fingerprints count")
    if len(set(ev_fps)) != len(ev_fps) or not all(_is_sha256_hex(fp) for fp in ev_fps):
        raise ValueError("evidence_fingerprints must be unique 64-char SHA-256 hex digests")

    inc_fp = ev.get("phase_one_incomplete_fingerprint")
    if fmt == 1:
        if inc_fp is not None:
            raise ValueError("v1 factor decision must not carry phase_one_incomplete_fingerprint")
        incomplete = False
    else:
        if (
            inc_fp is None
            or decision != "Reject"
            or ev.get("performance_id") is not None
            or ev.get("cohort_id") is None
            or not _is_sha256_hex(inc_fp)
            or inc_fp not in ev_fps
        ):
            raise ValueError("invalid v2 incomplete Reject payload")
        incomplete = True

    has_admission_evidence = (
        ev.get("value_id") is not None
        and (ev.get("performance_id") is not None or incomplete)
        and ev.get("family_id") is not None
        and ev.get("policy_id") is not None
        and ev.get("attempt_id") is not None
    )
    if (
        decision in {"Register", "Reject", "MarkDue", "Revalidate", "ConfirmValid", "ConfirmDue"}
        and not has_admission_evidence
    ):
        raise ValueError(f"{decision} requires complete admission evidence")

    to_lc = ev["to_lifecycle"]
    to_fr = ev["to_freshness"]
    pred = ev.get("predecessor_event_id")
    if decision == "Reserve":
        if not (
            ev["sequence"] == 1
            and pred is None
            and from_lc is None
            and from_fr is None
            and to_lc == "Candidate"
            and to_fr == "Valid"
        ):
            raise ValueError("invalid Reserve transition")
    elif decision == "Register":
        if not (from_lc == "Candidate" and from_fr == "Valid" and to_lc == "Registered" and to_fr == "Valid"):
            raise ValueError("invalid Register transition")
    elif decision == "Reject":
        if not (from_lc == "Candidate" and from_fr == "Valid" and to_lc == "Rejected" and to_fr == "Valid"):
            raise ValueError("invalid Reject transition")
    elif decision == "MarkDue":
        if not (from_lc == "Registered" and from_fr == "Valid" and to_lc == "Registered" and to_fr == "Due"):
            raise ValueError("invalid MarkDue transition")
    elif decision == "Revalidate":
        if not (from_lc == "Registered" and from_fr == "Due" and to_lc == "Registered" and to_fr == "Valid"):
            raise ValueError("invalid Revalidate transition")
    elif decision == "ConfirmValid":
        if not (from_lc == "Registered" and from_fr == "Valid" and to_lc == "Registered" and to_fr == "Valid"):
            raise ValueError("invalid ConfirmValid transition")
    elif decision == "ConfirmDue":
        if not (from_lc == "Registered" and from_fr == "Due" and to_lc == "Registered" and to_fr == "Due"):
            raise ValueError("invalid ConfirmDue transition")
    elif decision == "Invalidate":
        if not (
            from_lc in {"Candidate", "Registered"}
            and from_fr in {"Valid", "Due"}
            and to_lc == "Invalidated"
            and to_fr == "Invalid"
        ):
            raise ValueError("invalid Invalidate transition")
    elif decision == "Retire":
        if not (
            from_lc == "Registered"
            and from_fr in {"Valid", "Due"}
            and to_lc == "Retired"
            and to_fr == from_fr
        ):
            raise ValueError("invalid Retire transition")
    else:
        raise ValueError(f"unknown FactorDecisionKind {decision!r}")

    exp_id, exp_fp = oracle_factor_decision_digests(ev)
    if ev.get("id") != exp_id or ev.get("deterministic_fingerprint") != exp_fp:
        raise ValueError("factor decision SHA-256 digest mismatch")


@dataclass(frozen=True)
class OracleFactorState:
    release_id: str
    lifecycle: str
    freshness: str
    current_admission_attempt_id: str | None
    last_sequence: int
    last_event_id: str


def oracle_replay_factor_decisions(
    events: Sequence[Mapping[str, Any]],
) -> list[OracleFactorState]:
    """Independently replay factor decision events per Algorithm §1.4 (1-based hash chain)."""
    unique: dict[str, dict[str, Any]] = {}
    for ev in events:
        _validate_factor_event(ev)
        ev_dict = dict(ev)
        eid = ev_dict["id"]
        if eid in unique:
            if unique[eid] != ev_dict:
                raise ValueError(f"conflicting duplicate factor decision id {eid}")
        else:
            unique[eid] = ev_dict

    grouped: dict[str, list[dict[str, Any]]] = {}
    for ev in unique.values():
        grouped.setdefault(ev["release_id"], []).append(ev)

    states: list[OracleFactorState] = []
    for release_id in sorted(grouped.keys()):
        chain = sorted(grouped[release_id], key=lambda e: (e["sequence"], e["id"]))
        lc: str | None = None
        fr: str | None = None
        attempt: str | None = None
        prior_id: str | None = None
        prior_at = 0
        for idx, ev in enumerate(chain):
            expected_seq = idx + 1
            if ev["sequence"] != expected_seq:
                raise ValueError(
                    f"sequence discontinuity for {release_id}: expected {expected_seq}, got {ev['sequence']}"
                )
            if ev.get("predecessor_event_id") != prior_id:
                raise ValueError("predecessor_event_id mismatch")
            if ev["at_micros"] < prior_at:
                raise ValueError("timestamp regression in factor decision chain")
            if ev.get("from_lifecycle") != lc or ev.get("from_freshness") != fr:
                raise ValueError("state continuity mismatch")

            lc = ev["to_lifecycle"]
            fr = ev["to_freshness"]
            dec = ev["decision"]
            if dec in {"Reserve", "Reject"}:
                attempt = None
            elif dec in {"Register", "Revalidate", "ConfirmValid", "ConfirmDue"}:
                attempt = ev.get("attempt_id")
            # MarkDue / Invalidate / Retire preserve prior attempt.

            prior_id = ev["id"]
            prior_at = ev["at_micros"]

        assert lc is not None and fr is not None and prior_id is not None
        states.append(
            OracleFactorState(
                release_id=release_id,
                lifecycle=lc,
                freshness=fr,
                current_admission_attempt_id=attempt,
                last_sequence=len(chain),
                last_event_id=prior_id,
            )
        )
    return states


def oracle_replay_family_decisions(
    events: Sequence[Mapping[str, Any]],
) -> list[tuple[str, str]]:
    """Independently replay family decision events returning sorted `(family_id, current_policy_id)`."""
    unique: dict[str, dict[str, Any]] = {}
    for ev in events:
        if ev["format_version"] != 1 or ev["sequence"] < 1 or ev["at_micros"] < 1:
            raise ValueError("invalid family decision header")
        if not _is_canonical_text(ev["actor"]) or not _is_canonical_text(ev["reason"]):
            raise ValueError("invalid actor or reason")
        dec = ev["decision"]
        if dec == "Create":
            if ev["sequence"] != 1 or ev.get("predecessor_event_id") is not None:
                raise ValueError("Create must be seq=1 with pred=None")
            if ev.get("alias_id") is not None or ev.get("prior_policy_id") is not None:
                raise ValueError("Create must have alias_id=None and prior_policy_id=None")
        elif dec == "AddAlias":
            if ev["sequence"] < 2 or ev.get("predecessor_event_id") is None:
                raise ValueError("AddAlias requires seq >= 2 and predecessor")
            if ev.get("alias_id") is None or ev.get("prior_policy_id") != ev["policy_id"]:
                raise ValueError("AddAlias requires alias_id and unchanged policy")
        elif dec == "RevisePolicy":
            if ev["sequence"] < 2 or ev.get("predecessor_event_id") is None:
                raise ValueError("RevisePolicy requires seq >= 2 and predecessor")
            if (
                ev.get("alias_id") is not None
                or ev.get("prior_policy_id") is None
                or ev.get("prior_policy_id") == ev["policy_id"]
            ):
                raise ValueError("RevisePolicy requires distinct prior_policy_id and alias_id=None")
        else:
            raise ValueError(f"unknown FamilyDecisionKind {dec!r}")

        exp_id, exp_fp = oracle_family_decision_digests(ev)
        if ev.get("id") != exp_id or ev.get("deterministic_fingerprint") != exp_fp:
            raise ValueError("family decision SHA-256 digest mismatch")

        ev_dict = dict(ev)
        eid = ev_dict["id"]
        if eid in unique:
            if unique[eid] != ev_dict:
                raise ValueError(f"conflicting duplicate family decision id {eid}")
        else:
            unique[eid] = ev_dict

    grouped: dict[str, list[dict[str, Any]]] = {}
    for ev in unique.values():
        grouped.setdefault(ev["family_id"], []).append(ev)

    out: list[tuple[str, str]] = []
    for fam_id in sorted(grouped.keys()):
        chain = sorted(grouped[fam_id], key=lambda e: (e["sequence"], e["id"]))
        current_policy: str | None = None
        prior_id: str | None = None
        prior_at = 0
        for idx, ev in enumerate(chain):
            if ev["sequence"] != idx + 1:
                raise ValueError("family sequence discontinuity")
            if ev.get("predecessor_event_id") != prior_id:
                raise ValueError("family predecessor mismatch")
            if ev["at_micros"] < prior_at:
                raise ValueError("family timestamp regression")
            dec = ev["decision"]
            if dec == "Create":
                if current_policy is not None:
                    raise ValueError("duplicate Create")
                current_policy = ev["policy_id"]
            elif dec == "AddAlias":
                if current_policy != ev["policy_id"] or ev.get("prior_policy_id") != current_policy:
                    raise ValueError("AddAlias policy mismatch")
            elif dec == "RevisePolicy":
                if ev.get("prior_policy_id") != current_policy:
                    raise ValueError("RevisePolicy prior_policy mismatch")
                current_policy = ev["policy_id"]
            prior_id = ev["id"]
            prior_at = ev["at_micros"]
        assert current_policy is not None
        out.append((fam_id, current_policy))
    return out


# ---------------------------------------------------------------------------
# Family 4: UTC Calendar-Day Coverage (DEBT-044) & Exchange F-14 Evidence
# ---------------------------------------------------------------------------


def oracle_utc_covers(start_days: int, end_days: int, at_micros: int) -> bool:
    """Independently project `at_micros` to UTC civil date and check `[start_days, end_days]`."""
    if start_days > end_days or at_micros < 0 or at_micros > MAX_I64:
        return False
    try:
        day = datetime.datetime.fromtimestamp(
            at_micros // 1_000_000, tz=datetime.UTC
        ).date()
        start = EPOCH_DATE + datetime.timedelta(days=start_days)
        end = EPOCH_DATE + datetime.timedelta(days=end_days)
    except (OverflowError, OSError, ValueError):
        return False
    return start <= day <= end


def oracle_exchange_approval_ok(entry: Mapping[str, Any]) -> bool:
    """Independently validate F-14 dual-control exchange approval evidence."""
    kind = entry.get("kind")
    if kind in ("Publish", "Pull"):
        return True
    if kind != "Approval":
        return False

    actor = entry.get("actor")
    if not isinstance(actor, str) or not actor or actor.strip() != actor:
        return False

    evidence = entry.get("evidence")
    if not isinstance(evidence, str):
        return False

    try:
        parsed = _loads_strict_json(
            evidence,
            max_bytes=DEFAULT_AUDIT_MAX_FRAME_BYTES,
            max_depth=DEFAULT_AUDIT_MAX_JSON_DEPTH,
        )
    except ValueError:
        return False

    if not isinstance(parsed, dict):
        return False

    required_str_keys = ("fingerprint_ref", "release_diff_summary", "gate_conclusion_ref")
    for key in required_str_keys:
        val = parsed.get(key)
        if not isinstance(val, str) or not val.strip():
            return False

    approver = parsed.get("approver")
    at_val = parsed.get("at")
    entry_at = entry.get("at")
    if approver != actor:
        return False
    return type(at_val) is int and type(entry_at) is int and at_val == entry_at
