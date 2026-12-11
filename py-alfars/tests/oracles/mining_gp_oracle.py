"""Independent stdlib-only pure-Python reference oracle for L3 ``alfars-mine`` (ADR-019).

Hard independence contract (``docs/developer/algorithms/l3/alfars-mine/gp-similarity-dedup-and-oracle.md`` §5):
- Imports strictly Python standard library modules ONLY:
  ``dataclasses``, ``hashlib``, ``json``, ``math``, ``struct``, ``typing``.
- ZERO ``alfars`` imports, ZERO ``numpy``/``scipy``/``pandas``/``polars``/``pyarrow`` or any other
  third-party package (verified hermetically under ``sys.meta_path`` import blocker in CI).
- Implements all 5 independent verification families from first principles:
  1. ``oracle_xorshift64_star`` & ``oracle_derive_gp_seed`` (plus ``oracle_gp_execution_decl``)
  2. ``oracle_mine_request_fingerprint`` & ``oracle_plan_mine_allocation``
  3. ``oracle_validate_mine_grammar`` (independent lexer + recursive-descent parser)
  4. ``oracle_numeric_equivalence_cluster`` & ``oracle_rank_shortlist`` (with ``oracle_pearson_corr_opt`` & ``oracle_rank_ic``)
  5. ``oracle_resolve_recommended_expressions`` & ``oracle_provider_checkpoint_state_machine``
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Constants & Canonical Framed SHA-256 Helpers
# ---------------------------------------------------------------------------

MASK64: int = (1 << 64) - 1
U64_MAX: int = MASK64
XORSHIFT_ZERO_FALLBACK: int = 0x9E37_79B9_7F4A_7C15
XORSHIFT_MULTIPLIER: int = 0x2545_F491_4F6C_DD1D

MAX_MINE_EXPR_DEPTH: int = 6
OWNER_BASE_BYTES: int = 64 * 1024
SECRET_BOUND_BYTES: int = 16 * 1024
JSON_CELL_BOUND_BYTES: int = 96
MAX_RESPONSE_BYTES: int = 1_048_576
DEFAULT_SIMILARITY_THRESHOLD: float = 0.95

# Built-in platform operator schemas: name -> tuple of (is_parameter, optional)
# Used independently by Families 2 and 3 when callers do not pass custom schemas.
DEFAULT_OPERATOR_SCHEMAS: dict[str, tuple[tuple[bool, bool], ...]] = {
    # Binary elementwise
    "add": ((False, False), (False, False)),
    "sub": ((False, False), (False, False)),
    "mul": ((False, False), (False, False)),
    "div": ((False, False), (False, False)),
    "pow": ((False, False), (False, False)),
    "power": ((False, False), (False, False)),
    "min": ((False, False), (False, False)),
    "max": ((False, False), (False, False)),
    "gt": ((False, False), (False, False)),
    "ge": ((False, False), (False, False)),
    "lt": ((False, False), (False, False)),
    "le": ((False, False), (False, False)),
    "eq": ((False, False), (False, False)),
    "ne": ((False, False), (False, False)),
    "and": ((False, False), (False, False)),
    "or": ((False, False), (False, False)),
    # Unary elementwise & cross-sectional
    "neg": ((False, False),),
    "abs": ((False, False),),
    "sign": ((False, False),),
    "log": ((False, False),),
    "log10": ((False, False),),
    "exp": ((False, False),),
    "sqrt": ((False, False),),
    "not": ((False, False),),
    "cs_rank": ((False, False),),
    "cs_zscore": ((False, False),),
    "cs_demean": ((False, False),),
    "cs_scale": ((False, False),),
    # Rolling with optional min_samples
    "ts_mean": ((False, False), (True, False), (True, True)),
    "ts_sum": ((False, False), (True, False), (True, True)),
    "ts_std": ((False, False), (True, False), (True, True)),
    "ts_max": ((False, False), (True, False), (True, True)),
    "ts_min": ((False, False), (True, False), (True, True)),
    "ts_rank": ((False, False), (True, False), (True, True)),
    "ts_product": ((False, False), (True, False), (True, True)),
    "ts_slope": ((False, False), (True, False), (True, True)),
    "ts_decay_linear": ((False, False), (True, False), (True, True)),
    "ts_wma": ((False, False), (True, False), (True, True)),
    # Rolling without min_samples
    "ts_count": ((False, False), (True, False)),
    "ts_delta": ((False, False), (True, False)),
    "ts_delay": ((False, False), (True, False)),
    "ts_rsquare": ((False, False), (True, False)),
    "ts_resi": ((False, False), (True, False)),
    # Pairwise rolling
    "ts_corr": ((False, False), (False, False), (True, False)),
    "ts_cov": ((False, False), (False, False), (True, False)),
    "returns": ((False, False), (True, True)),
}

OPERATOR_ALIASES: dict[str, str] = {
    "rank": "cs_rank",
    "zscore": "cs_zscore",
    "delay": "ts_delay",
    "ts_abs": "abs",
    "ts_log": "log",
    "pow1": "power",
    "ts_less": "min",
    "ts_greater": "max",
}


def oracle_compact_json_bytes(value: Any) -> bytes:
    """Serialize *value* as compact UTF-8 JSON matching ``serde_json::to_vec``."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode(
        "utf-8"
    )


def oracle_framed_sha256(domain: bytes, payload: bytes) -> str:
    """Compute ``SHA256(domain || be64(len(payload)) || payload)`` as 64-char lowercase hex."""
    return hashlib.sha256(domain + struct.pack(">Q", len(payload)) + payload).hexdigest()


def oracle_framed_sha256_json(domain: bytes, value: Any) -> str:
    """Compute length-prefixed domain-separated SHA-256 over compact JSON of *value*."""
    return oracle_framed_sha256(domain, oracle_compact_json_bytes(value))


def oracle_civil_to_days(iso_date: str) -> int:
    """Convert ``YYYY-MM-DD`` Gregorian date to days since 1970-01-01 (Howard Hinnant algorithm)."""
    parts = iso_date.split("-")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        raise ValueError(f"invalid ISO date: {iso_date!r}")
    y, m, d = int(parts[0]), int(parts[1]), int(parts[2])
    if not (1 <= m <= 12 and 1 <= d <= 31):
        raise ValueError(f"out-of-range ISO date: {iso_date!r}")
    y -= 1 if m <= 2 else 0
    era = (y if y >= 0 else y - 399) // 400
    yoe = y - era * 400
    doy = (153 * (m + (-3 if m > 2 else 9)) + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    days = era * 146097 + doe - 719468
    if days < 0:
        raise ValueError(f"date precedes Unix epoch: {iso_date!r}")
    return days


# ---------------------------------------------------------------------------
# Family 1: xorshift64* PRNG, GP Seed Derivation & Budget Partition
# ---------------------------------------------------------------------------


def oracle_xorshift64_star(state: int, count: int = 1) -> tuple[list[int], int]:
    """Advance ``xorshift64*`` *count* steps from *state* with zero-state guard.

    Returns ``(outputs, next_state)`` where each output is an unsigned 64-bit integer.
    """
    if count < 0:
        raise ValueError("count must be >= 0")
    s = state & MASK64
    outputs: list[int] = []
    for _ in range(count):
        x = XORSHIFT_ZERO_FALLBACK if s == 0 else s
        x ^= (x >> 12) & MASK64
        x ^= (x << 25) & MASK64
        x ^= (x >> 27) & MASK64
        s = x & MASK64
        outputs.append((s * XORSHIFT_MULTIPLIER) & MASK64)
    return outputs, s


def oracle_derive_gp_seed(
    request_fp: str,
    train_fp: str,
    val_fp: str,
    cutoff_micros: int,
    generation: int,
) -> int:
    """Derive 64-bit big-endian GP seed over domain ``b'alfars.mine-gp-seed\\0'``."""
    raw = oracle_compact_json_bytes([request_fp, train_fp, val_fp, cutoff_micros, generation])
    digest = hashlib.sha256(b"alfars.mine-gp-seed\x00" + struct.pack(">Q", len(raw)) + raw).digest()
    return struct.unpack(">Q", digest[:8])[0]


def oracle_gp_execution_decl(budget: int) -> dict[str, int]:
    """Compute exact GP budget partition ``(population_size, max_generations, elitism)``."""
    if isinstance(budget, bool) or not isinstance(budget, int) or not (6 <= budget <= 4096):
        raise ValueError(f"budget must be in 6..=4096, got {budget!r}")
    population = min(50, budget // 2)
    if population < 2:
        raise ValueError("budget too small for population >= 2")
    generations = max(1, (budget - population) // population)
    elitism = min(2, population - 1)
    return {
        "population_size": population,
        "max_generations": generations,
        "elitism": elitism,
        "max_depth": MAX_MINE_EXPR_DEPTH,
        "tournament_size": 3,
        "stall_generations": 5,
    }


# ---------------------------------------------------------------------------
# Family 2: Canonical MineRunRequest Fingerprint & 5-Stage Allocation Preflight
# ---------------------------------------------------------------------------


def _checked_u64(value: int, context: str = "Mine allocation accounting overflow") -> int:
    if value < 0 or value > U64_MAX:
        raise OverflowError(context)
    return value


def _u64_add(a: int, b: int) -> int:
    return _checked_u64(a + b)


def _u64_mul(a: int, b: int) -> int:
    return _checked_u64(a * b)


def _u64_sum(values: Sequence[int]) -> int:
    total = 0
    for v in values:
        total = _u64_add(total, v)
    return total


def _normalize_date_range(raw: Any, name: str) -> dict[str, int]:
    if isinstance(raw, Mapping):
        start, end = raw["start"], raw["end"]
    elif isinstance(raw, (tuple, list)) and len(raw) == 2:
        start = oracle_civil_to_days(raw[0]) if isinstance(raw[0], str) else raw[0]
        end = oracle_civil_to_days(raw[1]) if isinstance(raw[1], str) else raw[1]
    else:
        raise ValueError(f"invalid {name} date range: {raw!r}")
    if (
        isinstance(start, bool)
        or isinstance(end, bool)
        or not isinstance(start, int)
        or not isinstance(end, int)
        or start < 0
        or end < start
    ):
        raise ValueError(f"invalid {name} date range bounds: ({start}, {end})")
    return {"start": start, "end": end}


def _validate_external_decl(decl: Mapping[str, Any], budget: int) -> dict[str, Any]:
    provider = decl["provider"]
    model = decl["model"]
    request_template = decl["request_template"]
    max_candidates = decl["max_candidates"]
    timeout_micros = decl["timeout_micros"]
    temperature = decl["temperature"]
    max_tokens = decl["max_tokens"]
    max_response_bytes = decl["max_response_bytes"]
    endpoint = decl["endpoint"]
    api_key_file = decl["api_key_file"]

    allowed_provider = set("abcdefghijklmnopqrstuvwxyz0123456789_-")
    valid_provider = (
        isinstance(provider, str)
        and 1 <= len(provider) <= 64
        and all(ch in allowed_provider for ch in provider)
    )
    valid_url = (
        isinstance(endpoint, str)
        and endpoint.startswith("https://")
        and "@" not in endpoint.split("/", 3)[2]
        and "?" not in endpoint
        and "#" not in endpoint
        and endpoint.endswith("/chat/completions")
        and len(endpoint.split("/", 3)[2]) > 0
    )
    valid_key_path = (
        isinstance(api_key_file, str)
        and len(api_key_file.strip()) > 0
        and len(api_key_file) <= 4096
        and "\x00" not in api_key_file
        and api_key_file.startswith(("/", "~/"))
        and ".." not in api_key_file.split("/")
    )
    if not (
        valid_provider
        and isinstance(model, str)
        and 1 <= len(model.strip())
        and len(model) <= 128
        and isinstance(request_template, str)
        and 1 <= len(request_template.strip())
        and len(request_template) <= 16_384
        and isinstance(max_candidates, int)
        and not isinstance(max_candidates, bool)
        and max_candidates >= 1
        and isinstance(timeout_micros, int)
        and not isinstance(timeout_micros, bool)
        and timeout_micros >= 1
        and isinstance(temperature, (int, float))
        and not isinstance(temperature, bool)
        and math.isfinite(float(temperature))
        and 0.0 <= float(temperature) <= 2.0
        and isinstance(max_tokens, int)
        and not isinstance(max_tokens, bool)
        and max_tokens >= 1
        and isinstance(max_response_bytes, int)
        and not isinstance(max_response_bytes, bool)
        and 1 <= max_response_bytes <= MAX_RESPONSE_BYTES
        and valid_url
        and valid_key_path
    ):
        raise ValueError("invalid external Mine model declaration")
    if max_candidates > 16 or max_candidates > budget // 2:
        raise ValueError("external Mine candidate bound exceeds the request budget")

    return {
        "provider": provider,
        "model": model,
        "request_template": request_template,
        "max_candidates": max_candidates,
        "timeout_micros": timeout_micros,
        "temperature": float(temperature),
        "max_tokens": max_tokens,
        "max_response_bytes": max_response_bytes,
        "endpoint": endpoint,
        "api_key_file": api_key_file,
    }


def _canonicalize_and_validate_request(request_dict: Mapping[str, Any]) -> dict[str, Any]:
    objective = request_dict["objective"]
    universe = list(request_dict["universe"])
    operators = list(request_dict["operators"])
    fields = list(request_dict["fields"])
    train = _normalize_date_range(request_dict["train"], "train")
    validation = _normalize_date_range(request_dict["validation"], "validation")
    raw_test = request_dict.get("test")
    test = None if raw_test is None else _normalize_date_range(raw_test, "test")
    budget = request_dict["budget"]
    max_alloc = request_dict["max_task_allocation_bytes"]
    source_raw = request_dict["source"]

    if (
        objective != "rank_ic"
        or not universe
        or not operators
        or not fields
        or isinstance(budget, bool)
        or not isinstance(budget, int)
        or not (6 <= budget <= 4096)
        or isinstance(max_alloc, bool)
        or not isinstance(max_alloc, int)
        or max_alloc <= 0
        or max_alloc > U64_MAX
        or any(isinstance(u, bool) or not isinstance(u, int) or u <= 0 for u in universe)
        or any(universe[i] >= universe[i + 1] for i in range(len(universe) - 1))
        or len(set(operators)) != len(operators)
        or len(set(fields)) != len(fields)
        or any(not isinstance(op, str) or not op.strip() for op in operators)
        or any(not isinstance(f, str) or not f.strip() for f in fields)
        or train["end"] >= validation["start"]
        or (test is not None and validation["end"] >= test["start"])
    ):
        raise ValueError("invalid MineRun request")

    if source_raw == "Gp" or source_raw == "gp":
        canonical_source: Any = "Gp"
    elif isinstance(source_raw, Mapping) and "ExternalModel" in source_raw:
        canonical_source = {
            "ExternalModel": _validate_external_decl(source_raw["ExternalModel"], budget)
        }
    else:
        raise ValueError(f"invalid MineRun source: {source_raw!r}")

    return {
        "objective": objective,
        "universe": universe,
        "operators": operators,
        "fields": fields,
        "train": train,
        "validation": validation,
        "test": test,
        "budget": budget,
        "max_task_allocation_bytes": max_alloc,
        "source": canonical_source,
    }


def oracle_mine_request_fingerprint(request_dict: Mapping[str, Any]) -> str:
    """Validate *request_dict* and return its canonical SHA-256 fingerprint (64 lowercase hex)."""
    canonical = _canonicalize_and_validate_request(request_dict)
    raw = oracle_compact_json_bytes(canonical)
    return oracle_framed_sha256(b"alfars.mine-run-request\x00", raw)


def _oracle_max_expression_bytes(
    fields: Sequence[str],
    operators: Sequence[str],
    operator_schemas: Mapping[str, Sequence[tuple[bool, bool]]],
) -> int:
    current = 0
    for field_name in fields:
        current = max(current, _u64_add(3, len(field_name.encode("utf-8"))))
    for _ in range(1, MAX_MINE_EXPR_DEPTH):
        nxt = current
        for name in operators:
            canonical_name = OPERATOR_ALIASES.get(name, name)
            if canonical_name not in operator_schemas:
                raise ValueError(f"unknown Mine operator {name!r}")
            schema = operator_schemas[canonical_name]
            rendered = _u64_add(len(name.encode("utf-8")), 2)
            for ordinal, (is_param, _optional) in enumerate(schema):
                if ordinal > 0:
                    rendered = _u64_add(rendered, 2)
                rendered = _u64_add(rendered, 4 if is_param else current)
            nxt = max(nxt, rendered)
        current = nxt
    return current


def oracle_plan_mine_allocation(
    request_dict: Mapping[str, Any],
    operator_schemas: Mapping[str, Sequence[tuple[bool, bool]]] | None = None,
    external_body_bytes: int | None = None,
    *,
    wire_cell_bytes: int = 9,
    candidate_score_bytes: int = 320,
    string_bytes: int = 24,
) -> dict[str, Any]:
    """Independently compute the 5-stage checked peak-byte allocation plan.

    Parameters ``wire_cell_bytes``, ``candidate_score_bytes``, and ``string_bytes`` capture
    target-ABI Rust ``size_of`` constants so exact 0-byte parity can be verified across targets.
    """
    canonical = _canonicalize_and_validate_request(request_dict)
    schemas = DEFAULT_OPERATOR_SCHEMAS if operator_schemas is None else operator_schemas

    train_days = _u64_add(_checked_u64(canonical["train"]["end"] - canonical["train"]["start"]), 1)
    val_days = _u64_add(
        _checked_u64(canonical["validation"]["end"] - canonical["validation"]["start"]), 1
    )
    max_days = max(train_days, val_days)
    instruments = len(canonical["universe"])
    candidate_fields = len(canonical["fields"])
    candidate_cells = _u64_mul(_u64_mul(max_days, instruments), candidate_fields)
    label_cells = _u64_mul(_u64_mul(max_days, instruments), 2)
    all_cells = _u64_add(candidate_cells, label_cells)
    axes = _u64_add(_u64_mul(max_days, 8), _u64_mul(instruments, 8))

    declaration_bytes = 0
    for val in (*canonical["fields"], *canonical["operators"]):
        declaration_bytes = _u64_add(declaration_bytes, len(val.encode("utf-8")))

    encoded = oracle_compact_json_bytes(canonical)
    cap_digits = len(str(canonical["max_task_allocation_bytes"]))
    request_bytes = _u64_add(_checked_u64(len(encoded) - cap_digits), 20)

    phase_typed_peak = _u64_sum(
        [
            _u64_mul(_u64_mul(all_cells, wire_cell_bytes), 2),
            _u64_mul(axes, 6),
            _u64_mul(_u64_mul(max_days, instruments), 17),
            _u64_mul(label_cells, 24),
            _u64_mul(declaration_bytes, 8),
            OWNER_BASE_BYTES,
        ]
    )
    phase_owner_bytes = _u64_sum(
        [
            _u64_mul(all_cells, JSON_CELL_BOUND_BYTES),
            _u64_mul(axes, 32),
            _u64_mul(declaration_bytes, 8),
            request_bytes,
            OWNER_BASE_BYTES,
        ]
    )
    capture_peak = _u64_sum([phase_typed_peak, _u64_mul(phase_owner_bytes, 2)])
    checkpoint_peak = _u64_sum(
        [
            _u64_mul(phase_typed_peak, 2),
            _u64_mul(phase_owner_bytes, 4),
            _u64_mul(request_bytes, 4),
            OWNER_BASE_BYTES,
        ]
    )

    expr_bytes = _oracle_max_expression_bytes(
        canonical["fields"], canonical["operators"], schemas
    )
    candidate_owner_bytes = _u64_sum([candidate_score_bytes, _u64_mul(expr_bytes, 8), 4096])
    budget = canonical["budget"]
    population = min(50, budget // 2)
    gp_search_peak = _u64_sum(
        [
            _u64_mul(phase_typed_peak, 2),
            _u64_mul(candidate_owner_bytes, _u64_add(budget, population)),
            _u64_mul(phase_owner_bytes, 2),
            OWNER_BASE_BYTES,
        ]
    )

    source = canonical["source"]
    if source == "Gp":
        ext_cfg_bytes = 0
        ext_cands = 0
        resp_bytes = 0
        source_label = "gp"
        gp_plan = oracle_gp_execution_decl(budget)
        gp_pop: int | None = gp_plan["population_size"]
        gp_gens: int | None = gp_plan["max_generations"]
    else:
        decl = source["ExternalModel"]
        ext_cfg_bytes = _u64_sum(
            [
                len(decl["provider"].encode("utf-8")),
                len(decl["model"].encode("utf-8")),
                len(decl["request_template"].encode("utf-8")),
                len(decl["endpoint"].encode("utf-8")),
                len(decl["api_key_file"].encode("utf-8")),
            ]
        )
        ext_cands = decl["max_candidates"]
        resp_bytes = decl["max_response_bytes"]
        source_label = "external_model"
        gp_pop = None
        gp_gens = None

    body_bytes = 0 if external_body_bytes is None else _checked_u64(external_body_bytes)
    external_source_peak = _u64_sum(
        [
            _u64_mul(body_bytes, 2),
            _u64_mul(resp_bytes, 4),
            _u64_mul(candidate_owner_bytes, ext_cands),
            _u64_mul(ext_cfg_bytes, 8),
            0 if ext_cands == 0 else SECRET_BOUND_BYTES,
            OWNER_BASE_BYTES,
        ]
    )
    external_checkpoint_peak = _u64_sum(
        [
            _u64_mul(external_source_peak, 2),
            _u64_mul(request_bytes, 2),
            OWNER_BASE_BYTES,
        ]
    )
    string_slot = _u64_add(string_bytes, 256)
    publication_peak = _u64_sum(
        [
            _u64_mul(phase_owner_bytes, 2),
            _u64_mul(candidate_owner_bytes, budget),
            _u64_mul(candidate_owner_bytes, budget),
            external_source_peak,
            _u64_mul(string_slot, 4),
            OWNER_BASE_BYTES,
        ]
    )

    stages = {
        "capture": capture_peak,
        "checkpoint": checkpoint_peak,
        "gp_search": gp_search_peak,
        "external_checkpoint": external_checkpoint_peak,
        "publication": publication_peak,
    }
    planned_peak_bytes = max(stages.values())
    max_alloc = canonical["max_task_allocation_bytes"]
    if planned_peak_bytes > max_alloc:
        raise MemoryError(
            f"Mine requires {planned_peak_bytes} planned bytes, "
            f"max_task_allocation_bytes is {max_alloc}"
        )

    return {
        "planned_peak_bytes": planned_peak_bytes,
        "max_task_allocation_bytes": max_alloc,
        "headroom_bytes": max_alloc - planned_peak_bytes,
        "budget": budget,
        "source": source_label,
        "request_fingerprint": oracle_framed_sha256(b"alfars.mine-run-request\x00", encoded),
        "gp_population_size": gp_pop,
        "gp_max_generations": gp_gens,
        "stages": stages,
        "expression_bytes": expr_bytes,
        "candidate_owner_bytes": candidate_owner_bytes,
    }


# ---------------------------------------------------------------------------
# Family 3: Independent Expression Grammar Parser & Admission Validator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Tok:
    kind: str
    value: str


class _GrammarParseError(ValueError):
    pass


def _tokenize_expr(source: str) -> list[_Tok]:
    tokens: list[_Tok] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        if ch.isspace():
            i += 1
            continue
        if ch in "(),":
            tokens.append(_Tok(ch, ch))
            i += 1
            continue
        if ch in "+-*/^":
            tokens.append(_Tok("OP", ch))
            i += 1
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and source[i + 1].isdigit()):
            start = i
            has_dot = False
            while i < n and (source[i].isdigit() or (source[i] == "." and not has_dot)):
                if source[i] == ".":
                    has_dot = True
                i += 1
            # Reject field frequency prefixes like `1d:close` as numbers — backtrack to IDENT!
            if i < n and (source[i].isalpha() or source[i] == "_"):
                while i < n and (source[i].isalnum() or source[i] in "_:"):
                    i += 1
                tokens.append(_Tok("IDENT", source[start:i]))
            else:
                tokens.append(_Tok("FLOAT" if has_dot else "INT", source[start:i]))
            continue
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (source[i].isalnum() or source[i] in "_:"):
                i += 1
            tokens.append(_Tok("IDENT", source[start:i]))
            continue
        raise _GrammarParseError(f"unexpected character {ch!r}")
    return tokens


@dataclass(frozen=True)
class _ParsedNode:
    kind: str  # "INT" | "FLOAT" | "FIELD" | "CALL"
    name: str
    args: tuple[_ParsedNode, ...] = ()

    def depth(self) -> int:
        if not self.args:
            return 1
        return 1 + max(arg.depth() for arg in self.args)


class _ExprParser:
    def __init__(
        self,
        tokens: list[_Tok],
        schemas: Mapping[str, Sequence[tuple[bool, bool]]],
    ) -> None:
        self._tokens = tokens
        self._pos = 0
        self._schemas = schemas

    def _peek(self) -> _Tok | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _consume(self, expected_kind: str | None = None) -> _Tok:
        tok = self._peek()
        if tok is None:
            raise _GrammarParseError("unexpected end of expression")
        if expected_kind is not None and tok.kind != expected_kind:
            raise _GrammarParseError(f"expected {expected_kind}, got {tok.kind}")
        self._pos += 1
        return tok

    def parse(self) -> _ParsedNode:
        if not self._tokens:
            raise _GrammarParseError("empty expression")
        node = self._parse_add_sub()
        if self._pos != len(self._tokens):
            raise _GrammarParseError(f"trailing token {self._tokens[self._pos]!r}")
        return node

    def _parse_add_sub(self) -> _ParsedNode:
        left = self._parse_mul_div()
        while (tok := self._peek()) is not None and tok.kind == "OP" and tok.value in ("+", "-"):
            self._consume("OP")
            right = self._parse_mul_div()
            op = "add" if tok.value == "+" else "sub"
            left = _ParsedNode("CALL", op, (left, right))
        return left

    def _parse_mul_div(self) -> _ParsedNode:
        left = self._parse_pow()
        while (tok := self._peek()) is not None and tok.kind == "OP" and tok.value in ("*", "/"):
            self._consume("OP")
            right = self._parse_pow()
            op = "mul" if tok.value == "*" else "div"
            left = _ParsedNode("CALL", op, (left, right))
        return left

    def _parse_pow(self) -> _ParsedNode:
        base = self._parse_unary()
        tok = self._peek()
        if tok is not None and tok.kind == "OP" and tok.value == "^":
            self._consume("OP")
            exp = self._parse_pow()
            return _ParsedNode("CALL", "pow", (base, exp))
        return base

    def _parse_unary(self) -> _ParsedNode:
        tok = self._peek()
        if tok is not None and tok.kind == "OP" and tok.value in ("-", "+"):
            self._consume("OP")
            operand = self._parse_unary()
            if tok.value == "-":
                if operand.kind == "INT":
                    return _ParsedNode("INT", f"-{operand.name}")
                if operand.kind == "FLOAT":
                    return _ParsedNode("FLOAT", f"-{operand.name}")
                return _ParsedNode("CALL", "neg", (operand,))
            return operand
        return self._parse_primary()

    def _parse_primary(self) -> _ParsedNode:
        tok = self._consume()
        if tok.kind == "(":
            inner = self._parse_add_sub()
            self._consume(")")
            return inner
        if tok.kind in ("INT", "FLOAT"):
            return _ParsedNode(tok.kind, tok.value)
        if tok.kind == "IDENT":
            nxt = self._peek()
            if nxt is not None and nxt.kind == "(":
                self._consume("(")
                args: list[_ParsedNode] = []
                if self._peek() is not None and self._peek().kind != ")":  # type: ignore[union-attr]
                    args.append(self._parse_add_sub())
                    while self._peek() is not None and self._peek().kind == ",":  # type: ignore[union-attr]
                        self._consume(",")
                        args.append(self._parse_add_sub())
                self._consume(")")
                op_name = OPERATOR_ALIASES.get(tok.value, tok.value)
                if op_name not in self._schemas:
                    raise _GrammarParseError(f"unknown operator {tok.value!r}")
                schema = self._schemas[op_name]
                min_args = sum(1 for _, opt in schema if not opt)
                max_args = len(schema)
                if not (min_args <= len(args) <= max_args):
                    raise _GrammarParseError(
                        f"operator {op_name!r} expects {min_args}..={max_args} args, got {len(args)}"
                    )
                for arg_node, (is_param, _) in zip(args, schema):
                    if is_param and (arg_node.kind != "INT" or int(arg_node.name) <= 0):
                        raise _GrammarParseError(
                            f"operator {op_name!r} parameter must be positive int"
                        )
                return _ParsedNode("CALL", op_name, tuple(args))
            # Bare or frequency-prefixed column field (`1d:close` or `close`)
            if ":" in tok.value:
                parts = tok.value.split(":")
                if len(parts) != 2 or not parts[0] or not parts[1]:
                    raise _GrammarParseError(f"malformed qualified field {tok.value!r}")
                freq, base = parts[0], parts[1]
                if freq not in ("1d", "1q", "1h", "8h", "5m", "1m", "tick"):
                    raise _GrammarParseError(f"unsupported frequency {freq!r}")
                if not (base[0].isalpha() or base[0] == "_"):
                    raise _GrammarParseError(f"malformed field name {base!r}")
                return _ParsedNode("FIELD", base)
            if not (tok.value[0].isalpha() or tok.value[0] == "_"):
                raise _GrammarParseError(f"malformed field name {tok.value!r}")
            return _ParsedNode("FIELD", tok.value)
        raise _GrammarParseError(f"unexpected token {tok!r}")


def _collect_ops_and_fields(node: _ParsedNode, ops: set[str], fields: set[str]) -> None:
    if node.kind == "CALL":
        ops.add(node.name)
        for arg in node.args:
            _collect_ops_and_fields(arg, ops, fields)
    elif node.kind == "FIELD":
        fields.add(node.name)


def oracle_validate_mine_grammar(
    expression: str,
    allowed_operators: Sequence[str],
    allowed_fields: Sequence[str],
    max_depth: int = MAX_MINE_EXPR_DEPTH,
    *,
    operator_schemas: Mapping[str, Sequence[tuple[bool, bool]]] | None = None,
) -> dict[str, Any]:
    """Independently validate expression syntax, operator closure, field closure, and depth bound.

    Returns ``{admitted, rejection_reason, depth, operators_used, fields_used}`` enforcing exact
    precedence: ``parse_error`` -> ``operator_not_allowed`` -> ``field_not_allowed`` ->
    ``complexity_limit_exceeded``.
    """
    schemas = DEFAULT_OPERATOR_SCHEMAS if operator_schemas is None else operator_schemas
    allowed_ops_set = {OPERATOR_ALIASES.get(op, op) for op in allowed_operators}
    allowed_fields_set = set(allowed_fields)

    try:
        tokens = _tokenize_expr(expression)
        root = _ExprParser(tokens, schemas).parse()
    except _GrammarParseError:
        return {
            "admitted": False,
            "rejection_reason": "parse_error",
            "depth": None,
            "operators_used": [],
            "fields_used": [],
        }

    ops_used: set[str] = set()
    fields_used: set[str] = set()
    _collect_ops_and_fields(root, ops_used, fields_used)
    depth = root.depth()

    if any(op not in allowed_ops_set for op in ops_used):
        return {
            "admitted": False,
            "rejection_reason": "operator_not_allowed",
            "depth": None,
            "operators_used": [],
            "fields_used": [],
        }
    if any(f not in allowed_fields_set for f in fields_used):
        return {
            "admitted": False,
            "rejection_reason": "field_not_allowed",
            "depth": None,
            "operators_used": [],
            "fields_used": [],
        }
    if depth > max_depth:
        return {
            "admitted": False,
            "rejection_reason": "complexity_limit_exceeded",
            "depth": None,
            "operators_used": [],
            "fields_used": [],
        }

    return {
        "admitted": True,
        "rejection_reason": None,
        "depth": depth,
        "operators_used": sorted(ops_used),
        "fields_used": sorted(fields_used),
    }


# ---------------------------------------------------------------------------
# Family 4: Pearson Corr Opt, Spearman Rank IC, Numeric Equivalence & Shortlist
# ---------------------------------------------------------------------------


def oracle_pearson_corr_opt(
    xs: Sequence[float | None],
    ys: Sequence[float | None],
) -> float | None:
    """Two-pass scale-safe paired finite Pearson correlation matching ``alfars_diag::pearson_corr_opt``."""
    n = min(len(xs), len(ys))
    cnt = 0
    max_abs_x = 0.0
    max_abs_y = 0.0
    for i in range(n):
        x = xs[i]
        y = ys[i]
        if x is not None and y is not None and math.isfinite(x) and math.isfinite(y):
            cnt += 1
            max_abs_x = max(max_abs_x, abs(x))
            max_abs_y = max(max_abs_y, abs(y))
    if cnt < 2 or max_abs_x == 0.0 or max_abs_y == 0.0:
        return None

    scale_x = 1.0 if 1e-50 <= max_abs_x <= 1e50 else max_abs_x
    scale_y = 1.0 if 1e-50 <= max_abs_y <= 1e50 else max_abs_y

    sum_x = 0.0
    sum_y = 0.0
    for i in range(n):
        x = xs[i]
        y = ys[i]
        if x is not None and y is not None and math.isfinite(x) and math.isfinite(y):
            sum_x += x / scale_x
            sum_y += y / scale_y
    mx = sum_x / cnt
    my = sum_y / cnt

    cov = 0.0
    sxx = 0.0
    syy = 0.0
    for i in range(n):
        x = xs[i]
        y = ys[i]
        if x is not None and y is not None and math.isfinite(x) and math.isfinite(y):
            dx = (x / scale_x) - mx
            dy = (y / scale_y) - my
            cov += dx * dy
            sxx += dx * dx
            syy += dy * dy

    rel_x = max_abs_x / scale_x
    rel_y = max_abs_y / scale_y
    if sxx <= 0.0 or syy <= 0.0 or not (math.isfinite(sxx) and math.isfinite(syy)):
        return None
    if math.sqrt(sxx / cnt) <= 1e-12 * rel_x or math.sqrt(syy / cnt) <= 1e-12 * rel_y:
        return None

    prod = sxx * syy
    denom = math.sqrt(prod) if (math.isfinite(prod) and prod > 1e-250) else (
        math.sqrt(sxx) * math.sqrt(syy)
    )
    if denom <= 0.0 or not math.isfinite(denom):
        return None
    corr = cov / denom
    if not math.isfinite(corr):
        return None
    return max(-1.0, min(1.0, corr))


def oracle_average_ranks(values: Sequence[float]) -> list[float]:
    """1-based ``-0.0``-normalized average-tie ranking matching ``alfars_diag::stats::average_ranks``."""
    n = len(values)
    indexed = [(0.0 if v == 0.0 else v, idx) for idx, v in enumerate(values)]
    indexed.sort(key=lambda pair: pair[0])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][0] == indexed[i][0]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[indexed[k][1]] = avg_rank
        i = j
    return ranks


def oracle_rank_ic(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Cross-sectional Spearman Rank IC on paired finite observations."""
    paired_x: list[float] = []
    paired_y: list[float] = []
    for x, y in zip(xs, ys):
        if math.isfinite(x) and math.isfinite(y):
            paired_x.append(x)
            paired_y.append(y)
    if len(paired_x) < 2:
        return None
    return oracle_pearson_corr_opt(oracle_average_ranks(paired_x), oracle_average_ranks(paired_y))


def oracle_lag_panel_once(panel_2d: Sequence[Sequence[float | None]]) -> list[float | None]:
    """One-session causal lag returning flattened row-major length-(T*N) values."""
    if not panel_2d:
        return []
    n_rows = len(panel_2d)
    n_cols = len(panel_2d[0])
    out: list[float | None] = [None] * (n_rows * n_cols)
    for r in range(1, n_rows):
        prev_row = panel_2d[r - 1]
        for c in range(n_cols):
            val = prev_row[c]
            if val is not None and math.isfinite(val):
                out[r * n_cols + c] = val
    return out


def oracle_panel_mean_rank_ic(
    factor_2d: Sequence[Sequence[float | None]],
    returns_2d: Sequence[Sequence[float | None]],
) -> tuple[float, int]:
    """Compute one-session lagged mean cross-sectional Spearman Rank IC and measured date count."""
    if not factor_2d or not returns_2d:
        return math.nan, 0
    n_rows = len(factor_2d)
    n_cols = len(factor_2d[0])
    lagged = oracle_lag_panel_once(factor_2d)
    total = 0.0
    measured = 0
    for r in range(n_rows):
        fx: list[float] = []
        ry: list[float] = []
        for c in range(n_cols):
            fv = lagged[r * n_cols + c]
            rv = returns_2d[r][c]
            if fv is not None and rv is not None and math.isfinite(fv) and math.isfinite(rv):
                fx.append(fv)
                ry.append(rv)
        ic = oracle_rank_ic(fx, ry)
        if ic is not None and math.isfinite(ic):
            total += ic
            measured += 1
    if measured == 0:
        return math.nan, 0
    return total / measured, measured


def oracle_confidence_tier(recommendation_count: int) -> str:
    """Canonical recommendation confidence tier (``0 -> 'none'``, ``1..=4 -> 'medium'``, ``>=5 -> 'high'``)."""
    if recommendation_count <= 0:
        return "none"
    if recommendation_count <= 4:
        return "medium"
    return "high"


@dataclass(frozen=True)
class OracleDraft:
    ordinal: int
    expression: str
    canonical_expression: str
    train_score: float | None
    lagged_train_values: Sequence[float | None]


@dataclass(frozen=True)
class OracleEquivalence:
    disposition: str  # "Distinct" | "CanonicalDuplicate" | "NumericEquivalent"
    canonical_representative: str
    numeric_representative: str | None
    similarity: float | None


def oracle_numeric_equivalence_cluster(
    drafts: Sequence[OracleDraft],
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> list[tuple[OracleDraft, OracleEquivalence]]:
    """Run Stage A canonical dedup + lexicographic Stage B greedy pairwise ``|corr| >= threshold`` clustering."""
    ordered = list(drafts)
    equivalences: list[OracleEquivalence] = [
        OracleEquivalence("Distinct", d.canonical_expression, None, None) for d in ordered
    ]

    # Stage A: exact canonical string deduplication in ordinal scan order
    canonical_reps: dict[str, int] = {}
    unique_indices: list[int] = []
    for idx, draft in enumerate(ordered):
        if draft.canonical_expression in canonical_reps:
            rep = canonical_reps[draft.canonical_expression]
            equivalences[idx] = OracleEquivalence(
                disposition="CanonicalDuplicate",
                canonical_representative=ordered[rep].canonical_expression,
                numeric_representative=None,
                similarity=None,
            )
        else:
            canonical_reps[draft.canonical_expression] = idx
            unique_indices.append(idx)

    # Stage B: order-invariant lexicographic canonical sort + greedy first-match numeric absorption
    unique_indices.sort(key=lambda idx: ordered[idx].canonical_expression)
    numeric_reps: list[int] = []
    for idx in unique_indices:
        matched: tuple[int, float] | None = None
        for rep in numeric_reps:
            corr = oracle_pearson_corr_opt(
                ordered[rep].lagged_train_values,
                ordered[idx].lagged_train_values,
            )
            if corr is not None and abs(corr) >= threshold:
                matched = (rep, corr)
                break
        if matched is not None:
            rep, sim = matched
            equivalences[idx] = OracleEquivalence(
                disposition="NumericEquivalent",
                canonical_representative=ordered[idx].canonical_expression,
                numeric_representative=ordered[rep].canonical_expression,
                similarity=sim,
            )
        else:
            numeric_reps.append(idx)

    return list(zip(ordered, equivalences))


def oracle_rank_shortlist(
    clustered_drafts: Sequence[tuple[OracleDraft, OracleEquivalence]],
    validation_scores: Mapping[str, float | None],
    validation_limit: int,
) -> dict[str, Any]:
    """Select top-K distinct candidates by ``|train_ic|``, rank validation recommendations, and assign confidence."""
    eligible = [
        (idx, draft, abs(draft.train_score))
        for idx, (draft, eq) in enumerate(clustered_drafts)
        if eq.disposition == "Distinct"
        and draft.train_score is not None
        and math.isfinite(draft.train_score)
    ]
    eligible.sort(key=lambda item: (-item[2], item[1].canonical_expression))
    shortlisted = eligible[:validation_limit]
    shortlisted_indices = {idx for idx, _, _ in shortlisted}

    recommendations: list[tuple[str, float]] = []
    for idx, (draft, eq) in enumerate(clustered_drafts):
        if idx not in shortlisted_indices or eq.disposition != "Distinct":
            continue
        val_score = validation_scores.get(draft.canonical_expression)
        if val_score is not None and math.isfinite(val_score):
            recommendations.append((draft.canonical_expression, val_score))

    recommendations.sort(key=lambda item: (-abs(item[1]), item[0]))
    return {
        "shortlisted_canonical": [draft.canonical_expression for _, draft, _ in shortlisted],
        "validation_evaluations": len(shortlisted),
        "recommendations": recommendations,
        "confidence": oracle_confidence_tier(len(recommendations)),
        "valid": len(recommendations) > 0,
    }


# ---------------------------------------------------------------------------
# Family 5: Recommendation Source Resolution & 3-State CAS Provider Checkpoint
# ---------------------------------------------------------------------------


def _f64_bits(value: float) -> bytes:
    return struct.pack(">d", value)


def oracle_resolve_recommended_expressions(
    candidates: Sequence[Mapping[str, Any]],
    recommendations: Sequence[tuple[str, float]],
) -> list[tuple[str, str, float]]:
    """Resolve ``(canonical, score)`` to lexicographically minimum original expression using exact IEEE-754 bits.

    Each candidate mapping expects ``expression``, ``canonical_expression``, and either
    ``validation_score: float | None`` or Rust-serialized ``validation`` (``{"Measured": {"signed_mean_rank_ic": ...}}``).
    """
    resolved: list[tuple[str, str, float]] = []
    for canonical_expr, score in recommendations:
        if not math.isfinite(score):
            raise ValueError(f"recommendation score for {canonical_expr!r} must be finite")
        target_bits = _f64_bits(score)
        matches: list[str] = []
        for cand in candidates:
            if cand["canonical_expression"] != canonical_expr:
                continue
            val_score: float | None
            if "validation_score" in cand:
                val_score = cand["validation_score"]
            else:
                val_field = cand.get("validation")
                if isinstance(val_field, Mapping) and "Measured" in val_field:
                    val_score = val_field["Measured"]["signed_mean_rank_ic"]
                else:
                    val_score = None
            if val_score is not None and math.isfinite(val_score) and _f64_bits(val_score) == target_bits:
                matches.append(cand["expression"])
        if not matches:
            raise ValueError(
                f"no candidate matches recommendation ({canonical_expr!r}, {score!r})"
            )
        resolved.append((canonical_expr, min(matches), score))
    return resolved


@dataclass
class OracleProviderActionResult:
    ok: bool
    state_after: str  # "Absent" | "Running" | "Received" | "Completed"
    wire_sends_total: int
    credential_reads_total: int
    error_kind: str | None = None
    requires_reconciliation: bool = False
    checkpoint_key: str = ""
    checkpoint_digest: str | None = None
    accepted_expressions: list[str] = field(default_factory=list)


def _provider_response_digest(response: Mapping[str, Any]) -> str:
    return oracle_framed_sha256_json(b"alfars.mine.provider-response.v2\x00", response)


def _provider_source_digest(source_batch: Mapping[str, Any]) -> str:
    unsigned = dict(source_batch)
    unsigned["deterministic_fingerprint"] = ""
    return oracle_framed_sha256_json(b"alfars.mine.provider-source.v2\x00", unsigned)


def _provider_checkpoint_digest(checkpoint: Mapping[str, Any]) -> str:
    unsigned = dict(checkpoint)
    unsigned["deterministic_fingerprint"] = ""
    return oracle_framed_sha256_json(b"alfars.mine.provider-checkpoint.v2\x00", unsigned)


def _decode_provider_receipt(
    response: Mapping[str, Any],
    expected_model: str,
    allowed_operators: Sequence[str],
    allowed_fields: Sequence[str],
    max_candidates: int,
) -> tuple[dict[str, Any] | None, str | None]:
    if not response["body_complete"]:
        return None, "Resource"
    if not (200 <= response["status"] <= 299):
        return None, "Invalid"
    try:
        outer = json.loads(bytes(response["body"]).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, "Invalid"
    if (
        not isinstance(outer, dict)
        or outer.get("model") != expected_model
        or not isinstance(outer.get("id"), str)
        or not outer["id"].strip()
        or not isinstance(outer.get("choices"), list)
        or len(outer["choices"]) != 1
        or outer["choices"][0].get("finish_reason") != "stop"
    ):
        return None, "Invalid"
    content = outer["choices"][0].get("message", {}).get("content")
    if not isinstance(content, str):
        return None, "Invalid"
    try:
        inner = json.loads(content)
    except json.JSONDecodeError:
        return None, "Invalid"
    if (
        not isinstance(inner, dict)
        or set(inner.keys()) - {"candidates", "error"}
        or inner.get("error") is not None
        or not isinstance(inner.get("candidates"), list)
        or not (1 <= len(inner["candidates"]) <= max_candidates)
    ):
        return None, "Invalid"

    accepted: list[str] = []
    rows: list[dict[str, Any]] = []
    for ordinal, item in enumerate(inner["candidates"]):
        if not isinstance(item, dict) or set(item.keys()) - {"expression", "rationale"}:
            return None, "Invalid"
        expr = item.get("expression")
        if not isinstance(expr, str):
            return None, "Invalid"
        verdict = oracle_validate_mine_grammar(expr, allowed_operators, allowed_fields)
        if verdict["admitted"]:
            accepted.append(expr)
        rows.append(
            {
                "ordinal": ordinal,
                "expression": expr,
                "admitted": verdict["admitted"],
                "rejection_reason": verdict["rejection_reason"],
            }
        )
    if not accepted:
        return None, "Invalid"
    batch: dict[str, Any] = {
        "response_fingerprint": _provider_response_digest(response),
        "returned_model": outer["model"],
        "provider_response_id": outer["id"],
        "candidates": rows,
        "accepted_expressions": accepted,
        "deterministic_fingerprint": "",
    }
    batch["deterministic_fingerprint"] = _provider_source_digest(batch)
    return batch, None


def oracle_provider_checkpoint_state_machine(
    actions: Sequence[Mapping[str, Any]],
    *,
    owner: str = "local-mine-workflow-v2",
    plan: Mapping[str, Any] | None = None,
    expected_model: str = "deepseek-v4-flash",
    allowed_operators: Sequence[str] = ("add", "sub", "neg"),
    allowed_fields: Sequence[str] = ("close", "volume"),
    max_candidates: int = 4,
) -> list[OracleProviderActionResult]:
    """Independently simulate the 3-state CAS Provider V2 protocol (``Absent -> Running -> Received -> Completed``).

    Supported action dicts:
    - ``{"op": "complete", "has_credential": bool, "lose_insert_race_to": dict | None,
        "wire_result": "transport_error" | {"status": int, "body": bytes, "body_complete": bool},
        "concurrent_complete_cas_match": bool}``
    - ``{"op": "tamper_completed_batch", "accepted_expressions": list[str]}``
    - ``{"op": "inspect"}``
    """
    frozen_plan = (
        {"format_version": 2, "profile": expected_model, "max_candidates": max_candidates}
        if plan is None
        else dict(plan)
    )
    key = "mine.provider.v2." + oracle_framed_sha256_json(
        b"alfars.mine.provider-owner.v2\x00", [owner, frozen_plan]
    )
    store: dict[str, bytes] = {}
    wire_sends = 0
    cred_reads = 0
    results: list[OracleProviderActionResult] = []

    def _seal_ckpt(state: str, response: Mapping[str, Any] | None, batch: Mapping[str, Any] | None) -> bytes:
        ckpt: dict[str, Any] = {
            "format_version": 2,
            "owner": owner,
            "plan": frozen_plan,
            "response": None if response is None else {
                "status": response["status"],
                "body": list(bytes(response["body"])),
                "body_complete": response["body_complete"],
            },
            "state": state,
            "source_batch": None if batch is None else dict(batch),
            "deterministic_fingerprint": "",
        }
        ckpt["deterministic_fingerprint"] = _provider_checkpoint_digest(ckpt)
        return oracle_compact_json_bytes(ckpt)

    def _load_ckpt() -> tuple[dict[str, Any] | None, str]:
        raw = store.get(key)
        if raw is None:
            return None, "Absent"
        parsed = json.loads(raw.decode("utf-8"))
        return parsed, parsed["state"]

    def _observe(ckpt: dict[str, Any], allow_cas_match: bool) -> OracleProviderActionResult:
        state = ckpt["state"]
        if state == "Running":
            return OracleProviderActionResult(
                ok=False,
                state_after="Running",
                wire_sends_total=wire_sends,
                credential_reads_total=cred_reads,
                error_kind="Ambiguous",
                requires_reconciliation=True,
                checkpoint_key=key,
                checkpoint_digest=ckpt["deterministic_fingerprint"],
            )
        if state == "Received":
            resp = ckpt["response"]
            batch, err = _decode_provider_receipt(
                resp, expected_model, allowed_operators, allowed_fields, max_candidates
            )
            if err is not None or batch is None:
                return OracleProviderActionResult(
                    ok=False,
                    state_after="Received",
                    wire_sends_total=wire_sends,
                    credential_reads_total=cred_reads,
                    error_kind=err or "Invalid",
                    requires_reconciliation=False,
                    checkpoint_key=key,
                    checkpoint_digest=ckpt["deterministic_fingerprint"],
                )
            next_bytes = _seal_ckpt("Completed", resp, batch)
            if allow_cas_match or store.get(key) == _seal_ckpt("Received", resp, None):
                store[key] = next_bytes
            loaded, st = _load_ckpt()
            return OracleProviderActionResult(
                ok=True,
                state_after=st,
                wire_sends_total=wire_sends,
                credential_reads_total=cred_reads,
                checkpoint_key=key,
                checkpoint_digest=None if loaded is None else loaded["deterministic_fingerprint"],
                accepted_expressions=list(batch["accepted_expressions"]),
            )
        if state == "Completed":
            # Re-verify canonical digest & re-decode stored response against persisted source_batch
            expected_digest = _provider_checkpoint_digest(ckpt)
            stored_batch = ckpt["source_batch"]
            recomputed, err = _decode_provider_receipt(
                ckpt["response"], expected_model, allowed_operators, allowed_fields, max_candidates
            )
            if (
                expected_digest != ckpt["deterministic_fingerprint"]
                or err is not None
                or recomputed != stored_batch
            ):
                return OracleProviderActionResult(
                    ok=False,
                    state_after="Completed",
                    wire_sends_total=wire_sends,
                    credential_reads_total=cred_reads,
                    error_kind="Invalid",
                    requires_reconciliation=False,
                    checkpoint_key=key,
                    checkpoint_digest=ckpt["deterministic_fingerprint"],
                )
            return OracleProviderActionResult(
                ok=True,
                state_after="Completed",
                wire_sends_total=wire_sends,
                credential_reads_total=cred_reads,
                checkpoint_key=key,
                checkpoint_digest=ckpt["deterministic_fingerprint"],
                accepted_expressions=list(stored_batch["accepted_expressions"]),
            )
        raise ValueError(f"unknown checkpoint state {state!r}")

    for action in actions:
        op = action["op"]
        if op == "inspect":
            ckpt, st = _load_ckpt()
            results.append(
                OracleProviderActionResult(
                    ok=True,
                    state_after=st,
                    wire_sends_total=wire_sends,
                    credential_reads_total=cred_reads,
                    requires_reconciliation=(st == "Running"),
                    checkpoint_key=key,
                    checkpoint_digest=None if ckpt is None else ckpt["deterministic_fingerprint"],
                )
            )
            continue

        if op == "tamper_completed_batch":
            ckpt, st = _load_ckpt()
            if ckpt is None or st != "Completed":
                raise ValueError("tamper_completed_batch requires Completed checkpoint")
            ckpt["source_batch"]["accepted_expressions"] = list(action["accepted_expressions"])
            store[key] = oracle_compact_json_bytes(ckpt)
            results.append(
                OracleProviderActionResult(
                    ok=True,
                    state_after="Completed",
                    wire_sends_total=wire_sends,
                    credential_reads_total=cred_reads,
                    checkpoint_key=key,
                    checkpoint_digest=ckpt["deterministic_fingerprint"],
                )
            )
            continue

        if op != "complete":
            raise ValueError(f"unknown action op: {op!r}")

        ckpt, st = _load_ckpt()
        if ckpt is not None:
            results.append(_observe(ckpt, allow_cas_match=True))
            continue

        # Absent state: must load credential BEFORE inserting Running checkpoint
        cred_reads += 1
        if not action.get("has_credential", True):
            results.append(
                OracleProviderActionResult(
                    ok=False,
                    state_after="Absent",
                    wire_sends_total=wire_sends,
                    credential_reads_total=cred_reads,
                    error_kind="Credential",
                    requires_reconciliation=False,
                    checkpoint_key=key,
                )
            )
            continue

        # Simulate atomic insert_if_absent(Running)
        race_winner = action.get("lose_insert_race_to")
        if race_winner is not None:
            store[key] = _seal_ckpt(
                race_winner["state"],
                race_winner.get("response"),
                race_winner.get("source_batch"),
            )
            loaded, _ = _load_ckpt()
            assert loaded is not None
            results.append(_observe(loaded, allow_cas_match=True))
            continue

        running_bytes = _seal_ckpt("Running", None, None)
        store[key] = running_bytes

        # Single-attempt paid wire send
        wire_sends += 1
        wire_result = action["wire_result"]
        if wire_result == "transport_error":
            loaded, _ = _load_ckpt()
            assert loaded is not None
            results.append(
                OracleProviderActionResult(
                    ok=False,
                    state_after="Running",
                    wire_sends_total=wire_sends,
                    credential_reads_total=cred_reads,
                    error_kind="Ambiguous",
                    requires_reconciliation=True,
                    checkpoint_key=key,
                    checkpoint_digest=loaded["deterministic_fingerprint"],
                )
            )
            continue

        received_bytes = _seal_ckpt("Received", wire_result, None)
        store[key] = received_bytes
        loaded, _ = _load_ckpt()
        assert loaded is not None
        results.append(
            _observe(
                loaded,
                allow_cas_match=bool(action.get("concurrent_complete_cas_match", True)),
            )
        )

    return results
