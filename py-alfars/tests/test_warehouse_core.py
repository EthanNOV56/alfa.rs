"""Offline unit, oracle-parity, and surface contract tests for L3 `alfars-warehouse` (ADR-018 Stage 3).

All fixtures in this module are 100% synthetic mathematical/registry contract vectors with
zero private lake reads, zero network calls, and zero optional third-party dependencies.
"""

from __future__ import annotations

import copy
import hashlib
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
from tests.oracles import warehouse_registry_oracle as oracle


class _CustomMapping(Mapping[str, Any]):
    """Minimal non-dict `collections.abc.Mapping` to test duck-typed closure extraction."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


def _sample_unsealed_closure(
    *,
    kind: str = "model",
    source_namespace: str = "research-ns",
    source_artifact_id: str = "ridge-alpha-v1",
    payload: bytes = b"synthetic-frozen-weights-v1",
    source_batch_id: str | None = None,
    dependency_ids: list[str] | None = None,
    materialized_cache_hint: str | None = None,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "source_namespace": source_namespace,
        "source_artifact_id": source_artifact_id,
        "source_batch_id": source_batch_id,
        "dependency_ids": [] if dependency_ids is None else list(dependency_ids),
        "recipe_canonical_json": '{"estimator":"ridge","lambda":0.25}',
        "preprocessing_params_json": '{"standardize":"cs_zscore","winsorize":0.01}',
        "code_git_hash": "adr018stage3syntheticsha",
        "created_at_micros": 1_700_000_000_000_000,
        "payload": payload,
        "materialized_cache_hint": materialized_cache_hint,
    }


def _seed_cas_blob(blob_root: Path, payload: bytes) -> tuple[str, int]:
    """Write a content-addressed file directly into `<blob_root>/blobs/sha256/<digest>`."""
    blobs_dir = blob_root / "blobs" / "sha256"
    blobs_dir.mkdir(parents=True, exist_ok=True)
    (blob_root / "staging").mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(payload).hexdigest()
    (blobs_dir / digest).write_bytes(payload)
    return digest, len(payload)


# ---------------------------------------------------------------------------
# 1. Hermetic Stdlib-Only Isolation of `warehouse_registry_oracle`
# ---------------------------------------------------------------------------


def test_warehouse_registry_oracle_hermetic_isolation_under_import_blocker() -> None:
    """Verify `warehouse_registry_oracle` imports and executes using Python stdlib ONLY."""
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
    saved = sys.modules.pop("tests.oracles.warehouse_registry_oracle", None)
    sys.meta_path.insert(0, blocker)
    try:
        mod = importlib.import_module("tests.oracles.warehouse_registry_oracle")
        sealed = mod.oracle_seal_artifact_closure(
            kind="factor",
            source_namespace="research",
            source_artifact_id="mom20",
            recipe_canonical_json='{"expr":"cs_rank(close)"}',
            preprocessing_params_json='{"winsorize":0.01}',
            code_git_hash="abc1234",
            created_at_micros=1_700_000_000_000_000,
            payload=b"hermetic-payload",
        )
        verified = mod.oracle_verify_artifact_closure(sealed)
        assert verified["verified"] is True
        assert verified["persistence_key"] == f"artifact-closure/v1/{verified['closure_id']}"
        ids = mod.oracle_declarative_identity_digests(
            asset_class="eq",
            family_alias="default",
            fdr_method="bh",
            fdr_alpha=0.05,
            minimum_effect=0.02,
            desired_power=0.80,
            min_monotonicity=0.50,
            min_coverage=0.50,
            min_finite_ratio=0.80,
            require_truncation_audit=True,
            ast_hash="a" * 64,
            direction="long",
            role="alpha",
            universe="default",
            name="f1",
            tags=["b", "a", "a"],
        )
        assert len(ids.release_id) == 64
        fdr = mod.oracle_declarative_fdr_power(
            family_attempts=[
                {
                    "eval_start": "2024-01-01",
                    "eval_end": "2024-06-30",
                    "universe": "default",
                    "canonical_ast_hash": "a" * 64,
                    "effective_p_value": 0.01,
                }
            ],
            mean_ic=0.04,
            std_ic=0.08,
            scored_days=100,
        )
        assert fdr.m_cum == 1
        assert fdr.power_status == "adequate"
    finally:
        sys.meta_path.remove(blocker)
        if saved is not None:
            sys.modules["tests.oracles.warehouse_registry_oracle"] = saved


# ---------------------------------------------------------------------------
# 2. `alfars.verify_artifact_closure` vs Independent Pure-Python Oracle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind",
    ["factor", "model", "alpha", "book", "run", "trial_ledger", "release_package"],
)
def test_verify_artifact_closure_all_kinds_and_cache_hint_invariance(kind: str) -> None:
    """Bitwise parity with oracle across all 7 ArtifactKinds and cache-hint invariance."""
    dep_a = "0" * 64
    dep_b = "a" * 64
    batch_id = "1" * 64
    payload = f"synthetic-payload-{kind}".encode()

    sealed = oracle.oracle_seal_artifact_closure(
        kind=kind,
        source_namespace="research-ns",
        source_artifact_id=f"art-{kind}",
        source_batch_id=batch_id,
        dependency_ids=[dep_a, dep_b],
        recipe_canonical_json='{"kind":"' + kind + '","v":1}',
        preprocessing_params_json='{"winsorize":0.01}',
        code_git_hash="deadbeef1234",
        created_at_micros=1_700_000_000_000_000,
        payload=payload,
    )
    exp = oracle.oracle_verify_artifact_closure(sealed)

    # Verify JSON str, JSON bytes, sealed dict, duck-typed Mapping, and unsealed input dict
    res_json = al.verify_artifact_closure(json.dumps(sealed))
    res_bytes = al.verify_artifact_closure(json.dumps(sealed).encode("utf-8"))
    res_dict = al.verify_artifact_closure(sealed)
    res_map = al.verify_artifact_closure(_CustomMapping(sealed))
    unsealed_in = {
        k: v
        for k, v in sealed.items()
        if k not in {"format_version", "id", "payload_sha256", "payload_bytes"}
    }
    unsealed_in["payload"] = bytearray(payload)
    res_unsealed = al.verify_artifact_closure(unsealed_in)

    for got in (res_json, res_bytes, res_dict, res_map, res_unsealed):
        assert got == exp

    # Changing materialized_cache_hint MUST preserve exact closure_id & persistence_key
    hint_a = copy.deepcopy(sealed)
    hint_a["materialized_cache_hint"] = "cache/research/table_a.parquet"
    hint_b = copy.deepcopy(sealed)
    hint_b["materialized_cache_hint"] = "cache/prod/table_b.parquet"

    got_a = al.verify_artifact_closure(hint_a)
    got_b = al.verify_artifact_closure(hint_b)
    assert got_a["closure_id"] == got_b["closure_id"] == exp["closure_id"]
    assert got_a["persistence_key"] == got_b["persistence_key"] == exp["persistence_key"]
    assert got_a["materialized_cache_hint"] == "cache/research/table_a.parquet"
    assert got_b["materialized_cache_hint"] == "cache/prod/table_b.parquet"


def test_verify_artifact_closure_fail_closed_single_field_tamper_and_types() -> None:
    """Mutating any single authoritative field or payload bit fails closed in Rust & oracle."""
    base = oracle.oracle_seal_artifact_closure(
        kind="model",
        source_namespace="research-ns",
        source_artifact_id="model-v1",
        source_batch_id="2" * 64,
        dependency_ids=["1" * 64, "3" * 64],
        recipe_canonical_json='{"alpha":1.0}',
        preprocessing_params_json='{"zscore":true}',
        code_git_hash="commit123",
        created_at_micros=1_700_000_000_000_000,
        payload=b"original-payload-bytes",
    )

    mutations: list[tuple[str, Any]] = [
        ("format_version", 2),
        ("kind", "alpha"),
        ("source_namespace", "other-ns"),
        ("source_artifact_id", "model-v2"),
        ("source_batch_id", None),
        ("dependency_ids", ["1" * 64]),
        ("dependency_ids", ["3" * 64, "1" * 64]),  # unsorted
        ("dependency_ids", ["1" * 64, "1" * 64]),  # duplicate
        ("recipe_canonical_json", '{"alpha":2.0}'),
        ("recipe_canonical_json", "not-json"),
        ("preprocessing_params_json", '{"zscore":false}'),
        ("preprocessing_params_json", "{invalid"),
        ("payload_sha256", "f" * 64),
        ("payload_bytes", len(base["payload"]) + 1),
        ("code_git_hash", "commit999"),
        ("created_at_micros", 1_700_000_000_000_001),
        ("id", "e" * 64),
    ]
    for field, mutated_val in mutations:
        tampered = copy.deepcopy(base)
        tampered[field] = mutated_val
        with pytest.raises(ValueError):
            oracle.oracle_verify_artifact_closure(tampered)
        with pytest.raises(ValueError):
            al.verify_artifact_closure(tampered)

    # Single-bit payload flip
    bit_flipped = copy.deepcopy(base)
    bit_flipped["payload"][0] ^= 0x01
    with pytest.raises(ValueError):
        oracle.oracle_verify_artifact_closure(bit_flipped)
    with pytest.raises(ValueError):
        al.verify_artifact_closure(bit_flipped)

    # Unknown field rejected fail-closed
    extra_field = copy.deepcopy(base)
    extra_field["unexpected"] = 1
    with pytest.raises(ValueError):
        al.verify_artifact_closure(extra_field)
    with pytest.raises(ValueError):
        al.verify_artifact_closure(json.dumps(extra_field))

    # Wrong container / scalar types raise TypeError
    with pytest.raises(TypeError):
        al.verify_artifact_closure(12345)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        al.verify_artifact_closure(["not", "a", "mapping"])  # type: ignore[arg-type]
    bool_ts = copy.deepcopy(base)
    bool_ts["created_at_micros"] = True
    with pytest.raises(TypeError):
        al.verify_artifact_closure(bool_ts)
    str_payload = copy.deepcopy(base)
    str_payload["payload"] = "not-bytes"
    with pytest.raises(TypeError):
        al.verify_artifact_closure(str_payload)


# ---------------------------------------------------------------------------
# 3. `alfars.promote_warehouse_closure` vs Oracle & ProductionRo Isolation
# ---------------------------------------------------------------------------


def test_promote_warehouse_closure_happy_path_idempotent_replay_and_ro_admission(
    tmp_path: Path,
) -> None:
    """Verify ResearchRw promotion -> WAL audit -> ProductionRo zero-write admission + replay."""
    source_root = tmp_path / "research_wh"
    ckpt_root = tmp_path / "checkpoints"
    wal_path = tmp_path / "audit" / "promotion.wal"
    prod_root = tmp_path / "production_wh_unwritten"

    closure_in = _sample_unsealed_closure(
        kind="alpha",
        source_namespace="research-alpha",
        source_artifact_id="alpha-blend-v1",
        payload=b"frozen-alpha-blend-weights-001",
        dependency_ids=["1" * 64],
        materialized_cache_hint="cache/research/alpha_v1.parquet",
    )

    first = al.promote_warehouse_closure(
        source_root,
        ckpt_root,
        wal_path,
        closure_in,
        "prod-alpha",
        "release-bot",
        approval_id=42,
        production_root=prod_root,
    )

    assert first["admitted"] is True
    assert first["kind"] == "alpha"
    assert first["source_namespace"] == "research-alpha"
    assert first["target_namespace"] == "prod-alpha"
    assert first["actor"] == "release-bot"
    assert first["approval_id"] == 42
    assert first["audit_event_id"] == 0
    assert first["audit_signature_id"] == 0
    assert not prod_root.exists(), "ProductionRo admission must perform ZERO writes to prod_root"

    # Cross-check receipt_digest & closure integrity against independent pure-Python oracle
    verified_digest = oracle.oracle_verify_promotion_receipt(first, first["closure_json"])
    assert verified_digest == first["receipt_digest"]

    # Cross-check durable audit WAL via ADR-017 `alfars.verify_audit_wal`
    wal_check = al.verify_audit_wal(wal_path)
    assert wal_check["ok"] is True
    assert wal_check["valid_frames"] == 1
    assert wal_check["event_count"] == 1

    # Idempotent exact replay over the same checkpoint_root & WAL produces identical receipt
    # without appending a duplicate audit event.
    replay = al.promote_warehouse_closure(
        source_root,
        ckpt_root,
        wal_path,
        first["closure_json"],
        "prod-alpha",
        "release-bot",
        approval_id="42",
        production_root=prod_root,
    )
    assert replay == first
    assert al.verify_audit_wal(wal_path)["valid_frames"] == 1
    assert not prod_root.exists()

    # Conflicting target_namespace for the same closure_id fails closed with AlfarsError
    with pytest.raises(al.AlfarsError):
        al.promote_warehouse_closure(
            source_root,
            ckpt_root,
            wal_path,
            first["closure_json"],
            "prod-different",
            "release-bot",
            approval_id=42,
        )

    # Bounded admission overflow (`max_admit_bytes` smaller than bundle) fails closed
    with pytest.raises(al.AlfarsError):
        al.promote_warehouse_closure(
            source_root,
            ckpt_root,
            wal_path,
            first["closure_json"],
            "prod-alpha",
            "release-bot",
            approval_id=42,
            production_root=prod_root,
            max_admit_bytes=32,
        )


def test_promote_warehouse_closure_in_memory_audit_and_fail_closed_guards(tmp_path: Path) -> None:
    """Verify in-memory `audit_wal_path=None`, ProductionRo refusal, unsigned refusal, and tamper."""
    source_root = tmp_path / "src"
    ckpt_root = tmp_path / "ckpt_mem"
    prod_root = tmp_path / "prod_ro"

    sealed = oracle.oracle_seal_artifact_closure(
        kind="book",
        source_namespace="research-book",
        source_artifact_id="book-v1",
        recipe_canonical_json='{"solver":"kkt"}',
        preprocessing_params_json='{"cap":0.05}',
        code_git_hash="gitsha001",
        created_at_micros=1_700_000_000_000_000,
        payload=b"book-weights-payload",
    )

    # In-memory audit engine (`audit_wal_path=None`) promotes and admits cleanly
    res = al.promote_warehouse_closure(
        source_root,
        ckpt_root,
        None,
        sealed,
        "prod-book",
        "release-ops",
        production_root=prod_root,
    )
    assert res["admitted"] is True
    assert res["approval_id"] is None
    assert oracle.oracle_verify_promotion_receipt(res, res["closure_json"]) == res["receipt_digest"]
    assert not prod_root.exists()

    # Promoting out of a ProductionRo source fails closed with PermissionError (0 disk writes)
    ro_ckpt = tmp_path / "ro_ckpt_unwritten"
    ro_wal = tmp_path / "ro_unwritten.wal"
    with pytest.raises(PermissionError):
        al.promote_warehouse_closure(
            tmp_path / "ro_src_unwritten",
            ro_ckpt,
            ro_wal,
            sealed,
            "prod-book",
            "release-ops",
            source_mode="production_ro",
        )
    assert not ro_ckpt.exists()
    assert not ro_wal.exists()

    # Unsigned signer fails closed with PermissionError
    with pytest.raises(PermissionError):
        al.promote_warehouse_closure(
            source_root,
            tmp_path / "ckpt_unsigned",
            tmp_path / "unsigned.wal",
            sealed,
            "prod-book",
            "release-ops",
            signer_enabled=False,
        )

    # Tampered closure fails closed with ValueError before creating checkpoint dir
    tampered = copy.deepcopy(sealed)
    tampered["payload"][0] ^= 0xFF
    tampered_ckpt = tmp_path / "ckpt_tampered_unwritten"
    with pytest.raises(ValueError):
        al.promote_warehouse_closure(
            source_root,
            tampered_ckpt,
            None,
            tampered,
            "prod-book",
            "release-ops",
        )
    assert not tampered_ckpt.exists()

    # Invalid arguments fail closed
    with pytest.raises(ValueError):
        al.promote_warehouse_closure(
            source_root, ckpt_root, None, sealed, "prod", "bot", source_mode="rw"
        )
    with pytest.raises(ValueError):
        al.promote_warehouse_closure(
            source_root, ckpt_root, None, sealed, "prod", "bot", max_admit_bytes=0
        )
    with pytest.raises(TypeError):
        al.promote_warehouse_closure(
            source_root, ckpt_root, None, sealed, "prod", "bot", approval_id=True  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# 4. `alfars.sweep_warehouse_blobs` vs Oracle & Staging / Fail-Closed Guards
# ---------------------------------------------------------------------------


def test_sweep_warehouse_blobs_matches_oracle_and_enforces_fail_closed_guards(
    tmp_path: Path,
) -> None:
    """Cross-check L3 Mark + L1 Sweep against oracle, including RO, tamper, symlink, & staging."""
    wh_root = tmp_path / "wh_rw"
    blob_root = tmp_path / "cas_blobs"
    blob_root.mkdir()

    # Seed 5 CAS blobs: 1 production closure payload, 2 research pins, 1 explicit, 2 orphans
    prod_payload = b"promoted-production-factor-weights-v1"
    prod_closure = oracle.oracle_seal_artifact_closure(
        kind="factor",
        source_namespace="research-ns",
        source_artifact_id="alpha-mom-20d",
        dependency_ids=["1" * 64],
        recipe_canonical_json='{"expr":"cs_rank(ts_mean(ret,20))"}',
        preprocessing_params_json='{"winsorize":0.01}',
        code_git_hash="adr018stage3sha",
        created_at_micros=1_700_000_000_000_000,
        payload=prod_payload,
    )
    prod_sha, _ = _seed_cas_blob(blob_root, prod_payload)
    assert prod_sha == prod_closure["payload_sha256"]

    pin_a_sha, _ = _seed_cas_blob(blob_root, b"research-pin-tuple-payload")
    pin_b_sha, _ = _seed_cas_blob(blob_root, b"research-pin-mapping-payload")
    explicit_sha, _ = _seed_cas_blob(blob_root, b"explicit-audit-evidence-payload")
    orphan_a_sha, orphan_a_len = _seed_cas_blob(blob_root, b"abandoned-orphan-blob-alpha")
    orphan_b_sha, orphan_b_len = _seed_cas_blob(blob_root, b"abandoned-orphan-blob-beta-longer")

    pins: list[Any] = [
        ("baseline-ridge", pin_a_sha),
        {"label": "baseline-lgbm", "sha256": pin_b_sha},
    ]

    # (a) ProductionRo fails closed with PermissionError and 0 mutations
    snap_before_ro = oracle.oracle_snapshot_tree(blob_root)
    with pytest.raises(PermissionError):
        al.sweep_warehouse_blobs(
            wh_root,
            blob_root,
            mode="production_ro",
            production_closures=[prod_closure],
            research_pins=pins,
            explicit_digests=[explicit_sha],
        )
    assert oracle.oracle_snapshot_tree(blob_root) == snap_before_ro

    # (b) Tampered production closure fails closed with ValueError and 0 deletions
    tampered = copy.deepcopy(prod_closure)
    tampered["payload"][0] ^= 0xFF
    with pytest.raises(ValueError):
        al.sweep_warehouse_blobs(
            wh_root,
            blob_root,
            production_closures=[tampered],
            research_pins=pins,
            explicit_digests=[explicit_sha],
        )
    assert oracle.oracle_snapshot_tree(blob_root) == snap_before_ro

    # (c) POSIX illegal symlink inside blobs/sha256/ aborts Phase 1 with 0 deletions
    if os.name == "posix":
        fake_hex = "e" * 64
        symlink_path = blob_root / "blobs" / "sha256" / fake_hex
        os.symlink(blob_root / "blobs" / "sha256" / prod_sha, symlink_path)
        try:
            with pytest.raises(ValueError):
                oracle.oracle_sweep_blob_store(
                    blob_root,
                    production_closures=[prod_closure],
                    research_pins=pins,
                    explicit_digests=[explicit_sha],
                    execute=False,
                )
            with pytest.raises(ValueError):
                al.sweep_warehouse_blobs(
                    wh_root,
                    blob_root,
                    production_closures=[prod_closure],
                    research_pins=pins,
                    explicit_digests=[explicit_sha],
                )
            assert (blob_root / "blobs" / "sha256" / orphan_a_sha).exists()
            assert (blob_root / "blobs" / "sha256" / orphan_b_sha).exists()
        finally:
            symlink_path.unlink()

    # (d) Exact parity between pure-Python dry-run oracle and live Rust sweep_warehouse_blobs
    exp = oracle.oracle_sweep_blob_store(
        blob_root,
        production_closures=[prod_closure],
        research_pins=pins,
        explicit_digests=[explicit_sha],
        execute=False,
    )
    got = al.sweep_warehouse_blobs(
        wh_root,
        blob_root,
        production_closures=[prod_closure],
        research_pins=pins,
        explicit_digests=[explicit_sha],
    )
    assert got == {
        "reachable_count": exp.reachable_count,
        "scanned": exp.scanned,
        "kept": exp.kept,
        "deleted": exp.deleted,
        "reclaimed_bytes": exp.reclaimed_bytes,
        "skipped_staging": exp.skipped_staging,
    }
    assert got["reachable_count"] == 5  # prod payload + prod closure id + 2 pins + 1 explicit
    assert got["scanned"] == 6
    assert got["kept"] == 4
    assert got["deleted"] == 2
    assert got["reclaimed_bytes"] == orphan_a_len + orphan_b_len
    assert got["skipped_staging"] == 0
    assert (blob_root / "blobs" / "sha256" / prod_sha).exists()
    assert (blob_root / "blobs" / "sha256" / pin_a_sha).exists()
    assert (blob_root / "blobs" / "sha256" / pin_b_sha).exists()
    assert (blob_root / "blobs" / "sha256" / explicit_sha).exists()
    assert not (blob_root / "blobs" / "sha256" / orphan_a_sha).exists()
    assert not (blob_root / "blobs" / "sha256" / orphan_b_sha).exists()
    assert (blob_root / "staging").is_dir()

    # (e) Oracle staging/ isolation invariant (active in-flight file stays untouched)
    oracle_root = tmp_path / "oracle_staging_check"
    keep_sha, _ = _seed_cas_blob(oracle_root, b"oracle-keep")
    drop_sha, drop_len = _seed_cas_blob(oracle_root, b"oracle-drop")
    inflight_file = oracle_root / "staging" / ".blob.9999.1.inflight.tmp"
    inflight_file.write_bytes(b"in-flight-bytes")
    oracle_out = oracle.oracle_sweep_blob_store(
        oracle_root,
        explicit_digests=[keep_sha],
        execute=True,
    )
    assert oracle_out.deleted == 1
    assert oracle_out.reclaimed_bytes == drop_len
    assert oracle_out.skipped_staging == 1
    assert inflight_file.exists()
    assert not (oracle_root / "blobs" / "sha256" / drop_sha).exists()

    # (f) Error checks: missing blob_root & invalid sequence types
    with pytest.raises(FileNotFoundError):
        al.sweep_warehouse_blobs(wh_root, tmp_path / "does_not_exist")
    with pytest.raises(TypeError):
        al.sweep_warehouse_blobs(wh_root, blob_root, explicit_digests="not-a-sequence")
    with pytest.raises(TypeError):
        al.sweep_warehouse_blobs(wh_root, blob_root, production_closures="{}")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        al.sweep_warehouse_blobs(wh_root, blob_root, research_pins="bad")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 5. Declarative `FactorWarehouse` RW vs RO Isolation, Oracle Parity & Errors
# ---------------------------------------------------------------------------


def test_declarative_factor_warehouse_isolation_identity_parity_and_error_mapping(
    tmp_path: Path,
) -> None:
    """Offline test of declarative reserve, alias dedup, RO isolation, oracle IDs & FDR parity."""
    store_dir = tmp_path / "decl_wh"
    lab = al.AlfarsLab.from_env()
    try:
        lab.configure_factor_warehouse(
            store_dir,
            asset_class="synthetic_eq",
            fdr_method="by",
            fdr_alpha=0.05,
            minimum_effect=0.02,
            desired_power=0.80,
            min_monotonicity=0.50,
            min_coverage=0.50,
            min_finite_ratio=0.80,
            require_truncation_audit=True,
            actor="tester",
            family="momentum",
        )
        cfg = lab.factor_warehouse_config
        assert isinstance(cfg, al.FactorWarehouseConfig)

        c1 = al.FactorCandidate(
            name="mom_close",
            expression="x = close; x",
            universe="default",
            direction="long",
            tags=["beta", "alpha", "alpha"],
            role="alpha",
            pillar="Momentum",
            hypothesis="Close level proxy (synthetic offline fixture)",
        )
        r1 = lab.factor.reserve(c1)
        assert isinstance(r1, al.FactorReservation)
        assert "FactorReservation(" in repr(r1)
        assert r1.existing_definition_alias is False

        # Synonym expression normalizing to the identical AST collapses to exact alias
        c1_alias = al.FactorCandidate(
            name="mom_close_alias",
            expression="y = close; y",
            universe="default",
            direction="long",
            tags=["synonym"],
            role="alpha",
        )
        r1_alias = lab.factor.reserve(c1_alias)
        assert r1_alias.existing_definition_alias is True
        assert r1_alias.release_id == r1.release_id
        assert r1_alias.factor_id == r1.factor_id

        # Open standalone read-only handle and snapshot disk tree before RO operations
        snap_before = oracle.oracle_snapshot_tree(store_dir)
        wh = al.FactorWarehouse.open_readonly(store_dir, asset_class="synthetic_eq")
        assert wh.read_only is True
        assert wh.asset_class == "synthetic_eq"
        assert "FactorWarehouse(" in repr(wh)

        rec = wh.get(r1.release_id)
        assert rec.release_id == r1.release_id
        assert rec.definition_id == r1.definition_id
        assert rec.alias_count == 2
        assert rec.lifecycle == "candidate"
        assert rec.freshness == "due"

        # Verify 0-bitwise-diff SHA-256 identity parity with pure-Python oracle!
        exp_ids = oracle.oracle_declarative_identity_digests(
            asset_class="synthetic_eq",
            family_alias="momentum",
            fdr_method="by",
            fdr_alpha=0.05,
            minimum_effect=0.02,
            desired_power=0.80,
            min_monotonicity=0.50,
            min_coverage=0.50,
            min_finite_ratio=0.80,
            require_truncation_audit=True,
            ast_hash=rec.canonical_ast_hash,
            direction="long",
            role="alpha",
            universe="default",
            name="mom_close",
            tags=["beta", "alpha", "alpha"],
            revision=1,
            event_seq=1,
        )
        assert rec.family_id == exp_ids.family_id
        assert rec.policy_id == exp_ids.policy_id
        assert rec.definition_id == exp_ids.definition_id
        assert rec.release_id == exp_ids.release_id
        assert r1.candidate_id == exp_ids.candidate_id
        assert rec.warehouse_batch_id == exp_ids.reserve_batch_id
        assert rec.decision_event_id == exp_ids.reserve_event_id

        # Read-only queries: aliases, history, list, summary, reload, export_catalog('md')
        aliases = wh.aliases(r1.release_id)
        assert len(aliases) == 2
        assert {a.name for a in aliases} == {"mom_close", "mom_close_alias"}

        hist = wh.history(r1.release_id)
        assert len(hist) == 1
        assert hist.current.release_id == r1.release_id

        page = wh.list(status="any")
        assert len(page) == 1
        summary = wh.summary()
        assert summary["asset_class"] == "synthetic_eq"
        assert summary["total_releases"] == 1
        assert wh.reload() is False

        md = wh.export_catalog(format="md", status="any", freshness="any")
        assert isinstance(md, str) and len(md) > 0
        with pytest.raises(ValueError, match="'md'"):
            wh.export_catalog(format="csv")  # type: ignore[arg-type]

        # Consistent FileNotFoundError mapping on missing release_id across get/history/aliases
        missing_id = "0" * 64
        with pytest.raises(FileNotFoundError):
            wh.get(missing_id)
        with pytest.raises(FileNotFoundError):
            wh.history(missing_id)
        with pytest.raises(FileNotFoundError):
            wh.aliases(missing_id)

        # Standalone read-only handle intentionally exposes zero mutating methods
        assert not hasattr(wh, "reserve")
        assert not hasattr(wh, "revise_policy")
        assert oracle.oracle_snapshot_tree(store_dir) == snap_before
    finally:
        lab.close()


def test_oracle_declarative_fdr_power_and_transitions_match_rust_diag() -> None:
    """Cross-check stdlib oracle BH/BY FDR vs `alfars.evaluate_multiple_testing` (atol=1e-12)."""
    pvals = [0.001, 0.012, 0.04, 0.18, float("nan")]
    attempts = [
        {
            "eval_start": "2024-01-01",
            "eval_end": "2024-06-30",
            "universe": "default",
            "canonical_ast_hash": f"{i:064x}",
            "effective_p_value": p,
        }
        for i, p in enumerate(pvals)
    ]

    # Declarative warehouse maps non-finite p-values to 1.0 (preserving M_cum = 5) before BH/BY.
    clamped_pvals = [min(1.0, max(0.0, p)) if math.isfinite(p) else 1.0 for p in pvals]

    for method in ("bh", "by"):
        rust_res = al.evaluate_multiple_testing(pvalues=clamped_pvals, method=method)
        oracle_res = oracle.oracle_declarative_fdr_power(
            family_attempts=attempts,
            external_trials=[
                # Duplicate of attempt 0 (same start|end|ast_hash) -> must NOT inflate m_cum
                (f"2024-01-01|2024-06-30|{0:064x}", 0.001),
            ],
            fdr_method=method,
            fdr_alpha=0.05,
            desired_power=0.80,
            mean_ic=0.05,
            std_ic=0.10,
            scored_days=64,
        )
        assert oracle_res.m_cum == len(pvals)
        rust_q = [float(x) for x in rust_res["qvalues"]]
        oracle_q = [
            oracle_res.q_values[f"2024-01-01|2024-06-30|default|{i:064x}"]
            for i in range(len(pvals))
        ]
        assert len(rust_q) == len(oracle_q)
        for rq, oq in zip(rust_q, oracle_q, strict=True):
            assert abs(rq - oq) < 1e-12
        assert math.isfinite(oracle_res.power) and oracle_res.power_status == "adequate"

    # Verify all 6 deterministic lifecycle transitions
    assert oracle.oracle_transition_lifecycle("registered", "due", True) == (
        "registered",
        "valid",
        "revalidate",
        "revalidated",
    )
    assert oracle.oracle_transition_lifecycle("registered", "due", False) == (
        "registered",
        "due",
        "confirm_due",
        "remains_due",
    )
    assert oracle.oracle_transition_lifecycle("registered", "valid", True) == (
        "registered",
        "valid",
        "confirm_valid",
        "kept_valid",
    )
    assert oracle.oracle_transition_lifecycle("registered", "valid", False) == (
        "registered",
        "due",
        "mark_due",
        "marked_due",
    )
    assert oracle.oracle_transition_lifecycle("candidate", "due", True) == (
        "registered",
        "valid",
        "register",
        "registered",
    )
    assert oracle.oracle_transition_lifecycle("candidate", "due", False) == (
        "rejected",
        "invalid",
        "reject",
        "rejected",
    )


# ---------------------------------------------------------------------------
# 6. Repaired PyO3 Warehouse Classes: `__repr__`, Docstrings & Getters (17 Classes)
# ---------------------------------------------------------------------------


def test_repaired_pyo3_warehouse_classes_repr_docstrings_and_getters() -> None:
    """Verify all 17 repaired classes in `factor_warehouse.rs` and `cluster_warehouse.rs`."""
    audited_classes = (
        # factor_warehouse.rs (10)
        al.GateEvidence,
        al.FactorCandidate,
        al.FactorReserveConfig,
        al.FactorReservation,
        al.FactorBatchTestConfig,
        al.FactorBatchEntry,
        al.FactorWarehouseRecord,
        al.FactorWarehousePage,
        al.FactorHistory,
        al.FactorBatchReport,
        # cluster_warehouse.rs (7)
        al.FactorResearch,
        al.FactorResearchProfile,
        al.DistributedTaskLimits,
        al.MiningWaveSpec,
        al.MiningWave,
        al.ResearchWorkerSession,
        al.ResearchWorkerDrainReceipt,
    )
    for cls in audited_classes:
        assert isinstance(cls.__doc__, str) and cls.__doc__.strip(), f"{cls.__name__} missing doc"
        assert "__repr__" in cls.__dict__, f"{cls.__name__} missing custom __repr__"

    # GateEvidence getters + __repr__
    ev = al.GateEvidence(
        definition_doc="docs/def.md",
        inspection_report="docs/inspect.md",
        code_id="crates/alfars-warehouse/src/lib.rs",
        dependency_data=[1, 2, 3],
        version="v2",
        author="qa-auditor",
    )
    assert ev.definition_doc == "docs/def.md"
    assert ev.inspection_report == "docs/inspect.md"
    assert ev.code_id == "crates/alfars-warehouse/src/lib.rs"
    assert ev.dependency_data == [1, 2, 3]
    assert ev.version == "v2"
    assert ev.author == "qa-auditor"
    assert "GateEvidence(" in repr(ev) and "qa-auditor" in repr(ev)

    # FactorCandidate __repr__ + FactorReserveConfig.candidate getter & __repr__
    cand = al.FactorCandidate(
        name="rev_5d",
        expression="x = close; x",
        evidence=ev,
        universe="default",
        direction="reverse",
        tags=["reversal"],
    )
    assert "FactorCandidate(" in repr(cand) and "rev_5d" in repr(cand)
    reserve_cfg = al.FactorReserveConfig(cand)
    assert reserve_cfg.candidate.name == "rev_5d"
    assert reserve_cfg.candidate.evidence.author == "qa-auditor"
    assert "FactorReserveConfig(" in repr(reserve_cfg) and "rev_5d" in repr(reserve_cfg)

    # FactorBatchTestConfig __repr__
    batch_cfg = al.FactorBatchTestConfig(
        [cand],
        family="rev-family",
        fdr_method="by",
        fdr_alpha=0.05,
        minimum_effect=0.01,
        desired_power=0.80,
        actor="qa",
        reason="repr contract check",
        window=("2024-01-01", "2024-06-30"),
        folds=[(("2024-01-01", "2024-02-29"), ("2024-03-01", "2024-03-29"))],
        final_holdout=("2024-04-01", "2024-06-30"),
        bins=5,
        booksize=1_000_000.0,
        capacity_booksize=1_000_000.0,
        participation_cap=0.05,
        max_task_allocation_bytes=1024**3,
    )
    assert "FactorBatchTestConfig(" in repr(batch_cfg) and "rev-family" in repr(batch_cfg)

    # DistributedTaskLimits __repr__
    limits = al.DistributedTaskLimits(
        16, 1024, 1024, 32, 4, 8, 64, 32, 1024, 1024, 1024, 1024, 4, 2, 1024 * 1024
    )
    assert "DistributedTaskLimits(" in repr(limits) and "max_workers=4" in repr(limits)
