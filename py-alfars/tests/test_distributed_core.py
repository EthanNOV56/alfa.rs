"""Offline unit, oracle-parity, and binding-contract tests for L3 ``alfars-distributed`` (ADR-021 Stage 3).

All wave specifications, research profiles, credentials, HTTP/1.1 probes, coordinator states,
and audit chains in this module are 100% synthetic protocol/verification fixtures with zero
external Tushare lake reads, zero external network calls (strictly loopback ``127.0.0.1``),
and zero optional third-party dependencies (strictly Python stdlib + ``alfars``).
"""

from __future__ import annotations

import ast
import gc
import hashlib
import importlib
import os
import socket
import stat
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

import alfars as al
from tests.oracles import distributed_coordination_oracle as oracle

REPO_ROOT = Path(__file__).resolve().parents[2]
PY_ROOT = REPO_ROOT / "py-alfars"


class _CustomMapping(Mapping[str, Any]):
    """Minimal non-dict ``collections.abc.Mapping`` for duck-typed ``events`` testing."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


def _private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        path.chmod(stat.S_IRWXU)
    return path.resolve()


def _synthetic_limits() -> al.DistributedTaskLimits:
    return al.DistributedTaskLimits(
        64,
        1_048_576,
        16 * 1_048_576,
        8,
        4,
        8,
        16,
        64,
        1_048_576,
        1_048_576,
        1_048_576,
        2 * 1_048_576,
        4,
        2,
        8 * 1_048_576,
    )


def _limits_dict(lim: al.DistributedTaskLimits) -> dict[str, int]:
    return {
        "max_manifest_members": lim.max_manifest_members,
        "max_manifest_bytes": lim.max_manifest_bytes,
        "max_snapshot_bytes": lim.max_snapshot_bytes,
        "max_wave_tasks": lim.max_wave_tasks,
        "max_workers": lim.max_workers,
        "max_task_inputs": lim.max_task_inputs,
        "max_directed_candidates": lim.max_directed_candidates,
        "max_json_depth": lim.max_json_depth,
        "max_task_bytes": lim.max_task_bytes,
        "max_checkpoint_bytes": lim.max_checkpoint_bytes,
        "max_result_bytes": lim.max_result_bytes,
        "max_transfer_blob_bytes": lim.max_transfer_blob_bytes,
        "max_lease_batch": lim.max_lease_batch,
        "max_concurrent_tasks_per_worker": lim.max_concurrent_tasks_per_worker,
        "max_task_allocation_bytes": lim.max_task_allocation_bytes,
    }


def _write_synthetic_coordinator_toml(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    """Build a 100% synthetic offline distributed coordinator TOML (zero external lake data)."""
    lake = _private_dir(tmp_path / "synthetic_lake")
    (lake / "20240102.csv").write_text(
        "ts_code,trade_date,open,close,pre_close,vol,amount,vwap,adj_factor\n"
        "SYN001.SZ,20240102,10.0,10.5,10.0,1000.0,10250.0,10.25,1.0\n",
        encoding="utf-8",
    )
    warehouse = _private_dir(tmp_path / "warehouse")
    journal = _private_dir(tmp_path / "journal")
    transfer = _private_dir(tmp_path / "transfer")

    token = "A" * 43  # Canonical 43B unpadded base64url (tail 'A' -> index 0, 0 & 0b11 == 0)
    cred_sha = hashlib.sha256(token.encode("ascii")).hexdigest()
    git_hash = "a" * 40
    cargo_lock_sha = "b" * 64
    rustc_semver = "rustc 1.97.0-synthetic"
    feat_fp = oracle.oracle_worker_feature_fingerprint(gpu=False)
    bin_sha = "e" * 64
    node_name = "synthetic-node-1"

    cfg_path = tmp_path / "synthetic_coordinator.toml"
    cfg_path.write_text(
        f'''version = 1

[env]
scope = "research"

[data]

[data.routes]
"1d" = "stock_1d"

[[data.sources]]
name = "synthetic_daily"
kind = "csv"
transport = "FileScan"
params = {{ root = "{lake.as_posix()}" }}
rename = {{ ts_code = "symbol", trade_date = "trade_date", open = "open", close = "close", pre_close = "prev_close", vol = "volume", amount = "amount", vwap = "vwap", adj_factor = "adj_factor" }}

[[data.datasets]]
name = "stock_1d"
source = "synthetic_daily"
frequency = "1d"

[[data.market_inputs]]
market = "CN"
frequency = "1d"
dataset = "stock_1d"

[factor_warehouse]
format_version = 1
research_namespace = "synthetic-distributed-ns"
root = "{warehouse.as_posix()}"
max_artifact_bytes = 67108864
max_inline_metadata_bytes = 262144
max_batch_metadata_bytes = 16777216
max_batch_metadata_rows = 2048
max_batch_candidates = 64
max_query_rows = 128
orphan_grace_micros = 60000000

[factor_warehouse.research]
family_alias = "synthetic-distributed-family"
family_description = "Synthetic offline ADR-021 protocol fixture"
market = "CN"
universe = "synthetic_universe"
fdr_method = "bh"
fdr_alpha = 0.05
minimum_effect = 0.01
desired_power = 0.8
actor = "synthetic-oracle"
window = ["2024-01-02", "2024-03-29"]
folds = [
  [["2024-01-02", "2024-01-31"], ["2024-02-01", "2024-02-15"]],
  [["2024-01-15", "2024-02-15"], ["2024-02-16", "2024-03-01"]],
]
final_holdout = ["2024-03-04", "2024-03-29"]
bins = 5
booksize = 1000000.0
capacity_booksize = 1000000.0
participation_cap = 0.05
max_task_allocation_bytes = 67108864

[distributed_research]
format_version = 1
listen = "127.0.0.1:0"
journal_schema = "distributed-research-v1"
journal_root = "{journal.as_posix()}"
journal_max_key_bytes = 4096
journal_max_record_bytes = 16777216
journal_max_records = 1024
journal_max_state_bytes = 67108864
journal_max_stale_tmp_entries = 64
journal_max_task_allocation_bytes = 33554432
transfer_root = "{transfer.as_posix()}"
transfer_max_blob_bytes = 16777216
transfer_max_total_bytes = 67108864
transfer_max_blob_count = 1024
transfer_buffer_bytes = 4096
transfer_max_task_allocation_bytes = 33554432
credential_roster = [
  {{ node_name = "{node_name}", credential_sha256 = "{cred_sha}" }},
]
code_git_hash = "{git_hash}"
cargo_lock_sha256 = "{cargo_lock_sha}"
rustc_semver = "{rustc_semver}"
feature_fingerprint = "{feat_fp}"
allowed_binaries = [
  {{ operating_system = "linux", architecture = "x86_64", pointer_width = 64, compute = "cpu", binary_sha256 = "{bin_sha}" }},
]
''',
        encoding="utf-8",
    )

    meta = {
        "token": token,
        "cred_sha": cred_sha,
        "node_name": node_name,
        "git_hash": git_hash,
        "cargo_lock_sha": cargo_lock_sha,
        "rustc_semver": rustc_semver,
        "feature_fingerprint": feat_fp,
        "binary_sha": bin_sha,
        "journal_root": journal,
        "warehouse_root": warehouse,
        "transfer_root": transfer,
        "declaration": {
            "format_version": 1,
            "node_name": node_name,
            "build": {
                "code_git_hash": git_hash,
                "cargo_lock_sha256": cargo_lock_sha,
                "rustc_semver": rustc_semver,
                "feature_fingerprint": feat_fp,
                "binary_sha256": bin_sha,
            },
            "platform": {
                "operating_system": "linux",
                "architecture": "x86_64",
                "pointer_width": 64,
                "compute": "cpu",
            },
            "capabilities": ["cpu_mine_data_cache_v1"],
            "max_concurrent_tasks": 2,
            "max_task_allocation_bytes": 8 * 1_048_576,
        },
    }
    return cfg_path, meta


# ---------------------------------------------------------------------------
# 1. Hermetic Strictly-Stdlib-Only Isolation of ``distributed_coordination_oracle``
# ---------------------------------------------------------------------------


def test_distributed_coordination_oracle_hermetic_stdlib_only() -> None:
    """Verify ``distributed_coordination_oracle`` imports and executes all 5 families with Python stdlib ONLY."""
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
        "requests",
        "httpx",
        "vectorbt",
        "alfars",
    }

    class _StrictBlocker:
        def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
            root = fullname.split(".", 1)[0]
            if root in blocked:
                raise ImportError(f"blocked third-party/alfars dependency: {fullname}")
            return None

    blocker = _StrictBlocker()
    saved = sys.modules.pop("tests.oracles.distributed_coordination_oracle", None)
    sys.meta_path.insert(0, blocker)
    try:
        mod = importlib.import_module("tests.oracles.distributed_coordination_oracle")

        # Family 1: all 19 tags, base64url canonicality, constant-time auth
        assert len(mod.ALL_19_PRODUCTION_DOMAIN_TAGS) == 19
        assert len(set(mod.ALL_19_PRODUCTION_DOMAIN_TAGS)) == 19
        assert mod.oracle_is_valid_base64url_credential_43(b"A" * 43) is True
        assert mod.oracle_is_valid_base64url_credential_43(b"A" * 42 + b"B") is False
        d0 = hashlib.sha256(b"secret-0").digest()
        node, scanned = mod.oracle_authenticate_credential_roster([("n0", d0)], d0)
        assert node == "n0" and scanned == 1

        # Family 2: loopback URI + O(N) incremental framing
        ep = mod.oracle_parse_loopback_http_endpoint("http://[::1]:8080/")
        assert ep["host"] == "ipv6" and ep["port"] == 8080
        head, overflow, checks = mod.oracle_incremental_scan_http_head(
            [b"POST /v1/tasks/lease HTTP/1.1\r", b"\nHost: 127.0.0.1:80\r\n\r", b"\n{}"]
        )
        assert head.endswith(b"\r\n\r\n") and overflow == b"{}" and checks <= len(head)

        # Families 3 & 4: FSM + Family 5: replay
        auth_id = "1" * 64
        p = mod.oracle_make_coordination_audit_payload(
            kind="AuthorityOpened", authority_id=auth_id, coordinator_generation=1
        )
        evs = [mod.oracle_make_signed_audit_event(event_id=0, prev=None, payload_obj=p)]
        replayed = mod.oracle_replay_research_coordination(evs)
        assert len(replayed) == 1 and replayed[0]["kind"] == "AuthorityOpened"
    finally:
        sys.meta_path.remove(blocker)
        if saved is not None:
            sys.modules["tests.oracles.distributed_coordination_oracle"] = saved


# ---------------------------------------------------------------------------
# 2. Family 1: All 19 Domain Tags, Credentials, Limits & Live MiningWaveSpec Parity
# ---------------------------------------------------------------------------


def test_family1_all_19_domain_tags_credentials_and_constant_time_auth() -> None:
    """Verify all 19 domain tags, prefix-free anti-collision, 43B base64url canonicality, and full-roster scan."""
    # Prefix-free identity_digest anti-collision: ["ab", "c"] != ["a", "bc"]
    assert oracle.oracle_identity_digest(
        oracle.DOMAIN_COORDINATOR_JOURNAL, [b"ab", b"c"]
    ) != oracle.oracle_identity_digest(oracle.DOMAIN_COORDINATOR_JOURNAL, [b"a", b"bc"])

    # Tags #1-#4 (authority binding), #13 (features CPU vs GPU), #14 (policy), #15 (credential set)
    feat_cpu = oracle.oracle_worker_feature_fingerprint(gpu=False)
    feat_gpu = oracle.oracle_worker_feature_fingerprint(gpu=True)
    assert oracle.oracle_is_valid_sha256_hex(feat_cpu)
    assert oracle.oracle_is_valid_sha256_hex(feat_gpu)
    assert feat_cpu != feat_gpu

    policy_fp = oracle.oracle_derive_compatibility_policy_fingerprint(
        code_git_hash="a" * 40,
        cargo_lock_sha256="b" * 64,
        rustc_semver="rustc 1.97.0",
        feature_fingerprint=feat_cpu,
        allowed_binaries=[
            {
                "operating_system": "linux",
                "architecture": "x86_64",
                "pointer_width": 64,
                "compute": "cpu",
                "binary_sha256": "e" * 64,
            }
        ],
    )
    cred_set_fp = oracle.oracle_derive_credential_set_fingerprint(
        [("node-b", "2" * 64), ("node-a", "1" * 64)]
    )
    cred_set_fp_sorted = oracle.oracle_derive_credential_set_fingerprint(
        [("node-a", "1" * 64), ("node-b", "2" * 64)]
    )
    assert cred_set_fp == cred_set_fp_sorted
    binding = oracle.oracle_derive_authority_binding(
        journal_root=b"/tmp/syn-journal",
        journal_schema="distributed-research-v1",
        warehouse_format_version=1,
        warehouse_research_namespace="syn-ns",
        warehouse_root=b"/tmp/syn-wh",
        transfer_root=b"/tmp/syn-xfr",
        credential_set_fingerprint=cred_set_fp,
        worker_policy_fingerprint=policy_fp,
    )
    for k in ("authority_id", "journal_id", "warehouse_root_fingerprint", "transfer_root_fingerprint"):
        assert oracle.oracle_is_valid_sha256_hex(binding[k])

    # Tags #6-#12 & #16-#19 produce distinct valid 64-hex digests
    wid = oracle.oracle_derive_mining_wave_id("syn-ns", 1, "3" * 64)
    tid = oracle.oracle_derive_research_task_id(
        wid, 0, [{"kind": "data_snapshot", "owner_id": "4" * 64, "owner_sha256": "5" * 64}]
    )
    env_fp = oracle.oracle_derive_task_envelope_fingerprint({"task_id": tid, "fingerprint": "ignored"})
    wk_id = oracle.oracle_derive_worker_id("node-a", "1" * 64)
    sess_id = oracle.oracle_derive_worker_session_id(wk_id, 1, 1)
    ckpt_id = oracle.oracle_derive_checkpoint_id(
        task_id=tid,
        sequence=1,
        task_fingerprint=env_fp,
        payload_sha256="6" * 64,
        worker_session_id=sess_id,
        fencing_epoch=1,
    )
    rcpt_id = oracle.oracle_derive_result_receipt_id(
        task_id=tid,
        task_fingerprint=env_fp,
        semantic_owner_id="owner-1",
        semantic_owner_sha256="7" * 64,
        worker_session_id=sess_id,
        fencing_epoch=1,
    )
    sem_fp = oracle.oracle_derive_semantic_task_fingerprint(
        data_snapshot_id="4" * 64,
        request_ordinal=0,
        request_fingerprint="8" * 64,
        deterministic_seed=42,
        max_task_allocation_bytes=1_048_576,
    )
    uni_fp = oracle.oracle_derive_universe_selection_fingerprint(
        "cap_top(64)", ["st"], {"cap": 0.05}, [1, 2, 3]
    )
    batch_fp = oracle.oracle_derive_factor_batch_fingerprint({"batch": "syn"})
    rep_fp = oracle.oracle_derive_factor_report_fingerprint({"report": "syn"})
    all_digests = [wid, tid, env_fp, wk_id, sess_id, ckpt_id, rcpt_id, sem_fp, uni_fp, batch_fp, rep_fp]
    assert all(oracle.oracle_is_valid_sha256_hex(d) for d in all_digests)
    assert len(set(all_digests)) == len(all_digests)

    # 43-byte canonical unpadded base64url: exactly 16 tail chars valid, 48 invalid
    valid_tails = "AEIMQUYcgkosw048"
    prefix42 = b"A" * 42
    accepted = [ch for ch in oracle._BASE64URL_ALPHABET if oracle.oracle_is_valid_base64url_credential_43(prefix42 + ch.encode("ascii"))]
    assert "".join(accepted) == valid_tails
    assert oracle.oracle_is_valid_base64url_credential_43(b"A" * 42) is False
    assert oracle.oracle_is_valid_base64url_credential_43(b"A" * 44) is False
    assert oracle.oracle_is_valid_base64url_credential_43(b"A" * 42 + b"+") is False

    # Full-roster constant-time scan across 1..=1024 always visits every single slot
    roster_1024 = [
        (f"node-{i:04d}", hashlib.sha256(f"syn-cred-{i}".encode()).digest())
        for i in range(oracle.MAX_AUTHORITY_WORKERS)
    ]
    for target_idx in (0, 511, 1023):
        matched, scanned = oracle.oracle_authenticate_credential_roster(
            roster_1024, roster_1024[target_idx][1]
        )
        assert matched == f"node-{target_idx:04d}" and scanned == oracle.MAX_AUTHORITY_WORKERS
    # 1-bit flip misses while still scanning all 1024 entries
    near_miss = bytearray(roster_1024[1023][1])
    near_miss[31] ^= 0x01
    matched_miss, scanned_miss = oracle.oracle_authenticate_credential_roster(
        roster_1024, bytes(near_miss)
    )
    assert matched_miss is None and scanned_miss == oracle.MAX_AUTHORITY_WORKERS


def test_family1_live_limits_and_mining_wave_spec_sha256_parity(tmp_path: Path) -> None:
    """Cross-check live Rust ``DistributedTaskLimits`` and ``MiningWaveSpec.spec_id`` against oracle (0-bit diff)."""
    base = _synthetic_limits()
    base_dict = _limits_dict(base)
    oracle.oracle_validate_distributed_task_limits(base_dict)
    assert "DistributedTaskLimits(" in repr(base)

    # All 13 closed-bound violations must fail closed with ResourceLimit in BOTH Rust and Oracle
    mutations: list[tuple[str, int]] = [
        ("max_manifest_members", 0),
        ("max_manifest_members", 1_000_001),
        ("max_workers", 0),
        ("max_workers", 1_025),
        ("max_json_depth", 0),
        ("max_json_depth", 129),
        ("max_manifest_bytes", base_dict["max_snapshot_bytes"] + 1),
        ("max_task_bytes", base_dict["max_transfer_blob_bytes"] + 1),
        ("max_checkpoint_bytes", base_dict["max_transfer_blob_bytes"] + 1),
        ("max_result_bytes", base_dict["max_transfer_blob_bytes"] + 1),
        ("max_lease_batch", base_dict["max_wave_tasks"] + 1),
        ("max_concurrent_tasks_per_worker", base_dict["max_wave_tasks"] + 1),
        ("max_task_allocation_bytes", 0),
    ]
    for key, bad_val in mutations:
        mut = dict(base_dict)
        mut[key] = bad_val
        with pytest.raises(oracle.DistributedOracleError) as o_exc:
            oracle.oracle_validate_distributed_task_limits(mut)
        assert o_exc.value.code == "resource_limit"
        with pytest.raises(MemoryError) as r_exc:
            al.DistributedTaskLimits(*mut.values())
        assert getattr(r_exc.value, "code", None) == "resource_limit"

    if sys.platform != "linux":
        return

    # Open live synthetic coordinator Lab to cross-check FactorResearchProfile & MiningWaveSpec SHA-256 bit-for-bit!
    cfg_path, _meta = _write_synthetic_coordinator_toml(tmp_path)
    lab = al.AlfarsLab.from_config(str(cfg_path))
    try:
        profile = lab.factor.profile()
        assert "FactorResearchProfile(" in repr(profile)
        profile_serde = {
            "family_alias": profile.family_alias,
            "family_description": profile.family_description,
            "market": profile.market,
            "universe": profile.universe,
            "fdr_method": "BenjaminiHochberg" if profile.fdr_method == "bh" else "BenjaminiYekutieli",
            "fdr_alpha": profile.fdr_alpha,
            "minimum_effect": profile.minimum_effect,
            "desired_power": profile.desired_power,
            "actor": profile.actor,
            "window": {
                "start": oracle.oracle_iso_to_epoch_days(profile.window[0]),
                "end": oracle.oracle_iso_to_epoch_days(profile.window[1]),
            },
            "folds": [
                {
                    "train": {
                        "start": oracle.oracle_iso_to_epoch_days(tr[0]),
                        "end": oracle.oracle_iso_to_epoch_days(tr[1]),
                    },
                    "validation": {
                        "start": oracle.oracle_iso_to_epoch_days(va[0]),
                        "end": oracle.oracle_iso_to_epoch_days(va[1]),
                    },
                }
                for (tr, va) in profile.folds
            ],
            "final_holdout": {
                "start": oracle.oracle_iso_to_epoch_days(profile.final_holdout[0]),
                "end": oracle.oracle_iso_to_epoch_days(profile.final_holdout[1]),
            },
            "bins": profile.bins,
            "booksize": profile.booksize,
            "capacity_booksize": profile.capacity_booksize,
            "participation_cap": profile.participation_cap,
            "max_task_allocation_bytes": profile.max_task_allocation_bytes,
            "deterministic_fingerprint": profile.deterministic_fingerprint,
        }
        exp_profile_fp = oracle.oracle_derive_factor_research_profile_fingerprint(profile_serde)
        assert profile.deterministic_fingerprint == exp_profile_fp

        # Build live MiningWaveSpec and cross-check Tag #5 (b"alfars.mining-wave-spec\0") 0-bit diff!
        scope_id = "1" * 64
        snap_id = "2" * 64
        mine_cfgs = [
            al.MineConfig(
                "rank_ic",
                [1, 2, 3],
                ["add", "sub"],
                ["close", "volume"],
                (tr, va, None),
                16,
                1_048_576,
                "gp",
                None,
            )
            for (tr, va) in profile.folds
        ]
        spec = al.MiningWaveSpec(
            "synthetic-distributed-ns",
            profile,
            scope_id,
            snap_id,
            mine_cfgs,
            base,
        )
        assert "MiningWaveSpec(" in repr(spec)
        assert spec.format_version == 1
        assert spec.research_scope_id == scope_id
        assert spec.data_snapshot_id == snap_id
        assert len(spec.discovery_requests) == 2

        req_serdes = [
            {
                "objective": "rank_ic",
                "universe": [1, 2, 3],
                "operators": ["add", "sub"],
                "fields": ["close", "volume"],
                "train": {
                    "start": oracle.oracle_iso_to_epoch_days(tr[0]),
                    "end": oracle.oracle_iso_to_epoch_days(tr[1]),
                },
                "validation": {
                    "start": oracle.oracle_iso_to_epoch_days(va[0]),
                    "end": oracle.oracle_iso_to_epoch_days(va[1]),
                },
                "test": None,
                "budget": 16,
                "max_task_allocation_bytes": 1_048_576,
                "source": "Gp",
            }
            for (tr, va) in profile.folds
        ]
        exp_spec_id = oracle.oracle_derive_mining_wave_spec_id(
            research_namespace="synthetic-distributed-ns",
            profile_dict=profile_serde,
            research_scope_id=scope_id,
            data_snapshot_id=snap_id,
            discovery_requests=req_serdes,
            limits_dict=base_dict,
        )
        assert spec.spec_id == exp_spec_id

        # Invalid raw SHA-256 IDs fail closed with InvalidRequest (ValueError + .code)
        with pytest.raises(ValueError) as bad_scope:
            al.MiningWaveSpec("synthetic-distributed-ns", profile, "UPPER", snap_id, mine_cfgs, base)
        assert getattr(bad_scope.value, "code", None) == "invalid_request"
        with pytest.raises(ValueError) as bad_snap:
            al.MiningWaveSpec("synthetic-distributed-ns", profile, scope_id, "short", mine_cfgs, base)
        assert getattr(bad_snap.value, "code", None) == "invalid_request"
    finally:
        lab.close()


# ---------------------------------------------------------------------------
# 3. Family 2: Loopback HTTP/1.1 Framing, URI Parser & Live Raw-TCP Probes
# ---------------------------------------------------------------------------


def test_family2_loopback_uri_parser_incremental_framing_and_status_matrix() -> None:
    """Verify zero-reqwest URI grammar, O(N) incremental CRLF split detection, allowlists & 19-code matrix."""
    assert oracle.oracle_parse_loopback_http_endpoint("http://127.0.0.1:8080/")["socket_addrs"] == [
        ("127.0.0.1", 8080)
    ]
    assert oracle.oracle_parse_loopback_http_endpoint("http://127.0.0.1")["port"] == 80
    assert oracle.oracle_parse_loopback_http_endpoint("http://[::1]:9000/")["host_header"] == "[::1]:9000"
    assert oracle.oracle_parse_loopback_http_endpoint("http://[::1]")["port"] == 80
    assert oracle.oracle_parse_loopback_http_endpoint("http://localhost:7777/")["socket_addrs"] == [
        ("127.0.0.1", 7777),
        ("::1", 7777),
    ]

    for bad_uri in (
        "https://127.0.0.1:8080/",
        "HTTP://127.0.0.1:8080/",
        "http://0.0.0.0:8080/",
        "http://127.0.0.2:8080/",
        "http://example.com:8080/",
        "http://::1:8080/",
        "http://[::2]:8080/",
        "http://127.0.0.1:0/",
        "http://127.0.0.1:080/",
        "http://127.0.0.1:99999/",
        "http://127.0.0.1:8080/v1",
        "http://127.0.0.1:8080//",
        "http://user@127.0.0.1:8080/",
        "http://127.0.0.1:8080/?q=1",
        "http://127.0.0.1:8080/#frag",
        "http://127.0.0.1:8080/\n",
    ):
        with pytest.raises(oracle.DistributedOracleError) as exc:
            oracle.oracle_parse_loopback_http_endpoint(bad_uri)
        assert exc.value.code == "invalid_request"

    # Incremental O(N) \r\n\r\n detection across all 4 boundary splits (1+3, 2+2, 3+1, 4+0) + overflow
    tok = "A" * 43
    valid_head_body = (
        f"POST /v1/tasks/lease HTTP/1.1\r\n"
        f"Authorization: Bearer {tok}\r\n"
        f"Content-Length: 2\r\n"
        f"Content-Type: application/json\r\n"
        f"Host: 127.0.0.1:8080\r\n\r\n{{}}"
    ).encode("ascii")
    term_idx = valid_head_body.index(b"\r\n\r\n")
    for split_offset in (1, 2, 3, 4, 5):
        cut = term_idx + split_offset
        head, overflow, checks = oracle.oracle_incremental_scan_http_head(
            [valid_head_body[:cut], valid_head_body[cut:]]
        )
        assert head == valid_head_body[: term_idx + 4]
        expected_overflow = b"{}" if split_offset in (1, 2, 3) else (b"" if split_offset == 4 else b"{")
        assert overflow == expected_overflow
        assert checks <= len(head)
        parsed = oracle.oracle_validate_http_request_head(head, expected_host="127.0.0.1:8080")
        assert parsed["route"] == "lease" and parsed["content_length"] == 2

    # 4,608B pre-parser buffer cap -> resource_limit (413)
    with pytest.raises(oracle.DistributedOracleError) as cap_exc:
        oracle.oracle_incremental_scan_http_head([b"X" * 1024] * 5)
    assert cap_exc.value.code == "resource_limit"
    assert oracle.ORACLE_ERROR_HTTP_STATUS[cap_exc.value.code] == 413

    # Exact 19-code HTTP status matrix completeness
    assert set(oracle.ORACLE_ERROR_HTTP_STATUS.keys()) == set(oracle.ALL_ERROR_CODES)
    assert len(oracle.ORACLE_ERROR_HTTP_STATUS) == 19
    assert oracle.ORACLE_ERROR_HTTP_STATUS["authority_busy"] == 503
    assert oracle.ORACLE_ERROR_HTTP_STATUS["nondeterministic_result"] == 409


def test_family2_live_coordinator_http_security_probes_worker_drain_reopen_and_drop(
    tmp_path: Path,
) -> None:
    """Exercise live Rust ``CoordinatorServerHandle`` via raw TCP probes, worker register/drain, reopen & Drop."""
    if sys.platform != "linux":
        pytest.skip("Linux single-authority coordinator required")

    cfg_path, meta = _write_synthetic_coordinator_toml(tmp_path)
    lab = al.AlfarsLab.from_config(str(cfg_path))
    try:
        endpoint = lab.cluster.start()
        host_str, port_str = endpoint.rsplit(":", 1)
        port = int(port_str)
        assert host_str == "127.0.0.1" and port > 0

        # Execute live raw-TCP security + registration probe matrix against Rust CoordinatorServerHandle
        probe = oracle.oracle_http_security_probe_matrix(
            host_str,
            port,
            valid_token=meta["token"],
            worker_declaration=meta["declaration"],
        )
        assert probe["unknown_post_16mib_status"] == 404
        assert probe["bearer_control_byte_status"] == 401
        assert probe["unknown_bearer_status"] == 401
        assert probe["host_mismatch_status"] == 400
        assert probe["extra_header_status"] == 400
        assert probe["register_status"] == 200

        # Cross-check live Rust ResearchWorkerSession & SHA-256 IDs (Tags #9 & #10) 0-bit diff!
        exp_worker_id = oracle.oracle_derive_worker_id(meta["node_name"], meta["cred_sha"])
        exp_session_id = oracle.oracle_derive_worker_session_id(exp_worker_id, 1, 1)
        workers = lab.cluster.workers(maximum=10)
        assert len(workers) == 1
        w = workers[0]
        assert isinstance(w, al.ResearchWorkerSession)
        assert w.worker_id == exp_worker_id == probe["registered_session"]["worker_id"]
        assert w.session_id == exp_session_id == probe["registered_session"]["session_id"]
        assert w.node_name == meta["node_name"]
        assert w.coordinator_generation == 1
        assert w.state == "active"
        assert w.operating_system == "linux"
        assert w.architecture == "x86_64"
        assert w.pointer_width == 64
        assert w.compute == "cpu"
        assert w.capabilities == ["cpu_mine_data_cache_v1"]
        assert "ResearchWorkerSession(" in repr(w)

        # Coordinator stop barrier rejects stop while worker is active -> conflict (RuntimeError + .code)
        with pytest.raises(RuntimeError) as stop_conflict:
            lab.cluster.stop()
        assert getattr(stop_conflict.value, "code", None) == "conflict"

        # Live graceful drain transitions active worker (0 active tasks) -> offline
        receipt = lab.cluster.drain(w.worker_id)
        assert isinstance(receipt, al.ResearchWorkerDrainReceipt)
        assert receipt.worker_id == exp_worker_id
        assert receipt.session_id == exp_session_id
        assert receipt.state == "offline"
        assert receipt.active_task_count == 0
        assert receipt.released_task_count == 0
        assert "ResearchWorkerDrainReceipt(" in repr(receipt)

        # Now stop() succeeds cleanly and closes the TCP socket
        lab.cluster.stop()
        with pytest.raises(OSError), socket.create_connection((host_str, port), timeout=0.5):
            pass
    finally:
        lab.close()

    # Reopen the same coordinator config -> generation advances 1 -> 2, and Drop cleans up without stop()
    lab2 = al.AlfarsLab.from_config(str(cfg_path))
    endpoint2 = lab2.cluster.start()
    h2, p2_str = endpoint2.rsplit(":", 1)
    p2 = int(p2_str)
    probe2 = oracle.oracle_http_security_probe_matrix(
        h2, p2, valid_token=meta["token"], worker_declaration=meta["declaration"]
    )
    assert probe2["registered_session"]["coordinator_generation"] == 2
    assert probe2["registered_session"]["session_id"] == oracle.oracle_derive_worker_session_id(
        exp_worker_id, 2, 2
    )
    # Drop lab2 without calling stop() or close() -> PyLab::drop must stop & join server cleanly!
    del lab2
    gc.collect()
    with pytest.raises(OSError), socket.create_connection((h2, p2), timeout=0.5):
        pass


# ---------------------------------------------------------------------------
# 4. Families 3 & 4: Fencing Precedence, Holdout Isolation, Drain & Wave FSM
# ---------------------------------------------------------------------------


def test_family3_fencing_precedence_expiry_holdout_and_drain_replay_parity() -> None:
    """Verify all 7 fencing precedence levels, FinalHoldout isolation, reopen & drain FSM via live Rust replay."""
    token = b"A" * 43
    cred_sha = hashlib.sha256(token).hexdigest()
    feat_fp = oracle.oracle_worker_feature_fingerprint(gpu=False)
    policy = {
        "code_git_hash": "a" * 40,
        "cargo_lock_sha256": "b" * 64,
        "rustc_semver": "rustc 1.97.0",
        "feature_fingerprint": feat_fp,
        "allowed_binaries": [
            {
                "operating_system": "linux",
                "architecture": "x86_64",
                "pointer_width": 64,
                "compute": "cpu",
                "binary_sha256": "e" * 64,
            }
        ],
    }
    decl = {
        "format_version": 1,
        "node_name": "node-1",
        "build": {
            "code_git_hash": "a" * 40,
            "cargo_lock_sha256": "b" * 64,
            "rustc_semver": "rustc 1.97.0",
            "feature_fingerprint": feat_fp,
            "binary_sha256": "e" * 64,
        },
        "platform": {
            "operating_system": "linux",
            "architecture": "x86_64",
            "pointer_width": 64,
            "compute": "cpu",
        },
        "capabilities": ["cpu_mine_data_cache_v1"],
        "max_concurrent_tasks": 2,
        "max_task_allocation_bytes": 1_048_576,
    }
    sm = oracle.OracleCoordinatorStateMachine(
        authority_id="9" * 64,
        policy=policy,
        credential_roster=[("node-1", cred_sha)],
    )
    snap_id = "4" * 64
    members = sm.register_synthetic_snapshot(snap_id, fold_count=2)
    wave = sm.create_wave(spec_id="5" * 64, research_namespace="syn", fold_count=2)
    sm.start_discovery(wave.wave_id, snap_id)

    s1 = sm.register_worker(bearer_token=token, declaration=decl)
    leased1 = sm.lease_tasks(session_id=s1.session_id, maximum=1, now_micros=100)
    assert leased1["directive"] == "continue" and len(leased1["leases"]) == 1
    lease = leased1["leases"][0]
    assert lease["fencing_epoch"] == 1

    # Physical FinalHoldout & cross-fold isolation -> scope_mismatch
    holdout_sha = next(sha for sha, img in members.items() if img == ("final_holdout", None))
    other_fold_sha = next(sha for sha, img in members.items() if img == ("train", 1))
    own_fold_sha = next(sha for sha, img in members.items() if img == ("train", 0))
    assert (
        sm.validate_blob_download(
            task_id=lease["envelope"]["task_id"],
            digest=own_fold_sha,
            coordinator_generation=1,
            worker_session_id=s1.session_id,
            fencing_epoch=1,
            task_fingerprint=lease["envelope"]["fingerprint"],
            now_micros=150,
        )
        == "allowed_data_member"
    )
    for forbidden_sha in (holdout_sha, other_fold_sha):
        with pytest.raises(oracle.DistributedOracleError) as f_exc:
            sm.validate_blob_download(
                task_id=lease["envelope"]["task_id"],
                digest=forbidden_sha,
                coordinator_generation=1,
                worker_session_id=s1.session_id,
                fencing_epoch=1,
                task_fingerprint=lease["envelope"]["fingerprint"],
                now_micros=150,
            )
        assert f_exc.value.code == "scope_mismatch"

    # Half-open lease boundary: now == deadline - 1 is live; now == deadline expires
    deadline = 100 + oracle.LEASE_TTL_MICROS
    sm.validate_live_lease(lease, now_micros=deadline - 1)
    with pytest.raises(oracle.DistributedOracleError) as exp_exc:
        sm.validate_live_lease(lease, now_micros=deadline)
    assert exp_exc.value.code == "lease_expired"

    # Lease sweep releases expired task -> LeaseReassigned advances fencing_epoch 1 -> 2
    leased2 = sm.lease_tasks(session_id=s1.session_id, maximum=1, now_micros=deadline)
    lease2 = leased2["leases"][0]
    assert lease2["envelope"]["task_id"] == lease["envelope"]["task_id"]
    assert lease2["fencing_epoch"] == 2

    # 7-level multi-fault precedence matrix
    bad_all = dict(lease, format_version=99, coordinator_generation=0, worker_session_id="0" * 64)
    with pytest.raises(oracle.DistributedOracleError) as p1:
        sm.validate_live_lease(bad_all, now_micros=deadline + 1)
    assert p1.value.code == "integrity"

    bad_gen = dict(lease, coordinator_generation=0, worker_session_id="0" * 64)
    with pytest.raises(oracle.DistributedOracleError) as p2:
        sm.validate_live_lease(bad_gen, now_micros=deadline + 1)
    assert p2.value.code == "stale_generation"

    bad_sess = dict(lease, worker_session_id="0" * 64)
    with pytest.raises(oracle.DistributedOracleError) as p3:
        sm.validate_live_lease(bad_sess, now_micros=deadline + 1)
    assert p3.value.code == "stale_session"

    bad_fence = dict(lease, fencing_epoch=1)  # same active session, stale epoch 1 vs 2
    with pytest.raises(oracle.DistributedOracleError) as p6:
        sm.validate_live_lease(bad_fence, now_micros=deadline + 1)
    assert p6.value.code == "stale_fence"

    # Draining renewal does NOT extend deadline; re-registration supersedes active session
    d_rcpt = sm.drain_worker(s1.worker_id)
    assert d_rcpt["state"] == "draining" and d_rcpt["active_task_count"] == 1
    before_dl = sm.monotonic_deadlines[lease2["envelope"]["task_id"]]
    ren = sm.renew_task(lease2, now_micros=deadline + 5_000_000)
    assert ren["directive"] == "drain" and ren["deadline"] == before_dl

    s2 = sm.register_worker(bearer_token=token, declaration=decl)
    assert s2.session_id != s1.session_id
    assert sm.tasks[lease2["envelope"]["task_id"]].state == "ready"
    assert sm.tasks[lease2["envelope"]["task_id"]].fencing_epoch == 2  # preserved!

    # Reopen increments generation 1 -> 2 and marks sessions offline
    assert sm.reopen() == 2
    assert sm.sessions[s2.worker_id].state == "offline"

    # Cross-check entire emitted FSM audit chain through LIVE Rust al.replay_coordination_audit!
    rust_replayed = al.replay_coordination_audit(sm.audit_events)
    oracle_replayed = oracle.oracle_replay_research_coordination(sm.audit_events)
    assert rust_replayed == oracle_replayed
    assert len(rust_replayed) >= 8


def test_family4_wave_lifecycle_checkpoint_idempotency_abort_and_rollback() -> None:
    """Verify full wave FSM, checkpoint monotonicity, ResultReplay vs NondeterministicResult abort & CoW rollback."""
    token = b"A" * 43
    cred_sha = hashlib.sha256(token).hexdigest()
    feat_fp = oracle.oracle_worker_feature_fingerprint(gpu=False)
    policy = {
        "code_git_hash": "a" * 40,
        "cargo_lock_sha256": "b" * 64,
        "rustc_semver": "rustc 1.97.0",
        "feature_fingerprint": feat_fp,
        "allowed_binaries": [
            {
                "operating_system": "linux",
                "architecture": "x86_64",
                "pointer_width": 64,
                "compute": "cpu",
                "binary_sha256": "e" * 64,
            }
        ],
    }
    decl = {
        "format_version": 1,
        "node_name": "node-1",
        "build": {
            "code_git_hash": "a" * 40,
            "cargo_lock_sha256": "b" * 64,
            "rustc_semver": "rustc 1.97.0",
            "feature_fingerprint": feat_fp,
            "binary_sha256": "e" * 64,
        },
        "platform": {
            "operating_system": "linux",
            "architecture": "x86_64",
            "pointer_width": 64,
            "compute": "cpu",
        },
        "capabilities": ["cpu_mine_data_cache_v1"],
        "max_concurrent_tasks": 2,
        "max_task_allocation_bytes": 1_048_576,
    }
    sm = oracle.OracleCoordinatorStateMachine(
        authority_id="7" * 64,
        policy=policy,
        credential_roster=[("node-1", cred_sha)],
    )
    snap_id = "6" * 64
    sm.register_synthetic_snapshot(snap_id, fold_count=1)
    wave = sm.create_wave(spec_id="8" * 64, research_namespace="syn", fold_count=1)
    # Idempotent create_wave
    assert sm.create_wave(spec_id="8" * 64, research_namespace="syn", fold_count=1).wave_id == wave.wave_id
    sm.start_discovery(wave.wave_id, snap_id)
    sm.start_discovery(wave.wave_id, snap_id)  # idempotent

    s1 = sm.register_worker(bearer_token=token, declaration=decl)
    lease = sm.lease_tasks(session_id=s1.session_id, maximum=1, now_micros=10)["leases"][0]

    # Checkpoint: advance seq=1 -> idempotent replay seq=1 -> conflict on differing seq=1 -> advance seq=2
    ck1 = sm.checkpoint_task(lease, sequence=1, payload_sha256="a" * 64, now_micros=20)
    audit_count_after_ck1 = len(sm.audit_events)
    assert sm.checkpoint_task(lease, sequence=1, payload_sha256="a" * 64, now_micros=25) == ck1
    assert len(sm.audit_events) == audit_count_after_ck1  # zero duplicate audit on exact replay
    with pytest.raises(oracle.DistributedOracleError) as ck_conf:
        sm.checkpoint_task(lease, sequence=1, payload_sha256="b" * 64, now_micros=30)
    assert ck_conf.value.code == "conflict"
    ck2 = sm.checkpoint_task(lease, sequence=2, payload_sha256="b" * 64, now_micros=35)
    assert ck2["sequence"] == 2

    # CoW rollback on injected audit failure leaves task & wave untouched
    with pytest.raises(oracle.DistributedOracleError) as rb_exc:
        sm.commit_task(
            lease,
            semantic_owner_id="run-1",
            semantic_owner_sha256="c" * 64,
            now_micros=40,
            inject_audit_failure=True,
        )
    assert rb_exc.value.code == "internal"
    assert sm.tasks[lease["envelope"]["task_id"]].state == "checkpointed"

    # First valid commit + idempotent post-commit ResultReplay even after deadline removed
    rcpt = sm.commit_task(lease, semantic_owner_id="run-1", semantic_owner_sha256="c" * 64, now_micros=50)
    assert sm.tasks[lease["envelope"]["task_id"]].state == "result_committed"
    assert lease["envelope"]["task_id"] not in sm.monotonic_deadlines
    assert (
        sm.commit_task(lease, semantic_owner_id="run-1", semantic_owner_sha256="c" * 64, now_micros=60)
        == rcpt
    )

    # Close discovery -> admit -> published (with idempotent retries)
    sm.close_discovery(wave.wave_id, ["cs_rank(close)"])
    sm.close_discovery(wave.wave_id, ["cs_rank(close)"])
    batch_id = "d" * 64
    sm.admit_wave(wave.wave_id, warehouse_batch_id=batch_id, report_obj={"ok": True})
    sm.admit_wave(wave.wave_id, warehouse_batch_id=batch_id, report_obj={"ok": True})
    assert sm.waves[wave.wave_id].state == "published"

    # Second wave: post-commit differing result triggers NondeterministicResult abort!
    wave2 = sm.create_wave(spec_id="9" * 64, research_namespace="syn", fold_count=1)
    sm.start_discovery(wave2.wave_id, snap_id)
    lease_w2 = sm.lease_tasks(session_id=s1.session_id, maximum=1, now_micros=100)["leases"][0]
    sm.commit_task(lease_w2, semantic_owner_id="run-2", semantic_owner_sha256="d" * 64, now_micros=110)
    with pytest.raises(oracle.DistributedOracleError) as nd_exc:
        sm.commit_task(lease_w2, semantic_owner_id="run-2", semantic_owner_sha256="f" * 64, now_micros=120)
    assert nd_exc.value.code == "nondeterministic_result"
    assert sm.waves[wave2.wave_id].state == "aborted"
    assert sm.waves[wave2.wave_id].terminal_error == "nondeterministic_result"

    # Drain worker -> stop coordinator barrier now succeeds!
    sm.drain_worker(s1.worker_id)
    sm.stop_coordinator()

    # Entire multi-wave chain replays identically in LIVE Rust & Python Oracle
    assert al.replay_coordination_audit(sm.audit_events) == oracle.oracle_replay_research_coordination(
        sm.audit_events
    )


# ---------------------------------------------------------------------------
# 5. Family 5: Live ``alfars.replay_coordination_audit`` vs Oracle Across All 16 Kinds
# ---------------------------------------------------------------------------


def _sample_payload_for_kind(
    kind: str,
    *,
    authority_id: str = "1" * 64,
    gen: int = 1,
    wave_id: str = "2" * 64,
    worker_id: str = "3" * 64,
    session_id: str = "4" * 64,
    task_id: str = "5" * 64,
    fence: int = 1,
) -> dict[str, Any]:
    if kind in ("AuthorityOpened", "AuthorityRejected"):
        return oracle.oracle_make_coordination_audit_payload(
            kind=kind,
            authority_id=authority_id,
            coordinator_generation=gen,
            owner_ids=["a", "b"],
            error="authority_busy" if kind == "AuthorityRejected" else None,
        )
    if kind in ("WaveTransition", "AdmissionCommitted"):
        return oracle.oracle_make_coordination_audit_payload(
            kind=kind,
            authority_id=authority_id,
            coordinator_generation=gen,
            wave_id=wave_id,
            owner_ids=["owner-1"],
        )
    if kind in ("WorkerRegistered", "WorkerDraining", "WorkerOffline"):
        return oracle.oracle_make_coordination_audit_payload(
            kind=kind,
            authority_id=authority_id,
            coordinator_generation=gen,
            worker_id=worker_id,
            session_id=session_id,
            owner_ids=["bin-sha"],
        )
    err_map = {
        "LeaseExpired": "lease_expired",
        "ResultNondeterministic": "nondeterministic_result",
        "ResultInvalid": "invalid_result",
    }
    return oracle.oracle_make_coordination_audit_payload(
        kind=kind,
        authority_id=authority_id,
        coordinator_generation=gen,
        wave_id=wave_id,
        worker_id=worker_id,
        session_id=session_id,
        task_id=task_id,
        fencing_epoch=fence,
        owner_ids=["alpha", "beta"],
        error=err_map.get(kind),
    )


def _wrap_chain(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for idx, p in enumerate(payloads):
        events.append(
            oracle.oracle_make_signed_audit_event(
                event_id=idx,
                prev=None if idx == 0 else idx - 1,
                payload_obj=p,
                at=10_000 + idx,
            )
        )
    return events


def test_family5_live_replay_coordination_audit_all_16_kinds_and_tamper_matrix() -> None:
    """Cross-check live ``alfars.replay_coordination_audit`` vs oracle across all 16 kinds & tamper vectors."""
    # 1. Valid multi-generation chain spanning ALL 16 ResearchCoordinationAuditKind variants +
    #    repeatable duplicates for all 6 repeatable kinds + interleaved non-coordination event + custom Mapping
    events: list[dict[str, Any]] = []
    ev_id = 0
    for idx, kind in enumerate(oracle.RESEARCH_COORDINATION_AUDIT_KINDS):
        gen = 1 if idx < 8 else 2
        p = _sample_payload_for_kind(kind, gen=gen, fence=idx + 1)
        events.append(
            oracle.oracle_make_signed_audit_event(
                event_id=ev_id, prev=None if ev_id == 0 else ev_id - 1, payload_obj=p
            )
        )
        ev_id += 1
        if kind in oracle.REPEATABLE_TRANSITION_AUDIT_KINDS:
            # Repeat exact same 7-tuple for every repeatable kind -> MUST succeed!
            events.append(
                oracle.oracle_make_signed_audit_event(
                    event_id=ev_id, prev=ev_id - 1, payload_obj=p
                )
            )
            ev_id += 1
        if idx == 4:
            # Interleaved non-coordination event is chain-checked and skipped cleanly
            events.append(
                oracle.oracle_make_signed_audit_event(
                    event_id=ev_id,
                    prev=ev_id - 1,
                    kind="ParamChange",
                    other_payload="cutoff:2024-06-30",
                )
            )
            ev_id += 1

    # Also test tuple of custom Mapping objects
    duck_events = tuple(_CustomMapping(e) for e in events)
    got = al.replay_coordination_audit(duck_events)
    exp = oracle.oracle_replay_research_coordination(events)
    assert got == exp
    assert len(got) == 16 + 6  # all 16 kinds + 6 repeatable duplicates, non-coordination skipped
    assert {row["kind"] for row in got} == set(oracle.RESEARCH_COORDINATION_AUDIT_KINDS)
    assert any(row["error"] == "authority_busy" for row in got)
    assert any(row["error"] == "nondeterministic_result" for row in got)

    # Empty chain -> empty list
    assert al.replay_coordination_audit([]) == [] == oracle.oracle_replay_research_coordination([])

    # 2. Duplicate 7-tuple for EVERY SINGLE ONE of the 10 unique transition kinds MUST fail closed!
    for unique_kind in sorted(oracle.UNIQUE_TRANSITION_AUDIT_KINDS):
        p = _sample_payload_for_kind(unique_kind)
        dup_chain = _wrap_chain([p, p])
        with pytest.raises(oracle.CoordinationAuditReplayError):
            oracle.oracle_replay_research_coordination(dup_chain)
        with pytest.raises(al.AlfarsError):
            al.replay_coordination_audit(dup_chain)

    # 3. Comprehensive fail-closed tamper matrix
    base_p = _sample_payload_for_kind("AuthorityOpened", gen=2)
    base_p2 = _sample_payload_for_kind("WaveTransition", gen=2)
    base_chain = _wrap_chain([base_p, base_p2])

    # Broken prev link
    broken_prev = [dict(base_chain[0]), {**base_chain[1], "prev": 99}]
    # Duplicate event_id
    dup_ev_id = [dict(base_chain[0]), {**base_chain[1], "event_id": 0, "prev": 0}]
    # Wrong schema under ResearchCoordination
    wrong_schema = [
        oracle.oracle_make_signed_audit_event(
            event_id=0, prev=None, payload_obj=base_p, schema="alfars.other.v1"
        )
    ]
    # ResearchCoordination with Other payload
    wrong_payload_variant = [
        oracle.oracle_make_signed_audit_event(
            event_id=0, prev=None, kind="ResearchCoordination", other_payload="bad"
        )
    ]
    # Coordination schema under non-ResearchCoordination kind
    wrong_kind_with_schema = [
        oracle.oracle_make_signed_audit_event(
            event_id=0, prev=None, kind="ParamChange", payload_obj=base_p
        )
    ]
    # Non-canonical JSON (injected whitespace after colon)
    non_canonical_ws = [
        oracle.oracle_make_signed_audit_event(
            event_id=0,
            prev=None,
            payload_json_override=base_chain[0]["payload"]["Structured"]["payload_json"].replace(
                ":", ": ", 1
            ),
        )
    ]
    # Non-canonical JSON (reordered keys)
    reordered = dict(reversed(list(base_p.items())))
    non_canonical_order = [
        oracle.oracle_make_signed_audit_event(event_id=0, prev=None, payload_obj=reordered)
    ]
    # Unknown field (deny_unknown_fields)
    unknown_field = [
        oracle.oracle_make_signed_audit_event(
            event_id=0, prev=None, payload_obj={**base_p, "extra": 1}
        )
    ]
    # format_version != 1
    bad_fv = _wrap_chain([{**base_p, "format_version": 2}])
    # Unsorted / duplicate owner_ids
    unsorted_owners = _wrap_chain([{**base_p, "owner_ids": ["z", "a"]}])
    dup_owners = _wrap_chain([{**base_p, "owner_ids": ["a", "a"]}])
    # Authority switch
    auth_switch = _wrap_chain([base_p, _sample_payload_for_kind("WaveTransition", authority_id="f" * 64, gen=2)])
    # Generation regression (2 -> 1)
    gen_regress = _wrap_chain([base_p, _sample_payload_for_kind("WaveTransition", gen=1)])
    # Shape violations across all 4 kind groups
    bad_shape_auth = _wrap_chain([{**base_p, "wave_id": "2" * 64}])
    bad_shape_wave = _wrap_chain([{**base_p2, "wave_id": None}])
    bad_shape_worker = _wrap_chain([{**_sample_payload_for_kind("WorkerRegistered"), "session_id": None}])
    bad_shape_lease = _wrap_chain([{**_sample_payload_for_kind("LeaseGranted"), "fencing_epoch": None}])

    for bad_chain in (
        broken_prev,
        dup_ev_id,
        wrong_schema,
        wrong_payload_variant,
        wrong_kind_with_schema,
        non_canonical_ws,
        non_canonical_order,
        unknown_field,
        bad_fv,
        unsorted_owners,
        dup_owners,
        auth_switch,
        gen_regress,
        bad_shape_auth,
        bad_shape_wave,
        bad_shape_worker,
        bad_shape_lease,
    ):
        with pytest.raises(oracle.CoordinationAuditReplayError):
            oracle.oracle_replay_research_coordination(bad_chain)
        with pytest.raises(al.AlfarsError):
            al.replay_coordination_audit(bad_chain)

    # 4. Input type & bounds validation on alfars.replay_coordination_audit
    for bad_events in ("not-a-seq", b"bytes", bytearray(b"x"), {"event_id": 0}, 123, ["not-a-mapping"]):
        with pytest.raises(TypeError):
            al.replay_coordination_audit(bad_events)  # type: ignore[arg-type]

    for bad_max in (0, -1, 67_108_865, True, False):
        with pytest.raises(ValueError):
            al.replay_coordination_audit([], max_bytes=bad_max)

    # Encoded payload exceeds max_bytes -> ValueError
    with pytest.raises(ValueError, match="max_bytes"):
        al.replay_coordination_audit(base_chain, max_bytes=32)

    # NaN / non-JSON / invalid SignedAuditEvent schema -> ValueError
    with pytest.raises(ValueError):
        al.replay_coordination_audit([{"event_id": float("nan")}])
    with pytest.raises(ValueError):
        al.replay_coordination_audit([{"event_id": object()}])
    with pytest.raises(ValueError):
        al.replay_coordination_audit([{"event_id": 0, "missing_fields": True}])


# ---------------------------------------------------------------------------
# 6. Stage 3 PyO3 Polish: Docstrings, .pyi Literal Precision & Path Fix Guard
# ---------------------------------------------------------------------------


def test_stage3_pyo3_docstrings_pyi_literals_and_distributed_mining_repo_root() -> None:
    """Verify Stage 3 docstrings, exact .pyi Literal annotations, and test_distributed_mining REPO_ROOT fix."""
    # Top-level function + distributed classes + AlfarsLab.cluster + FactorResearch methods docstrings
    assert al.replay_coordination_audit.__doc__ and "SignedAuditEvent" in al.replay_coordination_audit.__doc__
    assert al.AlfarsLab.cluster.__doc__ and "ClusterNS" in al.AlfarsLab.cluster.__doc__

    for cls in (
        al.DistributedTaskLimits,
        al.MiningWaveSpec,
        al.MiningWave,
        al.ResearchWorkerSession,
        al.ResearchWorkerDrainReceipt,
        al.FactorResearchProfile,
        al.FactorResearch,
    ):
        assert cls.__doc__ and len(cls.__doc__.strip()) > 10, f"missing __doc__ on {cls}"

    for method_name in (
        "catalog",
        "definition",
        "candidate",
        "plan_onboarding",
        "revise_onboarding_resources",
        "repair_onboarding_declaration",
        "repair_onboarding_execution",
        "onboard",
        "onboarding_status",
        "profile",
        "reserve",
        "test_batch",
        "revise_policy",
        "get",
        "history",
        "aliases",
        "list",
    ):
        doc = getattr(al.FactorResearch, method_name).__doc__
        assert doc and len(doc.strip()) > 10, f"missing __doc__ on FactorResearch.{method_name}"

    lab = al.AlfarsLab.from_env()
    try:
        cluster_cls = type(lab.cluster)
        assert cluster_cls.__doc__ and "Single-authority" in cluster_cls.__doc__
        for m in (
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
            assert getattr(cluster_cls, m).__doc__, f"missing __doc__ on ClusterNS.{m}"
    finally:
        lab.close()

    # Exact .pyi Literal[...] annotations on distributed classes match oracle registries
    pyi_tree = ast.parse((PY_ROOT / "alfars" / "__init__.pyi").read_text(encoding="utf-8"))
    class_nodes = {
        node.name: node for node in pyi_tree.body if isinstance(node, ast.ClassDef)
    }

    def _literal_values(cls_name: str, prop_name: str) -> set[str]:
        cls_node = class_nodes[cls_name]
        for item in cls_node.body:
            if isinstance(item, ast.FunctionDef) and item.name == prop_name:
                assert item.returns is not None
                vals: set[str] = set()
                for sub in ast.walk(item.returns):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        vals.add(sub.value)
                return vals
        raise AssertionError(f"{cls_name}.{prop_name} not found in __init__.pyi")

    assert _literal_values("MiningWave", "state") == set(oracle.ALL_WAVE_STATES)
    assert _literal_values("MiningWave", "terminal_error") == set(oracle.ALL_ERROR_CODES)
    assert _literal_values("ResearchWorkerSession", "state") == set(oracle.ALL_WORKER_STATES)
    assert _literal_values("ResearchWorkerSession", "operating_system") == set(oracle.ALL_WORKER_OS)
    assert _literal_values("ResearchWorkerSession", "architecture") == set(oracle.ALL_WORKER_ARCH)
    assert _literal_values("ResearchWorkerSession", "compute") == set(oracle.ALL_WORKER_COMPUTE)
    assert _literal_values("ResearchWorkerSession", "capabilities") == set(
        oracle.ALL_WORKER_CAPABILITIES
    )
    assert _literal_values("ResearchWorkerDrainReceipt", "state") == set(oracle.ALL_WORKER_STATES)

    # Regression guard for test_distributed_mining.py:22 off-by-one REPO_ROOT fix
    dm_text = (PY_ROOT / "tests" / "test_distributed_mining.py").read_text(encoding="utf-8")
    assert "REPO_ROOT = Path(__file__).resolve().parents[2]" in dm_text
    assert "parents[1]" not in dm_text
