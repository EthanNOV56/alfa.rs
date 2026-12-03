"""CR-091 typed ResearchBundle surface and independent transport anchors.

The composed fixture reuses the governed real-lake B19 Strat/Opt and B21 T3
owners. It is regression/lower-bound evidence, not external financial truth or
a claim that those independently dated owners form one common-date chain.
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import re
import struct
import subprocess
import sys
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path

import pytest
import test_factor_warehouse as _factor_warehouse
import test_lib_surface as _lib_surface

import alfars as al
from alfars import _core

strat_factor_journey = _factor_warehouse.strat_factor_journey
strat_journey = _factor_warehouse.strat_journey

_BUNDLE_LIMITS = {
    "max_roots": 8,
    "max_entries": 4096,
    "max_edges": 16_384,
    "max_code_hashes": 4096,
    "max_depth": 256,
    "max_name_bytes": 4096,
    "max_manifest_bytes": 128 * 1024**2,
    "max_blob_bytes": 1024**3,
    "max_archive_bytes": 4 * 1024**3,
    "max_payload_bytes": 4 * 1024**3,
    "max_task_allocation_bytes": 4 * 1024**3,
}
_STORE_LIMITS = {
    "schema": "alfars-python-research-bundle-v1",
    "max_key_bytes": 4096,
    "max_record_bytes": 1024**3,
    "max_records": 8192,
    "max_state_bytes": 8 * 1024**3,
    "max_stale_tmp_entries": 128,
    "max_task_allocation_bytes": 4 * 1024**3,
}
_READ_LIMITS = {
    "max_artifact_bytes": 1024**3,
    "max_task_allocation_bytes": 4 * 1024**3,
}
_USIZE_FIELDS = {
    "max_roots",
    "max_entries",
    "max_edges",
    "max_code_hashes",
    "max_depth",
    "max_name_bytes",
    "max_task_allocation_bytes",
}
_U64_FIELDS = {
    "max_manifest_bytes",
    "max_blob_bytes",
    "max_archive_bytes",
    "max_payload_bytes",
}
_STORE_USIZE_FIELDS = {
    "max_key_bytes",
    "max_records",
    "max_stale_tmp_entries",
    "max_task_allocation_bytes",
}
_STORE_U64_FIELDS = {"max_record_bytes", "max_state_bytes"}
_MANIFEST_KEYS = (
    "format",
    "format_version",
    "media_type",
    "composition",
    "producer",
    "roots",
    "owners",
    "edges",
    "code_hashes",
    "blob_count",
    "payload_bytes",
    "bundle_id",
)
_IDENTITY_DOMAIN = b"alfars.research-bundle.identity.v1\0"
_BLOB_NAME = re.compile(r"blobs/sha256/([0-9a-f]{64})\Z")


def _unpack_from(fmt: str, raw: bytes, offset: int) -> tuple[int, ...]:
    width = struct.calcsize(fmt)
    assert 0 <= offset <= len(raw) - width
    return struct.unpack_from(fmt, raw, offset)


def _verify_archive_stdlib(path: Path) -> dict[str, object]:
    """Verify the closed Stored-ZIP and hashes without alfars decoding."""
    raw = path.read_bytes()
    assert path.suffix == ".alfars-bundle"
    assert len(raw) >= 22
    eocd_offset = len(raw) - 22
    (
        signature,
        disk,
        central_disk,
        entries_on_disk,
        entry_count,
        central_size,
        central_offset,
        comment_length,
    ) = _unpack_from("<IHHHHIIH", raw, eocd_offset)
    assert signature == 0x06054B50
    assert disk == central_disk == comment_length == 0
    assert entries_on_disk == entry_count
    assert 0 < entry_count < 0xFFFF
    assert central_offset + central_size == eocd_offset

    central: list[dict[str, int | bytes]] = []
    cursor = central_offset
    for _ in range(entry_count):
        fields = _unpack_from("<IHHHHHHIIIHHHHHII", raw, cursor)
        (
            signature,
            made_by,
            version_needed,
            flags,
            method,
            dos_time,
            dos_date,
            crc32,
            compressed_size,
            uncompressed_size,
            name_length,
            extra_length,
            file_comment_length,
            disk_start,
            internal_attributes,
            external_attributes,
            local_offset,
        ) = fields
        assert signature == 0x02014B50
        assert made_by == 0x030A
        assert version_needed == 10
        assert flags == method == dos_time == 0
        assert dos_date == 0x0021
        assert compressed_size == uncompressed_size < 0xFFFFFFFF
        assert extra_length == file_comment_length == disk_start == internal_attributes == 0
        assert external_attributes == 0x81240000
        name_start = cursor + 46
        name = raw[name_start : name_start + name_length]
        assert len(name) == name_length
        name.decode("ascii")
        central.append(
            {
                "name": name,
                "crc32": crc32,
                "size": uncompressed_size,
                "local_offset": local_offset,
            }
        )
        cursor = name_start + name_length
    assert cursor == central_offset + central_size

    payloads: dict[str, bytes] = {}
    cursor = 0
    for entry in central:
        assert entry["local_offset"] == cursor
        fields = _unpack_from("<IHHHHHIIIHH", raw, cursor)
        (
            signature,
            version_needed,
            flags,
            method,
            dos_time,
            dos_date,
            crc32,
            compressed_size,
            uncompressed_size,
            name_length,
            extra_length,
        ) = fields
        assert signature == 0x04034B50
        assert version_needed == 10
        assert flags == method == dos_time == extra_length == 0
        assert dos_date == 0x0021
        assert compressed_size == uncompressed_size == entry["size"]
        assert crc32 == entry["crc32"]
        name_start = cursor + 30
        name_raw = raw[name_start : name_start + name_length]
        assert name_raw == entry["name"]
        payload_start = name_start + name_length
        payload = raw[payload_start : payload_start + uncompressed_size]
        assert len(payload) == uncompressed_size
        assert zlib.crc32(payload) & 0xFFFFFFFF == crc32
        name = name_raw.decode("ascii")
        assert name not in payloads
        payloads[name] = payload
        cursor = payload_start + uncompressed_size
    assert cursor == central_offset

    names = list(payloads)
    assert names[0] == "manifest.json"
    assert names[1:] == sorted(names[1:])
    assert all(_BLOB_NAME.fullmatch(name) for name in names[1:])

    with zipfile.ZipFile(path) as archive:
        assert archive.comment == b""
        assert archive.namelist() == names
        for info, entry in zip(archive.infolist(), central, strict=True):
            assert info.filename == entry["name"].decode("ascii")
            assert info.compress_type == zipfile.ZIP_STORED
            assert info.flag_bits == 0
            assert info.date_time == (1980, 1, 1, 0, 0, 0)
            assert info.CRC == entry["crc32"]
            assert info.compress_size == info.file_size == entry["size"]
            assert info.extra == info.comment == b""
            assert info.create_system == 3
            assert info.create_version == info.extract_version == 10
            assert info.internal_attr == 0
            assert info.external_attr == 0x81240000
            assert info.header_offset == entry["local_offset"]
            assert archive.read(info) == payloads[info.filename]

    manifest_bytes = payloads["manifest.json"]
    assert manifest_bytes.endswith(b"}") and not manifest_bytes.endswith(b"\n")
    manifest = json.loads(manifest_bytes)
    assert tuple(manifest) == _MANIFEST_KEYS
    canonical = json.dumps(manifest, ensure_ascii=False, separators=(",", ":")).encode()
    assert canonical == manifest_bytes
    assert manifest["format"] == "alfars-research-bundle"
    assert manifest["format_version"] == 1
    assert manifest["media_type"] == "application/vnd.alfars.research-bundle.v1+zip"
    assert manifest["composition"] == "composed_independent_evidence"
    assert manifest["producer"]["operating_system"] == "linux"
    assert manifest["producer"]["execution_target"] == "cpu"

    identity = {key: value for key, value in manifest.items() if key != "bundle_id"}
    identity_bytes = json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode()
    expected_id = (
        "rb1-"
        + hashlib.sha256(
            _IDENTITY_DOMAIN + struct.pack(">Q", len(identity_bytes)) + identity_bytes
        ).hexdigest()
    )
    assert manifest["bundle_id"] == expected_id

    digest_sizes: dict[str, int] = {}
    for owner in manifest["owners"]:
        digest = owner["sha256"]
        size = owner["size"]
        assert re.fullmatch(r"[0-9a-f]{64}", digest)
        previous = digest_sizes.setdefault(digest, size)
        assert previous == size
        blob = payloads[f"blobs/sha256/{digest}"]
        assert len(blob) == size
        assert hashlib.sha256(blob).hexdigest() == digest
    assert set(names[1:]) == {f"blobs/sha256/{digest}" for digest in digest_sizes}
    assert manifest["blob_count"] == len(digest_sizes)
    assert manifest["payload_bytes"] == sum(digest_sizes.values())

    root_kinds = [root["kind"] for root in manifest["roots"]]
    assert root_kinds
    assert set(root_kinds) <= {"strat_run", "opt_run", "account_backtest"}
    return {
        "archive_sha256": hashlib.sha256(raw).hexdigest(),
        "manifest": manifest,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "member_names": names,
    }


def _open_research_store(root: Path):
    return al.AlfarsLab.from_research_store(root, **_STORE_LIMITS)


def _assert_required_signature(call, positional: tuple[str, ...], keyword_only: tuple[str, ...]):
    parameters = inspect.signature(call).parameters
    assert tuple(parameters) == positional + keyword_only
    for name in positional:
        assert parameters[name].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        assert parameters[name].default is inspect.Parameter.empty
    for name in keyword_only:
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert parameters[name].default is inspect.Parameter.empty


@dataclass(frozen=True)
class _ComposedBundleJourney:
    archive: Path
    destination_root: Path
    manifest: al.ResearchBundleManifest
    receipt: al.ResearchBundleImportReceipt


@pytest.fixture(scope="module")
def composed_bundle_journey(
    tmp_path_factory: pytest.TempPathFactory,
    strat_journey,
) -> _ComposedBundleJourney:
    """Compose accepted real owners without inventing cross-owner date alignment."""
    tmp_path = tmp_path_factory.mktemp("research-bundle-python")
    opt_run, account_backtest = _lib_surface._lib_owner_backed_account_run(strat_journey)
    roots = [
        al.ResearchBundleRoot.account_backtest(account_backtest),
        al.ResearchBundleRoot.strat_run(strat_journey.model),
        al.ResearchBundleRoot.opt_run(opt_run),
    ]
    archive = tmp_path / "composed-independent-evidence.alfars-bundle"
    manifest = strat_journey.lab.bundle.export(roots, archive, **_BUNDLE_LIMITS)

    destination_root = tmp_path / "destination-store"
    destination_root.mkdir(mode=0o700)
    destination = _open_research_store(destination_root)
    receipt = destination.bundle.import_file(archive, **_BUNDLE_LIMITS)
    with pytest.raises(KeyError) as error:
        destination.bundle.import_file(
            tmp_path / "missing.alfars-bundle",
            **_BUNDLE_LIMITS,
        )
    assert str(tmp_path) not in str(error.value)
    # ExceptionInfo retains the traceback frame, whose locals include the
    # durable Lab. Drop it before collecting so the root lock is released.
    del error
    del destination
    gc.collect()
    return _ComposedBundleJourney(archive, destination_root, manifest, receipt)


def test_research_bundle_sugar_forwards_paths_and_caps_without_policy():
    repo_root = Path(__file__).resolve().parents[1]
    lab_rs = (repo_root / "crates" / "alfars-py" / "src" / "lab.rs").read_text(encoding="utf-8")
    bundle_rs = (repo_root / "crates" / "alfars-py" / "src" / "ns" / "bundle.rs").read_text(
        encoding="utf-8"
    )

    from_store_match = re.search(
        r"fn from_research_store\b.*?\n    \}", lab_rs, flags=re.DOTALL
    )
    assert from_store_match is not None
    from_store_src = from_store_match.group(0)
    assert "expand_tilde" not in from_store_src and "canonicalize" not in from_store_src
    assert "root.extract::<PathBuf>()?" in from_store_src
    for field in _STORE_LIMITS:
        assert field in from_store_src

    assert "expand_tilde" not in bundle_rs and "canonicalize" not in bundle_rs
    assert "destination.extract::<std::path::PathBuf>()?" in bundle_rs
    assert "source.extract::<std::path::PathBuf>()?" in bundle_rs
    for field in _BUNDLE_LIMITS:
        assert field in bundle_rs
    for field in _READ_LIMITS:
        assert field in bundle_rs


def test_research_bundle_exact_raw_and_sugar_signatures():
    assert al.AlfarsLab is _core.AlfarsLab
    store_keywords = tuple(_STORE_LIMITS)
    bundle_keywords = tuple(_BUNDLE_LIMITS)
    read_keywords = tuple(_READ_LIMITS)
    _assert_required_signature(
        al.AlfarsLab.from_research_store,
        ("root",),
        store_keywords,
    )

    lab = al.AlfarsLab.from_env()
    _assert_required_signature(lab.bundle.export, ("roots", "destination"), bundle_keywords)
    _assert_required_signature(lab.bundle.import_file, ("source",), bundle_keywords)
    _assert_required_signature(lab.bundle.manifest, ("bundle_id",), read_keywords)
    _assert_required_signature(lab.bundle.reopen, ("manifest", "root"), read_keywords)


@pytest.mark.parametrize("field", sorted(_STORE_USIZE_FIELDS | _STORE_U64_FIELDS))
@pytest.mark.parametrize("bad", [False, 0, -1], ids=["bool", "zero", "negative"])
def test_research_store_all_integer_caps_reject_nonpositive(
    tmp_path: Path,
    field: str,
    bad: int | bool,
):
    kwargs = dict(_STORE_LIMITS)
    kwargs[field] = bad
    with pytest.raises(ValueError):
        al.AlfarsLab.from_research_store(tmp_path, **kwargs)


@pytest.mark.parametrize("field", sorted(_STORE_USIZE_FIELDS | _STORE_U64_FIELDS))
def test_research_store_width_overflow_is_memory_error(
    tmp_path: Path,
    field: str,
):
    kwargs = dict(_STORE_LIMITS)
    kwargs[field] = 1 << (struct.calcsize("P") * 8) if field in _STORE_USIZE_FIELDS else 1 << 64
    with pytest.raises(MemoryError):
        al.AlfarsLab.from_research_store(tmp_path, **kwargs)


@pytest.mark.parametrize("field", sorted(_USIZE_FIELDS | _U64_FIELDS))
@pytest.mark.parametrize("bad", [False, 0, -1], ids=["bool", "zero", "negative"])
def test_bundle_all_integer_caps_reject_nonpositive(
    tmp_path: Path,
    field: str,
    bad: int | bool,
):
    lab = al.AlfarsLab.from_env()
    kwargs = dict(_BUNDLE_LIMITS)
    kwargs[field] = bad
    with pytest.raises(ValueError):
        lab.bundle.export([], tmp_path / "invalid.alfars-bundle", **kwargs)


@pytest.mark.parametrize("field", sorted(_USIZE_FIELDS | _U64_FIELDS))
def test_bundle_width_overflow_is_memory_error(tmp_path: Path, field: str):
    lab = al.AlfarsLab.from_env()
    kwargs = dict(_BUNDLE_LIMITS)
    kwargs[field] = 1 << (struct.calcsize("P") * 8) if field in _USIZE_FIELDS else 1 << 64
    with pytest.raises(MemoryError):
        lab.bundle.export([], tmp_path / "invalid.alfars-bundle", **kwargs)


@pytest.mark.parametrize("field", sorted(_READ_LIMITS))
@pytest.mark.parametrize(
    ("bad", "error"),
    [(False, ValueError), (0, ValueError), (-1, ValueError), (1 << 64, MemoryError)],
    ids=["bool", "zero", "negative", "overflow"],
)
def test_manifest_lookup_caps_use_same_wide_normalizer(
    field: str,
    bad: int | bool,
    error: type[Exception],
):
    lab = al.AlfarsLab.from_env()
    kwargs = dict(_READ_LIMITS)
    kwargs[field] = bad
    with pytest.raises(error):
        lab.bundle.manifest("rb1-" + "0" * 64, **kwargs)


def test_research_bundle_typed_classes_are_closed_and_read_only(
    composed_bundle_journey: _ComposedBundleJourney,
):
    with pytest.raises(TypeError):
        al.ResearchBundleRoot()
    with pytest.raises(TypeError):
        al.ResearchBundleManifest()
    with pytest.raises(TypeError):
        al.ResearchBundleImportReceipt()
    with pytest.raises(TypeError):
        al.ResearchBundleRoot.strat_run(object())
    with pytest.raises(AttributeError):
        composed_bundle_journey.manifest.bundle_id = "rb1-invalid"
    with pytest.raises(AttributeError):
        composed_bundle_journey.receipt.inserted_owners = 0


def test_research_bundle_composed_authentic_transport_and_fresh_reopen(
    composed_bundle_journey: _ComposedBundleJourney,
):
    """Verify composed independent evidence, never a fabricated common-date chain."""
    verified = _verify_archive_stdlib(composed_bundle_journey.archive)
    manifest_json = verified["manifest"]
    assert isinstance(manifest_json, dict)
    assert verified["manifest_sha256"] == composed_bundle_journey.receipt.manifest_sha256
    assert composed_bundle_journey.manifest.bundle_id == manifest_json["bundle_id"]
    assert composed_bundle_journey.receipt.bundle_id == manifest_json["bundle_id"]
    assert [root.kind for root in composed_bundle_journey.manifest.roots] == [
        "strat_run",
        "opt_run",
        "account_backtest",
    ]
    assert composed_bundle_journey.manifest.composition == "composed_independent_evidence"
    assert composed_bundle_journey.manifest.operating_system == "linux"
    assert composed_bundle_journey.manifest.execution_target == "cpu"

    lab = _open_research_store(composed_bundle_journey.destination_root)
    manifest = lab.bundle.manifest(
        composed_bundle_journey.receipt.bundle_id,
        **_READ_LIMITS,
    )
    reopened = [lab.bundle.reopen(manifest, root, **_READ_LIMITS) for root in manifest.roots]
    assert [type(value).__name__ for value in reopened] == [
        "Strat",
        "OptRun",
        "BacktestRunRecord",
    ]
    assert [root.id for root in manifest.roots] == [
        value.fingerprint if isinstance(value, al.Strat) else value.id for value in reopened
    ]
    del reopened, manifest, lab
    gc.collect()

    child = """
import json
import sys
import alfars as al

root, bundle_id, store_json, read_json = sys.argv[1:]
lab = al.AlfarsLab.from_research_store(root, **json.loads(store_json))
manifest = lab.bundle.manifest(bundle_id, **json.loads(read_json))
rows = []
for locator in manifest.roots:
    value = lab.bundle.reopen(manifest, locator, **json.loads(read_json))
    rows.append([locator.kind, locator.id, type(value).__name__])
print(json.dumps(rows, separators=(",", ":")))
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            child,
            str(composed_bundle_journey.destination_root),
            composed_bundle_journey.receipt.bundle_id,
            json.dumps(_STORE_LIMITS),
            json.dumps(_READ_LIMITS),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert [row[0] for row in json.loads(result.stdout)] == [
        "strat_run",
        "opt_run",
        "account_backtest",
    ]
