"""CR-092 distributed discovery over the configured authentic Tushare lake.

The test creates only control/configuration owners. Market observations come
from the repository's configured authentic lake and are never synthesized.
"""

from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

import alfars as al
from alfars import AlfarsLab as Lab

REPO_ROOT = Path(__file__).resolve().parents[2]


def _authentic_lake() -> Path:
    lake = Path(os.environ.get("ALFARS_TEST_TUSHARE_ROOT", REPO_ROOT / ".data" / "tushare"))
    if not lake.is_dir():
        pytest.fail(f"authentic Tushare lake is unavailable: {lake}")
    return lake.resolve()


def _private_directory(path: Path) -> Path:
    path.mkdir()
    path.chmod(stat.S_IRWXU)
    return path.resolve()


def _worker_binary() -> Path:
    worker = Path(
        os.environ.get(
            "ALFARS_TEST_WORKER_BINARY", REPO_ROOT / "target" / "debug" / "alfars-worker"
        )
    ).resolve()
    if not worker.is_file():
        pytest.fail(
            "the real worker binary is unavailable; run "
            "`cargo build --bin alfars-worker` or set ALFARS_TEST_WORKER_BINARY"
        )
    return worker


def _build_identity(worker: Path) -> dict[str, str]:
    git_hash = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
    ).strip()
    rustc = subprocess.check_output(["rustc", "--version"], text=True).strip()
    cargo_lock = hashlib.sha256((REPO_ROOT / "Cargo.lock").read_bytes()).hexdigest()
    feature = hashlib.sha256()
    feature.update(b"alfars.research-worker-features.v1\0")
    feature.update(b"cpu_mine_data_cache_v1\n")
    return {
        "git": git_hash,
        "rustc": rustc,
        "cargo_lock": cargo_lock,
        "feature": feature.hexdigest(),
        "binary": hashlib.sha256(worker.read_bytes()).hexdigest(),
    }


def _write_coordinator_config(tmp_path: Path, worker: Path) -> tuple[Path, str]:
    lake = _authentic_lake()
    warehouse = _private_directory(tmp_path / "warehouse")
    journal = _private_directory(tmp_path / "journal")
    transfer = _private_directory(tmp_path / "transfer")
    identity = _build_identity(worker)
    credential = "A" * 43
    credential_sha256 = hashlib.sha256(credential.encode("ascii")).hexdigest()
    config = tmp_path / "coordinator.toml"
    config.write_text(
        f'''version = 1

[env]
scope = "research"

[data]
calendar_source = "tushare_daily"

[data.routes]
"1d" = "stock_1d"

[[data.sources]]
name = "tushare_daily"
kind = "tushare"
transport = "FileScan"
params = {{ root = "{lake.as_posix()}" }}
rename = {{ ts_code = "symbol", trade_date = "trade_date", open = "open", close = "close", pre_close = "prev_close", vol = "volume", amount = "amount", adj_factor = "adj_factor" }}
derive = ["vwap"]

[[data.datasets]]
name = "stock_1d"
source = "tushare_daily"
frequency = "1d"

[[data.market_inputs]]
market = "CN"
frequency = "1d"
dataset = "stock_1d"

[factor_warehouse]
format_version = 1
research_namespace = "python-distributed-real"
root = "{warehouse.as_posix()}"
max_artifact_bytes = 4294967296
max_inline_metadata_bytes = 262144
max_batch_metadata_bytes = 67108864
max_batch_metadata_rows = 20000
max_batch_candidates = 128
max_query_rows = 256
orphan_grace_micros = 86400000000

[factor_warehouse.research]
family_alias = "python-distributed-real"
family_description = "Authentic-lake distributed Python acceptance cohort"
market = "CN"
universe = "distributed_python"
fdr_method = "bh"
fdr_alpha = 0.99
minimum_effect = 0.0000001
desired_power = 0.51
actor = "python-distributed-acceptance"
window = ["2018-05-02", "2018-06-01"]
folds = [
  [["2018-05-02", "2018-05-08"], ["2018-05-09", "2018-05-16"]],
]
final_holdout = ["2018-05-17", "2018-06-01"]
bins = 5
booksize = 1000000.0
capacity_booksize = 1000000.0
participation_cap = 0.05
max_task_allocation_bytes = 4294967296

[distributed_research]
format_version = 1
listen = "127.0.0.1:0"
journal_schema = "distributed-research-v1"
journal_root = "{journal.as_posix()}"
journal_max_key_bytes = 4096
journal_max_record_bytes = 4294967296
journal_max_records = 20000
journal_max_state_bytes = 68719476736
journal_max_stale_tmp_entries = 1024
journal_max_task_allocation_bytes = 4294967296
transfer_root = "{transfer.as_posix()}"
transfer_max_blob_bytes = 4294967296
transfer_max_total_bytes = 68719476736
transfer_max_blob_count = 20000
transfer_buffer_bytes = 65536
transfer_max_task_allocation_bytes = 4294967296
credential_roster = [
  {{ node_name = "linux-python-miner", credential_sha256 = "{credential_sha256}" }},
]
code_git_hash = "{identity["git"]}"
cargo_lock_sha256 = "{identity["cargo_lock"]}"
rustc_semver = "{identity["rustc"]}"
feature_fingerprint = "{identity["feature"]}"
allowed_binaries = [
  {{ operating_system = "linux", architecture = "x86_64", pointer_width = 64, compute = "cpu", binary_sha256 = "{identity["binary"]}" }},
]
''',
        encoding="utf-8",
    )
    return config, credential


def _write_worker_config(tmp_path: Path, endpoint: str, credential: str) -> tuple[Path, Path]:
    credential_file = tmp_path / "worker.credential"
    credential_file.write_text(credential, encoding="ascii")
    credential_file.chmod(stat.S_IRUSR | stat.S_IWUSR)
    cache = _private_directory(tmp_path / "worker-cache")
    config = tmp_path / "worker.toml"
    config.write_text(
        f'''[distributed_worker]
format_version = 1
node_name = "linux-python-miner"
endpoint = "http://{endpoint}"
credential_file = "{credential_file.resolve().as_posix()}"
cache_root = "{cache.as_posix()}"
cache_max_blob_bytes = 4294967296
cache_max_total_bytes = 68719476736
cache_max_blob_count = 20000
cache_buffer_bytes = 65536
cache_max_task_allocation_bytes = 4294967296
max_concurrent_tasks = 1
capabilities = ["cpu_mine_data_cache_v1"]
''',
        encoding="utf-8",
    )
    return config, credential_file


def _limits() -> al.DistributedTaskLimits:
    return al.DistributedTaskLimits(
        20_000,
        64 * 1024**2,
        64 * 1024**3,
        8,
        1,
        8,
        128,
        128,
        4 * 1024**3,
        4 * 1024**3,
        4 * 1024**3,
        4 * 1024**3,
        8,
        1,
        4 * 1024**3,
    )


def _wait_for_wave(lab: Lab, wave_id: str, timeout: float) -> al.MiningWave:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        wave = lab.mine.cluster.wave(wave_id)
        if wave.discovery_completed_task_count == wave.discovery_task_count:
            return wave
        if wave.state == "aborted":
            raise RuntimeError(f"distributed discovery aborted: {wave.terminal_error}")
        time.sleep(0.25)
    raise TimeoutError("authentic distributed discovery did not complete")


@pytest.mark.skipif(os.name != "posix", reason="Linux authority acceptance runs on Linux")
def test_distributed_mining_copy_and_run_real_data(tmp_path: Path) -> None:
    worker_binary = _worker_binary()
    coordinator_config, credential = _write_coordinator_config(tmp_path, worker_binary)
    lab = Lab.from_config(coordinator_config)
    lab.set_cutoff(datetime(2026, 8, 28, 23, 59, 59, 999_999, tzinfo=UTC))
    lab.set_data_range("2018-05-02", "2018-06-01")
    lab.universe.define("distributed_python", base="cap_top(8)")

    profile = lab.factor.profile()
    limits = _limits()
    snapshot_id, scope_id, instruments = lab.mine.cluster.snapshot("stock_1d", profile, limits)
    mines = [
        al.MineConfig(
            "rank_ic",
            instruments,
            ["add", "sub", "mul", "div", "ts_mean"],
            ["close", "volume"],
            (train, validation, None),
            20,
            4 * 1024**3,
            "gp",
            None,
        )
        for train, validation in profile.folds
    ]
    spec = al.MiningWaveSpec(
        "python-distributed-real", profile, scope_id, snapshot_id, mines, limits
    )
    projected = spec.discovery_requests
    assert isinstance(projected, tuple)
    assert [request.to_spec().inputs for request in projected] == [
        request.to_spec().inputs for request in mines
    ]

    endpoint = lab.mine.cluster.start()
    worker_config, _credential_file = _write_worker_config(tmp_path, endpoint, credential)
    process = subprocess.Popen(
        [str(worker_binary), "--config", str(worker_config)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    stopped = False
    try:
        wave = lab.mine.cluster.start_discovery(lab.mine.cluster.create(spec).id)
        wave = _wait_for_wave(lab, wave.id, 900)
        wave = lab.mine.cluster.close_discovery(wave.id)
        assert wave.state == "discovery_closed"

        old_session = next(
            worker
            for worker in lab.mine.cluster.workers(maximum=limits.max_workers)
            if worker.node_name == "linux-python-miner"
        )
        receipt = lab.mine.cluster.drain(old_session.worker_id)
        assert receipt.active_task_count == 0
        process.wait(timeout=310)
        assert process.returncode == 0, process.stderr.read()

        process = subprocess.Popen(
            [str(worker_binary), "--config", str(worker_config)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + 310
        current_session = None
        while time.monotonic() < deadline:
            current_session = next(
                (
                    worker
                    for worker in lab.mine.cluster.workers(maximum=limits.max_workers)
                    if worker.node_name == "linux-python-miner"
                    and worker.session_id != old_session.session_id
                ),
                None,
            )
            if current_session is not None:
                break
            time.sleep(0.25)
        if current_session is None:
            raise TimeoutError("distributed worker did not re-register")

        report = lab.mine.cluster.admit(wave.id)
        assert isinstance(report, al.FactorBatchReport)
        assert lab.mine.cluster.wave(wave.id).state == "published"

        receipt = lab.mine.cluster.drain(current_session.worker_id)
        assert receipt.active_task_count == 0
        process.wait(timeout=310)
        assert process.returncode == 0, process.stderr.read()
        lab.mine.cluster.stop()
        stopped = True
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        if not stopped:
            try:
                lab.mine.cluster.stop()
            except RuntimeError:
                pass


def test_distributed_mining_public_types_are_closed() -> None:
    expected = {
        al.FactorResearchProfile,
        al.DistributedTaskLimits,
        al.MiningWaveSpec,
        al.MiningWave,
        al.ResearchWorkerSession,
        al.ResearchWorkerDrainReceipt,
    }
    assert len(expected) == 6
    for getter_only in (
        al.FactorResearchProfile,
        al.MiningWave,
        al.ResearchWorkerSession,
        al.ResearchWorkerDrainReceipt,
    ):
        with pytest.raises(TypeError):
            getter_only()

    with pytest.raises(MemoryError) as raised:
        al.DistributedTaskLimits(0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)
    assert raised.value.code == "resource_limit"
