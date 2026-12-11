//! Dedicated cross-process OS lock contention integration tests (ADR-018 Stage 1b Defect #10).
//!
//! Isolating `Command::spawn()` / `current_exe()` cross-process lock tests into their own
//! integration binary (with intra-binary serialization) prevents Linux's multithreaded
//! `fork()`-before-`execve()` window from duplicating another test thread's `O_CLOEXEC`
//! `flock` file descriptors during parallel `cargo test -p alfars-warehouse --lib`.

#![cfg(target_os = "linux")]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use alfars_persistence::PersistenceError;
use alfars_warehouse::{
    ARTIFACT_CHUNK_BYTES, ArtifactWriteContext, FactorWarehouseConfig, FactorWarehouseStore,
    WAREHOUSE_FORMAT_VERSION, WarehouseForeignId,
};

/// Serializes subprocess-spawning tests within this integration binary so no thread
/// can ever call `fork()` while another thread in the same process holds an `flock` fd.
static CROSS_PROCESS_LOCK_TEST_MUTEX: Mutex<()> = Mutex::new(());

fn hex(ch: char) -> String {
    std::iter::repeat_n(ch, 64).collect()
}

fn config(root: &Path, namespace: &str) -> FactorWarehouseConfig {
    FactorWarehouseConfig {
        format_version: WAREHOUSE_FORMAT_VERSION,
        research_namespace: namespace.to_string(),
        root: root.to_path_buf(),
        max_artifact_bytes: 2 * ARTIFACT_CHUNK_BYTES as u64,
        max_inline_metadata_bytes: 64 * 1024,
        max_batch_metadata_bytes: 256 * 1024,
        max_batch_metadata_rows: 64,
        max_batch_candidates: 64,
        max_query_rows: 32,
        orphan_grace_micros: 1,
    }
}

fn context(attempted_at_micros: u64) -> ArtifactWriteContext {
    ArtifactWriteContext {
        attempted_at_micros,
        code_git_hash: "stage1b-cross-process-lock".to_string(),
    }
}

fn private_tempdir() -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).expect("chmod 0700");
    dir
}

#[test]
fn cross_process_second_authority_lease_rejected_and_verified() {
    const CHILD_ROOT: &str = "ALFARS_STAGE1B_SECOND_AUTHORITY_ROOT";
    const NAMESPACE: &str = "cross-process-authority";
    let binding_bytes = b"warehouse-authority-binding-v1";

    if let Ok(warehouse_root) = std::env::var(CHILD_ROOT) {
        let warehouse =
            FactorWarehouseStore::open(&config(Path::new(&warehouse_root), NAMESPACE)).unwrap();
        assert!(matches!(
            warehouse.open_authority_lease(binding_bytes, |_| Ok(()), || Ok(())),
            Err(PersistenceError::AuthorityBusy)
        ));
        return;
    }

    let _serial = CROSS_PROCESS_LOCK_TEST_MUTEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let warehouse_root = private_tempdir();
    let warehouse = FactorWarehouseStore::open(&config(warehouse_root.path(), NAMESPACE)).unwrap();
    warehouse.initialize().unwrap();
    let authority = warehouse
        .open_authority_lease(binding_bytes, |_| Ok(()), || Ok(()))
        .unwrap();

    let output = Command::new(std::env::current_exe().unwrap())
        .arg("cross_process_second_authority_lease_rejected_and_verified")
        .arg("--exact")
        .arg("--test-threads=1")
        .env(CHILD_ROOT, warehouse_root.path())
        .output()
        .expect("spawn child authority verifier");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "second process did not reject authority lease:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    // Defect #10: explicitly assert the child test runner executed and passed 1 test
    // (never silently pass on 0 matched tests!).
    assert!(
        stdout.contains("1 passed; 0 failed"),
        "child test runner must execute exactly 1 test, got stdout:\n{stdout}\nstderr:\n{stderr}"
    );

    let ordinary = FactorWarehouseStore::open(&config(warehouse_root.path(), NAMESPACE)).unwrap();
    let family = WarehouseForeignId::parse(hex('e')).unwrap();
    assert!(matches!(
        ordinary.claim_namespace(&family, &context(1)),
        Err(PersistenceError::AuthorityBusy)
    ));
    drop(authority);
    ordinary.claim_namespace(&family, &context(2)).unwrap();
}

#[test]
fn cross_process_writer_lock_contention_rejected_and_released() {
    let _serial = CROSS_PROCESS_LOCK_TEST_MUTEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let dir = private_tempdir();
    let store = FactorWarehouseStore::open(&config(dir.path(), "cross-process-writer")).unwrap();
    store.initialize().unwrap();

    let ready = dir.path().join("staging/process-writer-lock-ready");
    let mut process = Command::new("flock")
        .arg("-n")
        .arg(dir.path().join("locks/writer.lock"))
        .arg("sh")
        .arg("-c")
        .arg("touch \"$1\"; read -r _ || true")
        .arg("factor-warehouse-lock-holder")
        .arg(&ready)
        .stdin(Stdio::piped())
        .spawn()
        .expect("spawn separate flock writer-lock holder");

    let deadline = Instant::now() + Duration::from_secs(2);
    while !ready.exists() && Instant::now() < deadline {
        if process.try_wait().unwrap().is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        ready.exists(),
        "separate process never acquired writer.lock"
    );

    let family = WarehouseForeignId::parse(hex('d')).unwrap();
    let rejected = matches!(
        store.claim_namespace(&family, &context(1)),
        Err(PersistenceError::WriterBusy)
    );
    // Close stdin so the child shell exits cleanly and releases the flock with zero
    // orphaned grandchildren before `process.wait()` returns.
    drop(process.stdin.take());
    let status = process.wait().expect("wait for flock child");
    assert!(status.success(), "flock child exited abnormally: {status}");
    assert!(
        rejected,
        "a separate same-host process holding writer.lock must cause WriterBusy"
    );
    store.claim_namespace(&family, &context(2)).unwrap();
}

#[test]
fn cross_process_checkpoint_lease_contention_verified() {
    const CHILD_ROOT: &str = "ALFARS_STAGE1B_CHECKPOINT_LEASE_ROOT";
    const NAMESPACE: &str = "cross-process-checkpoint";
    let key = WarehouseForeignId::parse(hex('c')).unwrap();

    if let Ok(warehouse_root) = std::env::var(CHILD_ROOT) {
        let store =
            FactorWarehouseStore::open(&config(Path::new(&warehouse_root), NAMESPACE)).unwrap();
        assert!(matches!(
            store.checkpoint_lease(&key),
            Err(PersistenceError::WriterBusy)
        ));
        return;
    }

    let _serial = CROSS_PROCESS_LOCK_TEST_MUTEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let dir = private_tempdir();
    let store = FactorWarehouseStore::open(&config(dir.path(), NAMESPACE)).unwrap();
    store.initialize().unwrap();
    let lease = store.checkpoint_lease(&key).unwrap();

    let output = Command::new(std::env::current_exe().unwrap())
        .arg("cross_process_checkpoint_lease_contention_verified")
        .arg("--exact")
        .arg("--test-threads=1")
        .env(CHILD_ROOT, dir.path())
        .output()
        .expect("spawn child checkpoint lease verifier");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "second process did not observe checkpoint lease contention:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("1 passed; 0 failed"),
        "child test runner must execute exactly 1 test, got stdout:\n{stdout}\nstderr:\n{stderr}"
    );

    drop(lease);
    let _reacquired = store.checkpoint_lease(&key).unwrap();
}
