//! End-to-end Mark (L3 `alfars-warehouse::retention`) + Sweep (L1
//! `alfars-persistence::blob::BlobStore::sweep_unreferenced`) integration tests
//! verifying ADR-009 Policy vs. Mechanism separation (Stage 3b).

use std::io::Cursor;
use std::path::Path;

use alfars_contracts::governance::artifact_closure::{
    ArtifactClosure, ArtifactClosureId, ArtifactClosureInput, ArtifactKind,
};
use alfars_persistence::PersistenceError;
use alfars_persistence::blob::{BlobPublishOutcome, BlobStore, BlobStoreConfig, BlobSweepReport};
use alfars_warehouse::{
    ARTIFACT_CHUNK_BYTES, BlobRetentionPolicy, FactorWarehouseConfig, FactorWarehouseStore,
    ResearchBlobPin, WAREHOUSE_FORMAT_VERSION,
};

fn blob_config(root: &Path) -> BlobStoreConfig {
    BlobStoreConfig {
        root: root.to_path_buf(),
        max_blob_bytes: 1024 * 1024,
        max_total_bytes: 8 * 1024 * 1024,
        max_blob_count: 64,
        buffer_bytes: 8 * 1024,
        max_task_allocation_bytes: 1024 * 1024,
    }
}

fn warehouse_config(root: &Path, namespace: &str) -> FactorWarehouseConfig {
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
        orphan_grace_micros: 60_000_000,
    }
}

fn seal_production_closure(payload: &[u8]) -> ArtifactClosure {
    let dep = ArtifactClosureId::parse("1".repeat(64)).expect("valid dependency id");
    ArtifactClosure::seal(ArtifactClosureInput {
        kind: ArtifactKind::Factor,
        source_namespace: "research-ns".into(),
        source_artifact_id: "alpha-mom-20d".into(),
        source_batch_id: None,
        dependency_ids: vec![dep],
        recipe_canonical_json: r#"{"expr":"cs_rank(ts_mean(ret,20))"}"#.into(),
        preprocessing_params_json: r#"{"winsorize":0.01}"#.into(),
        code_git_hash: "stage3b-contract-sha".into(),
        created_at_micros: 1_700_000_000_000_000,
        payload: payload.to_vec(),
    })
    .expect("seal production closure")
}

#[test]
fn warehouse_retention_sweep_reclaims_only_orphans_preserves_reachable_and_inflight_staging() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let blob_root = tmp.path().join("cas_root");
    let research_wh_root = tmp.path().join("warehouse_rw");
    let prod_wh_root = tmp.path().join("warehouse_ro");
    std::fs::create_dir(&blob_root).expect("create cas_root");

    let store = BlobStore::open(&blob_config(&blob_root)).expect("open BlobStore");
    let research_wh =
        FactorWarehouseStore::open_research_rw(&warehouse_config(&research_wh_root, "research-ns"))
            .expect("open research rw warehouse");
    let prod_wh =
        FactorWarehouseStore::open_production_ro(&warehouse_config(&prod_wh_root, "prod-ns"))
            .expect("open production ro warehouse");

    // 1. Production-reachable blob backed by a sealed ArtifactClosure.
    let prod_payload = b"promoted-production-factor-weights-v1";
    let prod_closure = seal_production_closure(prod_payload);
    let BlobPublishOutcome::Published(prod_desc) =
        store.put_bytes(prod_payload).expect("put prod blob")
    else {
        panic!("expected new production blob publication");
    };
    assert_eq!(prod_desc.sha256, prod_closure.payload_sha256);

    // 2. Research pinned blob.
    let research_pin_payload = b"research-baseline-ridge-snapshot-v2";
    let BlobPublishOutcome::Published(pin_desc) =
        store.put_bytes(research_pin_payload).expect("put pin blob")
    else {
        panic!("expected new research pin publication");
    };

    // 3. Explicitly retained digest blob.
    let explicit_payload = b"explicit-audit-evidence-blob-v1";
    let BlobPublishOutcome::Published(explicit_desc) = store
        .put_bytes(explicit_payload)
        .expect("put explicit blob")
    else {
        panic!("expected new explicit blob publication");
    };

    // 4. Two unreachable orphan blobs that must be physically reclaimed.
    let BlobPublishOutcome::Published(orphan_a) = store
        .put_bytes(b"unreachable-abandoned-trial-blob-a")
        .expect("put orphan a")
    else {
        panic!("expected orphan a publication");
    };
    let BlobPublishOutcome::Published(orphan_b) = store
        .put_bytes(b"unreachable-abandoned-trial-blob-b-longer-payload")
        .expect("put orphan b")
    else {
        panic!("expected orphan b publication");
    };

    // 5. Hold 1 active in-flight StagedBlob inside <root>/staging/ while sweep runs.
    let inflight_payload = b"in-flight-unpublished-blob-must-survive-sweep";
    let mut inflight_cursor = Cursor::new(inflight_payload.as_slice());
    let inflight = store
        .stage(None, &mut inflight_cursor)
        .expect("stage in-flight blob");
    assert_eq!(
        std::fs::read_dir(blob_root.join("staging"))
            .expect("read staging dir")
            .count(),
        1
    );

    // Build L3 Mark policy (zero retention logic in L1).
    let policy = BlobRetentionPolicy::new()
        .with_production_closure(prod_closure)
        .with_research_pin(
            ResearchBlobPin::new("baseline-ridge-v2", pin_desc.sha256.clone())
                .expect("valid research pin"),
        )
        .with_explicit_digest(explicit_desc.sha256.clone());

    // ProductionRo deployment MUST fail closed on sweep_for_warehouse (zero mutations).
    assert!(matches!(
        policy.sweep_for_warehouse(&prod_wh, &store),
        Err(PersistenceError::ReadOnlyViolation(_))
    ));
    assert_eq!(store.stats().expect("stats unchanged").0, 5);

    // ResearchRw deployment executes L3 Mark -> L1 Sweep.
    let outcome = policy
        .sweep_for_warehouse(&research_wh, &store)
        .expect("sweep_for_warehouse");
    assert_eq!(
        outcome.report,
        BlobSweepReport {
            scanned: 5,
            kept: 3,
            deleted: 2,
            reclaimed_bytes: orphan_a.byte_len + orphan_b.byte_len,
        }
    );

    // Reachable blobs are 100% preserved and pass full SHA-256 verified read.
    assert_eq!(
        store
            .read_verified(&prod_desc.sha256, 4096)
            .expect("read verified prod blob"),
        prod_payload
    );
    assert_eq!(
        store
            .read_verified(&pin_desc.sha256, 4096)
            .expect("read verified pin blob"),
        research_pin_payload
    );
    assert_eq!(
        store
            .read_verified(&explicit_desc.sha256, 4096)
            .expect("read verified explicit blob"),
        explicit_payload
    );

    // Unreachable orphans are physically deleted.
    assert!(!store.contains(&orphan_a.sha256).expect("contains orphan a"));
    assert!(!store.contains(&orphan_b.sha256).expect("contains orphan b"));
    assert!(matches!(
        store.read_verified(&orphan_a.sha256, 4096),
        Err(PersistenceError::NotFound)
    ));
    assert_eq!(
        store.stats().expect("stats after sweep"),
        (
            3,
            prod_desc.byte_len + pin_desc.byte_len + explicit_desc.byte_len
        )
    );

    // In-flight staged blob in <root>/staging/ was untouched and publishes normally!
    assert_eq!(
        std::fs::read_dir(blob_root.join("staging"))
            .expect("read staging dir post-sweep")
            .count(),
        1
    );
    let BlobPublishOutcome::Published(inflight_desc) = inflight
        .publish()
        .expect("publish in-flight blob after sweep")
    else {
        panic!("expected in-flight blob publication");
    };
    assert_eq!(
        store
            .read_verified(&inflight_desc.sha256, 4096)
            .expect("read verified post-sweep published blob"),
        inflight_payload
    );
    assert_eq!(store.stats().expect("stats after publish").0, 4);
}

#[test]
fn warehouse_retention_sweep_aborts_fail_closed_on_tampered_closure_before_disk_sweep() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let blob_root = tmp.path().join("cas_tampered_policy");
    std::fs::create_dir(&blob_root).expect("create root");
    let store = BlobStore::open(&blob_config(&blob_root)).expect("open BlobStore");

    let payload = b"important-blob-protected-by-tampered-policy";
    let mut bad_closure = seal_production_closure(payload);
    let BlobPublishOutcome::Published(desc) = store.put_bytes(payload).expect("put blob") else {
        panic!("expected publish");
    };
    let BlobPublishOutcome::Published(orphan) = store
        .put_bytes(b"orphan-must-not-be-deleted-on-policy-err")
        .expect("put orphan")
    else {
        panic!("expected publish");
    };

    // Tamper the closure payload after sealing so L3 Mark rejects it fail-closed.
    bad_closure.payload[0] ^= 0xFF;
    let policy = BlobRetentionPolicy::new().with_production_closure(bad_closure);
    assert!(matches!(
        policy.sweep_blob_store(&store),
        Err(PersistenceError::Integrity(_))
    ));

    // Zero deletions occurred because Mark aborted before L1 Sweep.
    assert!(store.contains(&desc.sha256).expect("contains kept"));
    assert!(store.contains(&orphan.sha256).expect("contains orphan"));
    assert_eq!(store.stats().expect("stats").0, 2);
}

#[cfg(unix)]
#[test]
fn warehouse_retention_sweep_aborts_phase1_on_illegal_symlink_with_zero_deletions() {
    use std::os::unix::fs::symlink;

    let tmp = tempfile::tempdir().expect("tempdir");
    let blob_root = tmp.path().join("cas_symlink_trap");
    std::fs::create_dir(&blob_root).expect("create root");
    let store = BlobStore::open(&blob_config(&blob_root)).expect("open BlobStore");

    let keep_payload = b"production-closure-keep";
    let closure = seal_production_closure(keep_payload);
    let BlobPublishOutcome::Published(keep_desc) =
        store.put_bytes(keep_payload).expect("put keep blob")
    else {
        panic!("expected publish");
    };
    let BlobPublishOutcome::Published(orphan_desc) = store
        .put_bytes(b"orphan-blob-before-symlink-abort")
        .expect("put orphan")
    else {
        panic!("expected publish");
    };

    // Inject an illegal symlink named with a valid 64-char SHA-256 hex inside blobs/sha256/.
    let fake_digest = "e".repeat(64);
    let target_blob = blob_root.join("blobs/sha256").join(&keep_desc.sha256);
    let injected_symlink = blob_root.join("blobs/sha256").join(&fake_digest);
    symlink(&target_blob, &injected_symlink).expect("inject illegal symlink");

    let policy = BlobRetentionPolicy::new().with_production_closure(closure);
    let res = policy.sweep_blob_store(&store);
    assert!(
        matches!(res, Err(PersistenceError::Integrity(_))),
        "Phase 1 must abort fail-closed on illegal symlink"
    );

    // Zero objects deleted: BOTH reachable AND orphan blobs stay completely intact!
    assert_eq!(
        store
            .read_verified(&keep_desc.sha256, 4096)
            .expect("keep blob intact"),
        keep_payload
    );
    assert!(
        store
            .contains(&orphan_desc.sha256)
            .expect("orphan untouched"),
        "Phase 1 fail-closed abort must perform zero deletions"
    );
    assert_eq!(store.stats().expect("stats unchanged").0, 2);

    // Removing the illegal symlink restores normal sweep operation.
    std::fs::remove_file(&injected_symlink).expect("clean up symlink");
    let outcome = policy
        .sweep_blob_store(&store)
        .expect("sweep succeeds once illegal symlink is removed");
    assert_eq!(outcome.report.deleted, 1);
    assert_eq!(outcome.report.kept, 1);
    assert!(
        !store
            .contains(&orphan_desc.sha256)
            .expect("orphan now gone")
    );
}
