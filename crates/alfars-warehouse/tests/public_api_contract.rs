//! Public core API contract suite for L3 Depth-1 `alfars-warehouse` (ADR-018 Stages 1b–2).
//!
//! Exercises:
//! 1. `FactorWarehouseStore` `ResearchRw` / `ProductionRo` isolation & staging hygiene.
//! 2. `WarehouseAuthorityLease` single-coordinator exclusion & fail-closed `Drop` (Defect #5).
//! 3. `WarehouseCheckpoint` `ProductionRo` rejection & read-only
//!    lock verification (Defects #1 & #2).
//! 4. `promote_closure` / `admit_promoted_closure` signed closure promotion.
//! 5. `BlobRetentionPolicy` L3 Mark → L1 Sweep retention lifecycle.
//! 6. `BytesArtifactEncoder` streaming canonical-bytes contract (Stage 2).
//! 7. `DeclarativeFactorWarehouse` `ResearchRw` / `ProductionRo` isolation, alias dedup,
//!    lookahead firewall, policy revision, and atomic reload (Stage 2).

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use alfars_audit::{AuditEngine, SignerHandle};
use alfars_core::ids::StorageHandle;
use alfars_core::time::{FrozenClock, Timestamp};
use alfars_persistence::blob::{BlobPublishOutcome, BlobStore, BlobStoreConfig};
use alfars_persistence::{CheckpointStore, PersistenceError, PersistenceStore};
use alfars_warehouse::{
    ARTIFACT_CHUNK_BYTES, AlphaAttemptRecord, ArtifactClosure, ArtifactClosureId,
    ArtifactClosureInput, ArtifactKind, ArtifactWriteContext, BlobRetentionPolicy,
    BytesArtifactEncoder, CanonicalArtifactEncoder, ClosureError, DeclarativeCandidateInput,
    DeclarativeFactorWarehouse, DeclarativeFreshness, DeclarativeLifecycle, DeclarativeOosVerdict,
    DeclarativePowerStatus, DeclarativeWarehouseConfig, DeclarativeWarehouseError, FactorRole,
    FactorWarehouseConfig, FactorWarehouseStore, PreparedFamilyProjectionDelta, ResearchBlobPin,
    WAREHOUSE_FORMAT_VERSION, WarehouseBatchDraft, WarehouseBatchTrigger, WarehouseEntityKind,
    WarehouseForeignId, WarehouseMode, WarehouseQuery, WarehouseRow, admit_promoted_closure,
    closure_persistence_key, promote_closure,
};

fn hex(ch: char) -> String {
    std::iter::repeat_n(ch, 64).collect()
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
        orphan_grace_micros: 1,
    }
}

fn write_ctx(ts: u64) -> ArtifactWriteContext {
    ArtifactWriteContext {
        attempted_at_micros: ts,
        code_git_hash: "stage1b-public-contract-sha".to_string(),
    }
}

fn snapshot_tree(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fn walk(base: &Path, dir: &Path, out: &mut BTreeMap<PathBuf, Vec<u8>>) {
        let mut entries: Vec<_> = fs::read_dir(dir)
            .expect("read_dir")
            .map(|e| e.expect("dir entry"))
            .collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let path = entry.path();
            let rel = path.strip_prefix(base).expect("strip_prefix").to_path_buf();
            let meta = fs::symlink_metadata(&path).expect("metadata");
            if meta.is_dir() {
                out.insert(rel, Vec::new());
                walk(base, &path, out);
            } else {
                out.insert(rel, fs::read(&path).expect("read file"));
            }
        }
    }
    let mut map = BTreeMap::new();
    if root.exists() {
        walk(root, root, &mut map);
    }
    map
}

#[test]
fn public_api_store_research_rw_and_production_ro_isolation() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path().join("warehouse");
    let cfg = warehouse_config(&root, "contract-ns");

    // Uninitialized ProductionRo fails closed without touching disk.
    let uninit_ro = FactorWarehouseStore::open_production_ro(&cfg).expect("open ro");
    assert_eq!(uninit_ro.mode(), WarehouseMode::ProductionRo);
    assert!(matches!(
        uninit_ro.initialize(),
        Err(PersistenceError::ReadOnlyViolation(_))
    ));
    assert!(!root.exists());

    // ResearchRw initializes, claims namespace, stages & publishes artifact batch, and cleans staging.
    let rw = FactorWarehouseStore::open_research_rw(&cfg).expect("open rw");
    assert_eq!(rw.mode(), WarehouseMode::ResearchRw);
    let family = WarehouseForeignId::parse(hex('a')).expect("family");
    let head = rw
        .claim_namespace(&family, &write_ctx(1))
        .expect("claim namespace");
    let source_fp = hex('b');
    let encoder = BytesArtifactEncoder {
        kind: "owner-record",
        semantic_version: "owner-record-1",
        source_fingerprint: &source_fp,
        bytes: b"public-contract-artifact-bytes",
    };
    let artifact = rw
        .put_artifact(&encoder, &write_ctx(2))
        .expect("put artifact");
    let commit_row = WarehouseRow::draft(
        cfg.research_namespace.clone(),
        WarehouseEntityKind::ArtifactCommit,
        artifact.id().as_str(),
        family.as_str(),
        Some(family.as_str().to_string()),
        None,
        0,
        artifact.manifest().semantic_version.clone(),
        serde_json::to_vec(artifact.manifest()).expect("encode manifest"),
        artifact.manifest().source_fingerprint.clone(),
        &write_ctx(2),
    )
    .expect("commit row");
    let draft = WarehouseBatchDraft::assemble(
        &cfg.research_namespace,
        WarehouseBatchTrigger::PolicyRevision,
        family.clone(),
        head.batch_id.clone(),
        head.deterministic_fingerprint.clone(),
        vec![commit_row],
        cfg.max_batch_metadata_rows,
        cfg.max_batch_metadata_bytes,
    )
    .expect("assemble batch");
    let proj =
        PreparedFamilyProjectionDelta::w1_empty_audit(&draft, &head, vec![]).expect("projection");
    let prepared = rw
        .prepare_batch(draft, proj, std::slice::from_ref(&artifact), &write_ctx(3))
        .expect("prepare batch");
    let batch_id = prepared.batch_id().clone();
    rw.publish_batch(&prepared).expect("publish batch");

    // Verify zero leaked staging/<attempt> directories after promotion (Defect #9).
    let staging_entries: Vec<_> = fs::read_dir(root.join("staging"))
        .expect("read staging")
        .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(staging_entries, vec!["maintenance".to_string()]);

    // Open same root in ProductionRo, snapshot filesystem before and after all operations.
    let ro = FactorWarehouseStore::open_with_mode(&cfg, WarehouseMode::ProductionRo).expect("ro");
    let before = snapshot_tree(&root);

    assert!(matches!(
        ro.initialize(),
        Err(PersistenceError::ReadOnlyViolation(_))
    ));
    assert!(matches!(
        ro.claim_namespace(&family, &write_ctx(10)),
        Err(PersistenceError::ReadOnlyViolation(_))
    ));
    assert!(matches!(
        ro.put_artifact(&encoder, &write_ctx(11)),
        Err(PersistenceError::ReadOnlyViolation(_))
    ));
    assert!(matches!(
        ro.publish_batch(&prepared),
        Err(PersistenceError::ReadOnlyViolation(_))
    ));
    assert!(matches!(
        ro.begin_orphan_audit(),
        Err(PersistenceError::ReadOnlyViolation(_))
    ));

    // Read-only queries succeed cleanly with zero mutations.
    let view = ro.committed_view().expect("ro committed_view");
    assert_eq!(view.head().sequence, 1);
    let batch = ro.committed_batch(&batch_id).expect("ro committed_batch");
    assert_eq!(batch.id, batch_id);
    let mut payload = Vec::new();
    ro.open_artifact(artifact.id())
        .expect("ro open_artifact")
        .read_to_end(&mut payload)
        .expect("read payload");
    assert_eq!(payload, b"public-contract-artifact-bytes");
    let page = ro
        .rows(&WarehouseQuery {
            entity_kind: Some(WarehouseEntityKind::ArtifactCommit),
            entity_id: Some(artifact.id().as_str().to_string()),
            subject_id: None,
            family_id: Some(family.as_str().to_string()),
            cohort_id: None,
            after: None,
            limit: 4,
        })
        .expect("ro rows");
    assert_eq!(page.rows.len(), 1);

    let after = snapshot_tree(&root);
    assert_eq!(
        before, after,
        "ProductionRo operations must not mutate any byte or inode on disk"
    );

    // ResearchRw orphan audit succeeds and reports 0 orphans.
    let mut audit = rw.begin_orphan_audit().expect("begin_orphan_audit");
    let audit_page = audit.next_page(32).expect("next_page");
    assert_eq!(audit_page.total_orphan_ordinary_artifact_count, 0);
    audit.close().expect("close orphan audit");
}

#[test]
#[cfg(target_os = "linux")]
fn public_api_authority_lease_single_coordinator_and_fail_closed_drop() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let cfg = warehouse_config(tmp.path(), "authority-contract");
    let rw = FactorWarehouseStore::open_research_rw(&cfg).expect("open rw");
    let ro = FactorWarehouseStore::open_production_ro(&cfg).expect("open ro");
    rw.initialize().expect("init");

    let binding = b"coordinator-authority-binding-contract-v1";

    // ProductionRo cannot acquire authority lease.
    assert!(matches!(
        ro.open_authority_lease(binding, |_| Ok(()), || Ok(())),
        Err(PersistenceError::ReadOnlyViolation(_))
    ));

    // Empty binding rejected fail-closed and resets authority state cleanly.
    assert!(matches!(
        rw.open_authority_lease(b"", |_| Ok(()), || Ok(())),
        Err(PersistenceError::InvalidConfig(_))
    ));

    // Callback failure resets authority state strictly before releasing OS lock.
    assert!(matches!(
        rw.open_authority_lease(
            binding,
            |_| Err(PersistenceError::AuthorityBindingMismatch(
                "injected external failure".into()
            )),
            || Ok(())
        ),
        Err(PersistenceError::AuthorityBindingMismatch(_))
    ));

    // Acquire exclusive authority lease.
    let lease = rw
        .open_authority_lease(
            binding,
            |marker_exists| {
                assert!(!marker_exists);
                Ok(())
            },
            || Ok(()),
        )
        .expect("open_authority_lease");

    // Second authority lease on same or distinct handle is rejected with AuthorityBusy.
    let peer = FactorWarehouseStore::open_research_rw(&cfg).expect("peer");
    assert!(matches!(
        rw.open_authority_lease(binding, |_| Ok(()), || Ok(())),
        Err(PersistenceError::AuthorityBusy)
    ));
    assert!(matches!(
        peer.open_authority_lease(binding, |_| Ok(()), || Ok(())),
        Err(PersistenceError::AuthorityBusy)
    ));

    // Peer ordinary writer without authority is blocked with AuthorityBusy; owner succeeds.
    let family = WarehouseForeignId::parse(hex('c')).expect("family");
    assert!(matches!(
        peer.claim_namespace(&family, &write_ctx(1)),
        Err(PersistenceError::AuthorityBusy)
    ));
    rw.claim_namespace(&family, &write_ctx(2))
        .expect("authority owner can claim namespace");

    // Drop clears in-process authority state strictly before releasing OS flock (Defect #5).
    drop(lease);

    // Immediately after drop, peer can acquire a fresh lease and mismatched binding fails closed.
    assert!(matches!(
        peer.open_authority_lease(b"mismatched-binding", |_| Ok(()), || Ok(())),
        Err(PersistenceError::AuthorityBindingMismatch(_))
    ));
    let reacquired = peer
        .open_authority_lease(
            binding,
            |marker_exists| {
                assert!(marker_exists);
                Ok(())
            },
            || Ok(()),
        )
        .expect("reacquire authority after drop");
    drop(reacquired);

    // Panic unwind inside `validate_external` must disarm transitional state 1 -> 0 via RAII guard.
    let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = rw.open_authority_lease(
            binding,
            |_| panic!("simulated external validation panic"),
            || Ok(()),
        );
    }));
    assert!(panic_res.is_err());
    let after_panic = rw
        .open_authority_lease(binding, |_| Ok(()), || Ok(()))
        .expect("authority state must not wedge at 1 after callback panic");
    drop(after_panic);

    // Hardlinked authority marker must be rejected fail-closed via single-fd fstat nlink check.
    let marker_path = tmp.path().join("distributed-authority-binding-v1");
    let hardlink = tmp.path().join("distributed-authority-binding-v1.hardlink");
    std::fs::hard_link(&marker_path, &hardlink).expect("create marker hardlink");
    assert!(matches!(
        rw.open_authority_lease(binding, |_| Ok(()), || Ok(())),
        Err(PersistenceError::AuthorityBindingMismatch(_))
    ));
    std::fs::remove_file(&hardlink).expect("remove marker hardlink");
}

#[test]
fn public_api_checkpoint_production_ro_rejection() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path().join("ckpt-warehouse");
    let cfg = warehouse_config(&root, "checkpoint-contract");
    let rw = FactorWarehouseStore::open_research_rw(&cfg).expect("open rw");
    let ro = FactorWarehouseStore::open_production_ro(&cfg).expect("open ro");

    let key = WarehouseForeignId::parse(hex('d')).expect("checkpoint key");
    let source_fp = hex('e');
    let encoder = BytesArtifactEncoder {
        kind: "owner-record",
        semantic_version: "owner-record-1",
        source_fingerprint: &source_fp,
        bytes: b"resumable-checkpoint-state-bytes",
    };
    let lease = rw.checkpoint_lease(&key).expect("checkpoint_lease");
    assert!(matches!(
        rw.checkpoint_lease(&key),
        Err(PersistenceError::WriterBusy)
    ));
    let state = rw.put_artifact(&encoder, &write_ctx(1)).expect("put state");
    let saved = rw
        .save_checkpoint(&key, None, &state, &[])
        .expect("save_checkpoint");
    drop(lease);

    let before = snapshot_tree(&root);

    // Ordinary checkpoint writes fail closed on ProductionRo.
    assert!(matches!(
        ro.checkpoint_lease(&key),
        Err(PersistenceError::ReadOnlyViolation(_))
    ));
    assert!(matches!(
        ro.save_checkpoint(&key, Some(&saved.deterministic_fingerprint), &state, &[]),
        Err(PersistenceError::ReadOnlyViolation(_))
    ));

    // Read-only checkpoint and artifact open succeed with zero writes.
    let loaded = ro
        .checkpoint(&key)
        .expect("ro checkpoint")
        .expect("present");
    assert_eq!(loaded, saved);
    let mut bytes = Vec::new();
    ro.open_checkpoint_artifact(&loaded, &loaded.state.id)
        .expect("ro open_checkpoint_artifact")
        .read_to_end(&mut bytes)
        .expect("read checkpoint bytes");
    assert_eq!(bytes, b"resumable-checkpoint-state-bytes");

    let after = snapshot_tree(&root);
    assert_eq!(before, after);

    // On Linux, also verify read-only checkpoint works when lock files are 0o444 (Defect #2).
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::PermissionsExt;
        let lock_paths = [
            root.join("locks/writer.lock"),
            root.join("locks/maintenance.lock"),
            root.join("locks/distributed-authority.lock"),
        ];
        struct Restore(Vec<PathBuf>);
        impl Drop for Restore {
            fn drop(&mut self) {
                for p in &self.0 {
                    let _ = fs::set_permissions(p, fs::Permissions::from_mode(0o600));
                }
            }
        }
        let _restore = Restore(lock_paths.to_vec());
        for p in &lock_paths {
            fs::set_permissions(p, fs::Permissions::from_mode(0o444)).expect("chmod 0444");
        }
        let ro_ckpt = ro
            .checkpoint(&key)
            .expect("ro checkpoint on 0o444 locks")
            .expect("checkpoint present");
        assert_eq!(
            ro_ckpt.deterministic_fingerprint,
            saved.deterministic_fingerprint
        );
    }
}

#[test]
fn public_api_promote_closure_and_admit_promoted_closure() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let research =
        FactorWarehouseStore::open_research_rw(&warehouse_config(&tmp.path().join("rw"), "res"))
            .expect("rw");
    let production =
        FactorWarehouseStore::open_production_ro(&warehouse_config(&tmp.path().join("ro"), "prod"))
            .expect("ro");

    let dep = ArtifactClosureId::parse(hex('1')).expect("dep id");
    let closure = ArtifactClosure::seal(ArtifactClosureInput {
        kind: ArtifactKind::Factor,
        source_namespace: "res".to_string(),
        source_artifact_id: "mom-20d".to_string(),
        source_batch_id: None,
        dependency_ids: vec![dep],
        recipe_canonical_json: r#"{"expr":"cs_rank(ts_mean(ret,20))"}"#.to_string(),
        preprocessing_params_json: r#"{"winsorize":0.01}"#.to_string(),
        code_git_hash: "stage1b-contract-sha".to_string(),
        created_at_micros: 1_700_000_000_000_000,
        payload: b"promoted-closure-payload".to_vec(),
    })
    .expect("seal closure");

    let expected_key = closure_persistence_key(&closure.id);
    assert_eq!(
        expected_key,
        format!("artifact-closure/v1/{}", closure.id.as_str())
    );

    let mut audit = AuditEngine::new(
        &FrozenClock::new(Timestamp(5_000)),
        SignerHandle::new(),
        StorageHandle(1),
    );
    let persistence_store = PersistenceStore::new(StorageHandle(1), "stage1b-contract".to_string());
    let checkpoints = CheckpointStore::new(&persistence_store);

    // ProductionRo source cannot promote.
    assert!(matches!(
        promote_closure(
            &production,
            &closure,
            "prod",
            "quant-ops",
            None,
            &mut audit,
            &checkpoints
        ),
        Err(ClosureError::ReadOnlyViolation(_))
    ));

    // Promote from ResearchRw and verify idempotent replay.
    let receipt = promote_closure(
        &research,
        &closure,
        "prod",
        "quant-ops",
        None,
        &mut audit,
        &checkpoints,
    )
    .expect("promote_closure");
    assert_eq!(receipt.persistence_key, expected_key);
    let replay = promote_closure(
        &research,
        &closure,
        "prod",
        "quant-ops",
        None,
        &mut audit,
        &checkpoints,
    )
    .expect("idempotent replay");
    assert_eq!(replay, receipt);

    // ResearchRw target cannot admit.
    assert!(matches!(
        admit_promoted_closure(&research, &receipt, &audit, &checkpoints, 1024 * 1024),
        Err(ClosureError::ModeMismatch(_))
    ));

    // ProductionRo target admits without creating any files under production root.
    let admitted = admit_promoted_closure(&production, &receipt, &audit, &checkpoints, 1024 * 1024)
        .expect("admit_promoted_closure");
    assert_eq!(admitted, closure);
    assert!(!tmp.path().join("ro").exists());
}

#[test]
fn public_api_blob_retention_policy_mark_and_sweep() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let blob_root = tmp.path().join("blobs");
    fs::create_dir(&blob_root).expect("create blob root");
    let blob_store = BlobStore::open(&BlobStoreConfig {
        root: blob_root,
        max_blob_bytes: 1024 * 1024,
        max_total_bytes: 8 * 1024 * 1024,
        max_blob_count: 32,
        buffer_bytes: 8 * 1024,
        max_task_allocation_bytes: 1024 * 1024,
    })
    .expect("open BlobStore");

    let rw = FactorWarehouseStore::open_research_rw(&warehouse_config(
        &tmp.path().join("wh-rw"),
        "ret-rw",
    ))
    .expect("rw");
    let ro = FactorWarehouseStore::open_production_ro(&warehouse_config(
        &tmp.path().join("wh-ro"),
        "ret-ro",
    ))
    .expect("ro");

    let closure_payload = b"retained-closure-blob";
    let closure = ArtifactClosure::seal(ArtifactClosureInput {
        kind: ArtifactKind::Model,
        source_namespace: "ret-rw".into(),
        source_artifact_id: "ridge-v1".into(),
        source_batch_id: None,
        dependency_ids: vec![],
        recipe_canonical_json: r#"{"model":"ridge"}"#.into(),
        preprocessing_params_json: r#"{"zscore":true}"#.into(),
        code_git_hash: "stage1b-contract-sha".into(),
        created_at_micros: 1_700_000_000_000_001,
        payload: closure_payload.to_vec(),
    })
    .expect("seal closure");

    let BlobPublishOutcome::Published(kept_closure) =
        blob_store.put_bytes(closure_payload).expect("put closure")
    else {
        panic!("expected publish");
    };
    let BlobPublishOutcome::Published(kept_pin) =
        blob_store.put_bytes(b"retained-pin-blob").expect("put pin")
    else {
        panic!("expected publish");
    };
    let BlobPublishOutcome::Published(kept_explicit) = blob_store
        .put_bytes(b"retained-explicit-blob")
        .expect("put explicit")
    else {
        panic!("expected publish");
    };
    let BlobPublishOutcome::Published(orphan) = blob_store
        .put_bytes(b"unreferenced-orphan-blob")
        .expect("put orphan")
    else {
        panic!("expected publish");
    };

    let closure_id = closure.id.as_str().to_owned();
    let policy = BlobRetentionPolicy::new()
        .with_production_closure(closure)
        .with_research_pin(
            ResearchBlobPin::new("contract-pin", kept_pin.sha256.clone()).expect("pin"),
        )
        .with_explicit_digest(kept_explicit.sha256.clone());

    let reachable = policy.compute_reachable_digests().expect("mark");
    // Closure contributes both `payload_sha256` and `closure.id` (2) + pin (1) + explicit (1) = 4.
    assert_eq!(reachable.len(), 4);
    assert!(reachable.contains(&kept_closure.sha256));
    assert!(reachable.contains(&closure_id));
    assert!(matches!(
        policy.sweep_for_warehouse(&ro, &blob_store),
        Err(PersistenceError::ReadOnlyViolation(_))
    ));

    let outcome = policy
        .sweep_for_warehouse(&rw, &blob_store)
        .expect("sweep_for_warehouse");
    assert_eq!(outcome.reachable_count, 4);
    assert_eq!(outcome.report.scanned, 4);
    assert_eq!(outcome.report.kept, 3);
    assert_eq!(outcome.report.deleted, 1);
    assert_eq!(outcome.report.reclaimed_bytes, orphan.byte_len);
    assert!(
        blob_store
            .contains(&kept_closure.sha256)
            .expect("kept closure")
    );
    assert!(blob_store.contains(&kept_pin.sha256).expect("kept pin"));
    assert!(
        blob_store
            .contains(&kept_explicit.sha256)
            .expect("kept explicit")
    );
    assert!(!blob_store.contains(&orphan.sha256).expect("orphan removed"));
}

#[test]
fn public_api_bytes_artifact_encoder_contract() {
    let source = hex('9');
    let payload = b"canonical-bytes-encoder-contract-payload";
    let encoder = BytesArtifactEncoder {
        kind: "contract-artifact",
        semantic_version: "contract-artifact-1",
        source_fingerprint: &source,
        bytes: payload,
    };
    assert_eq!(encoder.artifact_kind(), "contract-artifact");
    assert_eq!(encoder.semantic_version(), "contract-artifact-1");
    assert_eq!(encoder.source_fingerprint(), source);
    let mut emitted = Vec::new();
    encoder
        .encode_canonical(&mut emitted)
        .expect("encode_canonical");
    assert_eq!(emitted, payload);
}

#[test]
fn public_api_declarative_warehouse_rw_ro_isolation_and_policy_revision() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let store_dir = tmp.path().join("decl_wh");

    let cfg = DeclarativeWarehouseConfig {
        store_dir: store_dir.clone(),
        asset_class: "cn_cb".to_string(),
        is_val_max_date: Some("2023-12-29".to_string()),
        family: "cb_alpha".to_string(),
        fdr_alpha: 0.05,
        minimum_effect: 0.02,
        desired_power: 0.80,
        min_monotonicity: 0.50,
        ..Default::default()
    };
    let family_id = cfg.family_id("cb_alpha");
    let rw = DeclarativeFactorWarehouse::new(cfg).expect("open declarative rw");
    assert_eq!(rw.mode(), WarehouseMode::ResearchRw);
    assert!(!rw.is_read_only());

    let cand = DeclarativeCandidateInput {
        name: "cb_val_1".to_string(),
        expression: "cs_rank(close)".to_string(),
        universe: Some("U_entry".to_string()),
        direction: "long".to_string(),
        role: FactorRole::Alpha,
        tags: vec!["value".to_string()],
        market: "cn_cb".to_string(),
        supersedes: None,
        revision_reason: None,
        truncation_max_diff: Some(0.0),
        paper_vs_live_gap: None,
        max_peer_corr: None,
        pillar: Some("Valuation".to_string()),
        hypothesis: Some("Cheapness predicts forward spread compression".to_string()),
    };

    // Lookahead label-only ops fail closed.
    let mut leak = cand.clone();
    leak.expression = "fwd_ret(close, 5)".to_string();
    assert!(matches!(
        rw.reserve(&leak),
        Err(DeclarativeWarehouseError::Lookahead(_))
    ));

    // Reserve + AST synonym alias deduplication.
    let res = rw.reserve(&cand).expect("reserve");
    assert!(!res.existing_definition_alias);
    let mut alias_cand = cand.clone();
    alias_cand.name = "cb_val_1_alias".to_string();
    alias_cand.expression = "cs_rank((close))".to_string();
    let alias_res = rw.reserve(&alias_cand).expect("reserve alias");
    assert!(alias_res.existing_definition_alias);
    assert_eq!(alias_res.release_id, res.release_id);
    assert_eq!(
        rw.aliases(&res.release_id, None, 16)
            .expect("aliases")
            .len(),
        2
    );

    // Record a persisted alpha attempt and run passive policy revision.
    let mut state = rw.load_state_snapshot().expect("load snapshot");
    state.alpha_attempts.push(AlphaAttemptRecord {
        attempt_id: "att-1".to_string(),
        release_id: res.release_id.clone(),
        definition_id: res.definition_id.clone(),
        canonical_ast_hash: res.canonical_ast_hash.clone(),
        universe: "U_entry".to_string(),
        family_id,
        eval_window: ("2020-01-02".into(), "2022-12-30".into()),
        effective_p_value: 0.001,
        raw_p_value: Some(0.001),
        mean_ic: Some(0.06),
        std_rank_ic: Some(0.08),
        scored_days: Some(250),
        hac_t: Some(3.8),
        monotonicity: Some(0.90),
        coverage: Some(1.0),
        finite_ratio: Some(1.0),
        truncation_max_diff: Some(0.0),
        paper_return_ann: Some(0.14),
        live_return_ann: Some(0.12),
        paper_vs_live_gap: Some(0.02),
        max_peer_corr: None,
        power_status: DeclarativePowerStatus::Adequate,
        out_of_sample_verdict: DeclarativeOosVerdict::Fresh,
        evaluation_failed: false,
        recorded_at_micros: 100,
    });
    rw.commit_state_atomic(&mut state).expect("commit snapshot");
    let rev = rw
        .revise_policy(
            "cb_alpha",
            "bh",
            0.05,
            0.02,
            0.80,
            Some(0.50),
            "qr",
            "admit",
        )
        .expect("revise_policy");
    assert_eq!(rev.m_cum, 1);

    // Open same directory in ProductionRo and verify zero-write isolation.
    let ro = DeclarativeFactorWarehouse::open_readonly(store_dir.clone(), "cn_cb")
        .expect("open declarative ro");
    assert_eq!(ro.mode(), WarehouseMode::ProductionRo);
    assert!(ro.is_read_only());

    let before = snapshot_tree(&store_dir);
    assert!(matches!(
        ro.reserve(&cand),
        Err(DeclarativeWarehouseError::ReadOnlyViolation(_))
    ));
    assert!(matches!(
        ro.revise_policy("cb_alpha", "by", 0.01, 0.05, 0.90, None, "qr", "blocked"),
        Err(DeclarativeWarehouseError::ReadOnlyViolation(_))
    ));
    let mut ro_snap = ro.load_state_snapshot().expect("ro load snapshot");
    assert!(matches!(
        ro.commit_state_atomic(&mut ro_snap),
        Err(DeclarativeWarehouseError::ReadOnlyViolation(_))
    ));

    let rec = ro.get(&res.release_id).expect("ro get");
    assert_eq!(rec.lifecycle, DeclarativeLifecycle::Registered);
    assert_eq!(rec.freshness, DeclarativeFreshness::Valid);
    assert_eq!(ro.summary().expect("ro summary").admitted_alpha_count, 1);
    assert!(!ro.reload().expect("ro reload unchanged"));

    let after = snapshot_tree(&store_dir);
    assert_eq!(
        before, after,
        "ProductionRo declarative handle must not mutate any byte or inode on disk"
    );
}
