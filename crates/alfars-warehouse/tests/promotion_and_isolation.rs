//! Integration tests for ADR-006 Wave 3b:
//! - Physical Research (RW) / Production (RO) warehouse isolation
//! - `audit`-signed content-addressed `ArtifactClosure` promotion & admission
//! - Tamper & governance fail-closed checks
//! - Synchronous Parquet leaf-index query & validation (zero DataFusion/Tokio)

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use alfars_audit::{AuditEngine, AuditEventKind, AuditQuery, SignerHandle};
use alfars_core::contracts::audit_ids::ApprovalId;
use alfars_core::ids::StorageHandle;
use alfars_core::temporal::{FrozenClock, Timestamp};
use alfars_persistence::{Checkpoint, CheckpointStore, PersistenceError, PersistenceStore};
use alfars_warehouse::{
    ARTIFACT_CHUNK_BYTES, ArtifactClosure, ArtifactClosureId, ArtifactClosureInput, ArtifactKind,
    ArtifactWriteContext, CanonicalArtifactEncoder, ClosureError, FactorWarehouseConfig,
    FactorWarehouseStore, FamilyQueryIndexKind, PreparedFamilyProjectionDelta, PromotionBinding,
    PromotionReceipt, WAREHOUSE_FORMAT_VERSION, WarehouseBatchDraft, WarehouseBatchTrigger,
    WarehouseEntityKind, WarehouseForeignId, WarehouseMode, WarehouseQuery, WarehouseRow,
    admit_promoted_closure, closure_persistence_key, promote_closure,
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
        orphan_grace_micros: 60_000_000,
    }
}

fn write_ctx(ts: u64) -> ArtifactWriteContext {
    ArtifactWriteContext {
        attempted_at_micros: ts,
        code_git_hash: "wave3b-test-commit-sha".to_string(),
    }
}

struct SimpleEncoder {
    kind: String,
    version: String,
    source: String,
    bytes: Vec<u8>,
}

impl CanonicalArtifactEncoder for SimpleEncoder {
    fn artifact_kind(&self) -> &str {
        &self.kind
    }

    fn semantic_version(&self) -> &str {
        &self.version
    }

    fn source_fingerprint(&self) -> &str {
        &self.source
    }

    fn encode_canonical(&self, sink: &mut dyn Write) -> Result<(), PersistenceError> {
        sink.write_all(&self.bytes)
            .map_err(|err| PersistenceError::Internal(err.to_string()))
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

fn new_audit_engine(enabled: bool) -> AuditEngine {
    let signer = if enabled {
        SignerHandle::new()
    } else {
        SignerHandle::disabled()
    };
    AuditEngine::new(
        &FrozenClock::new(Timestamp(1_000)),
        signer,
        StorageHandle(1),
    )
}

fn new_checkpoint_store() -> CheckpointStore {
    let store = PersistenceStore::new(StorageHandle(1), "wave3b-test".to_string());
    CheckpointStore::new(&store)
}

fn sample_closure(source_namespace: &str, payload: &[u8]) -> ArtifactClosure {
    let dep = ArtifactClosureId::parse(hex('2')).expect("valid dep id");
    ArtifactClosure::seal(ArtifactClosureInput {
        kind: ArtifactKind::Model,
        source_namespace: source_namespace.to_string(),
        source_artifact_id: "ridge-alpha-v1".to_string(),
        source_batch_id: None,
        dependency_ids: vec![dep],
        recipe_canonical_json: r#"{"model":"ridge","lambda":0.25}"#.to_string(),
        preprocessing_params_json: r#"{"winsorize":0.01,"standardize":"cs_zscore"}"#.to_string(),
        code_git_hash: "wave3b-test-commit-sha".to_string(),
        created_at_micros: 1_700_000_000_000_000,
        payload: payload.to_vec(),
    })
    .expect("seal sample closure")
}

#[test]
fn physical_isolation_production_ro_blocks_all_mutations_and_allows_readonly_queries() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let research_root = tmp.path().join("research");
    let prod_root = tmp.path().join("production");
    let uninit_prod_root = tmp.path().join("production-uninitialized");

    let research_cfg = warehouse_config(&research_root, "research-ns");
    let prod_cfg = warehouse_config(&prod_root, "prod-ns");
    let uninit_cfg = warehouse_config(&uninit_prod_root, "prod-uninit");

    // Uninitialized ProductionRo root must reject initialize without creating any directory.
    let uninit_ro = FactorWarehouseStore::open_production_ro(&uninit_cfg).expect("open ro");
    assert_eq!(uninit_ro.mode(), WarehouseMode::ProductionRo);
    assert!(matches!(
        uninit_ro.initialize(),
        Err(PersistenceError::ReadOnlyViolation(_))
    ));
    assert!(
        !uninit_prod_root.exists(),
        "ProductionRo must never create root directories"
    );

    // Research store works in RW mode.
    let research = FactorWarehouseStore::open_research_rw(&research_cfg).expect("open research rw");
    assert_eq!(research.mode(), WarehouseMode::ResearchRw);
    research.initialize().expect("research initialize");

    // Seed an initialized production root before mounting it read-only.
    let family = WarehouseForeignId::parse(hex('f')).expect("family id");
    let seed_rw = FactorWarehouseStore::open_research_rw(&prod_cfg).expect("open seed rw");
    let head = seed_rw
        .claim_namespace(&family, &write_ctx(1))
        .expect("claim namespace");
    let encoder = SimpleEncoder {
        kind: "owner-record".to_string(),
        version: "owner-record-1".to_string(),
        source: hex('a'),
        bytes: b"immutable-production-artifact-bytes".to_vec(),
    };
    let artifact = seed_rw
        .put_artifact(&encoder, &write_ctx(2))
        .expect("put artifact");
    let def_id = hex('1');
    let def_row = WarehouseRow::draft(
        prod_cfg.research_namespace.clone(),
        WarehouseEntityKind::Definition,
        def_id.clone(),
        family.as_str(),
        Some(family.as_str().to_string()),
        None,
        0,
        "definition-1",
        b"frozen-prod-definition".to_vec(),
        hex('b'),
        &write_ctx(3),
    )
    .expect("draft def row");
    let commit_row = WarehouseRow::draft(
        prod_cfg.research_namespace.clone(),
        WarehouseEntityKind::ArtifactCommit,
        artifact.id().as_str(),
        family.as_str(),
        Some(family.as_str().to_string()),
        None,
        0,
        artifact.manifest().semantic_version.clone(),
        serde_json::to_vec(artifact.manifest()).expect("encode manifest"),
        artifact.manifest().source_fingerprint.clone(),
        &write_ctx(3),
    )
    .expect("draft commit row");
    let draft = WarehouseBatchDraft::assemble(
        &prod_cfg.research_namespace,
        WarehouseBatchTrigger::PolicyRevision,
        family.clone(),
        head.batch_id.clone(),
        head.deterministic_fingerprint.clone(),
        vec![def_row, commit_row],
        prod_cfg.max_batch_metadata_rows,
        prod_cfg.max_batch_metadata_bytes,
    )
    .expect("assemble batch");
    let proj = PreparedFamilyProjectionDelta::w1_empty_audit(&draft, &head, vec![])
        .expect("w1 projection");
    let prepared = seed_rw
        .prepare_batch(draft, proj, std::slice::from_ref(&artifact), &write_ctx(4))
        .expect("prepare batch");
    let published_batch_id = prepared.batch_id().clone();
    seed_rw.publish_batch(&prepared).expect("publish batch");

    // Prepare a second batch draft using seed_rw's view to test ProductionRo::prepare_batch rejection.
    let head_after = seed_rw.committed_view().expect("seed view").head().clone();
    let next_row = WarehouseRow::draft(
        prod_cfg.research_namespace.clone(),
        WarehouseEntityKind::Definition,
        hex('3'),
        family.as_str(),
        Some(family.as_str().to_string()),
        None,
        0,
        "definition-1",
        b"blocked-prod-mutation".to_vec(),
        hex('c'),
        &write_ctx(5),
    )
    .expect("draft next row");
    let next_draft = WarehouseBatchDraft::assemble(
        &prod_cfg.research_namespace,
        WarehouseBatchTrigger::PolicyRevision,
        family.clone(),
        head_after.batch_id.clone(),
        head_after.deterministic_fingerprint.clone(),
        vec![next_row],
        prod_cfg.max_batch_metadata_rows,
        prod_cfg.max_batch_metadata_bytes,
    )
    .expect("assemble next draft");
    let next_proj = PreparedFamilyProjectionDelta::w1_empty_audit(&next_draft, &head_after, vec![])
        .expect("next projection");
    drop(seed_rw);

    // Snapshot prod_root before opening ProductionRo.
    let before_snapshot = snapshot_tree(&prod_root);

    let prod_ro = FactorWarehouseStore::open_production_ro(&prod_cfg).expect("open prod ro");
    assert_eq!(prod_ro.mode(), WarehouseMode::ProductionRo);

    // All mutating entrypoints MUST fail closed with PersistenceError::ReadOnlyViolation.
    assert!(matches!(
        prod_ro.initialize(),
        Err(PersistenceError::ReadOnlyViolation(_))
    ));
    assert!(matches!(
        prod_ro.claim_namespace(&family, &write_ctx(10)),
        Err(PersistenceError::ReadOnlyViolation(_))
    ));
    assert!(matches!(
        prod_ro.put_artifact(&encoder, &write_ctx(11)),
        Err(PersistenceError::ReadOnlyViolation(_))
    ));
    assert!(matches!(
        prod_ro.prepare_batch(next_draft, next_proj, &[], &write_ctx(12)),
        Err(PersistenceError::ReadOnlyViolation(_))
    ));
    assert!(matches!(
        prod_ro.publish_batch(&prepared),
        Err(PersistenceError::ReadOnlyViolation(_))
    ));
    assert!(matches!(
        prod_ro.path_copy_family_index(
            &head_after.query_roots.entity_lookup,
            FamilyQueryIndexKind::EntityLookup,
            &[],
            &write_ctx(13),
        ),
        Err(PersistenceError::ReadOnlyViolation(_))
    ));
    assert!(matches!(
        prod_ro.begin_orphan_audit(),
        Err(PersistenceError::ReadOnlyViolation(_))
    ));
    assert!(matches!(
        prod_ro.checkpoint_lease(&family),
        Err(PersistenceError::ReadOnlyViolation(_))
    ));
    assert!(matches!(
        prod_ro.save_checkpoint(&family, None, &artifact, &[]),
        Err(PersistenceError::ReadOnlyViolation(_))
    ));

    // Read-only queries MUST succeed cleanly on ProductionRo.
    let view = prod_ro.committed_view().expect("ro committed_view");
    assert_eq!(view.head().sequence, 1);
    let batch = prod_ro
        .committed_batch(&published_batch_id)
        .expect("ro committed_batch");
    assert_eq!(batch.id, published_batch_id);
    let page = prod_ro
        .rows(&WarehouseQuery {
            entity_kind: Some(WarehouseEntityKind::Definition),
            entity_id: Some(def_id.clone()),
            subject_id: None,
            family_id: Some(family.as_str().to_string()),
            cohort_id: None,
            after: None,
            limit: 8,
        })
        .expect("ro rows");
    assert_eq!(page.rows.len(), 1);
    assert_eq!(page.rows[0].entity_id, def_id);

    let exact = prod_ro
        .committed_entity_rows_exact(WarehouseEntityKind::Definition, &def_id)
        .expect("ro committed_entity_rows_exact");
    assert_eq!(exact.len(), 1);

    let mut reader = prod_ro
        .open_artifact(artifact.id())
        .expect("ro open_artifact");
    let mut payload = Vec::new();
    reader.read_to_end(&mut payload).expect("read artifact");
    assert_eq!(payload, b"immutable-production-artifact-bytes");

    // Verify ZERO files were created or modified in prod_root.
    let after_snapshot = snapshot_tree(&prod_root);
    assert_eq!(
        before_snapshot, after_snapshot,
        "ProductionRo reads and rejected mutations must leave disk untouched"
    );
}

#[test]
fn end_to_end_promotion_happy_path_and_idempotent_replay() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let research_root = tmp.path().join("research");
    let prod_root = tmp.path().join("production");

    let research =
        FactorWarehouseStore::open_research_rw(&warehouse_config(&research_root, "research-ns"))
            .expect("open research rw");
    research.initialize().expect("init research");

    let prod_ro =
        FactorWarehouseStore::open_production_ro(&warehouse_config(&prod_root, "prod-ns"))
            .expect("open prod ro");

    let mut audit = new_audit_engine(true);
    let persistence = new_checkpoint_store();
    let closure = sample_closure("research-ns", b"frozen-weights-alpha-001");

    // Promote from ResearchRw -> signed audit + L1 CheckpointStore.
    let receipt = promote_closure(
        &research,
        &closure,
        "prod-ns",
        "release-manager",
        Some(ApprovalId::new(101)),
        &mut audit,
        &persistence,
    )
    .expect("promote closure");

    assert_eq!(receipt.closure_id, closure.id);
    assert_eq!(receipt.kind, ArtifactKind::Model);
    assert_eq!(
        receipt.persistence_key,
        closure_persistence_key(&closure.id)
    );
    receipt.verify(&closure).expect("verify receipt");

    // Verify signed audit event was recorded.
    let audit_res = audit.query(&AuditQuery {
        period: None,
        kinds: vec![AuditEventKind::ArtifactPromotion],
        actor: Some("release-manager".to_string()),
        subject: Some(closure.id.as_str().to_string()),
        consumer: None,
        archive_id: None,
        limit: None,
    });
    assert_eq!(audit_res.total, 1);

    // Idempotent re-promotion of exact identical closure succeeds and returns same receipt.
    let replay_receipt = promote_closure(
        &research,
        &closure,
        "prod-ns",
        "release-manager",
        Some(ApprovalId::new(101)),
        &mut audit,
        &persistence,
    )
    .expect("idempotent re-promotion");
    assert_eq!(replay_receipt, receipt);

    // Admit into ProductionRo succeeds with ZERO writes to prod_root.
    assert!(!prod_root.exists());
    let admitted = admit_promoted_closure(&prod_ro, &receipt, &audit, &persistence, 1024 * 1024)
        .expect("admit into prod ro");
    assert_eq!(admitted, closure);
    assert!(
        !prod_root.exists(),
        "admit_promoted_closure must perform zero filesystem writes to ProductionRo target"
    );

    // Cross-mode guards: cannot promote from ProductionRo, cannot admit into ResearchRw.
    assert!(matches!(
        promote_closure(
            &prod_ro,
            &closure,
            "prod-ns",
            "release-manager",
            None,
            &mut audit,
            &persistence,
        ),
        Err(ClosureError::ReadOnlyViolation(_))
    ));
    assert!(matches!(
        admit_promoted_closure(&research, &receipt, &audit, &persistence, 1024 * 1024),
        Err(ClosureError::ModeMismatch(_))
    ));
}

#[test]
fn tamper_and_governance_fail_closed_checks() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let research = FactorWarehouseStore::open_research_rw(&warehouse_config(
        &tmp.path().join("research"),
        "research-ns",
    ))
    .expect("open research rw");
    let prod_ro = FactorWarehouseStore::open_production_ro(&warehouse_config(
        &tmp.path().join("prod"),
        "prod-ns",
    ))
    .expect("open prod ro");

    let mut audit = new_audit_engine(true);
    let persistence = new_checkpoint_store();
    let closure = sample_closure("research-ns", b"frozen-weights-integrity-check");

    // (a) Tampered payload / recipe / preprocessing params fail closed.
    let mut bad_payload = closure.clone();
    bad_payload.payload[0] ^= 0x01;
    assert!(matches!(
        promote_closure(
            &research,
            &bad_payload,
            "prod-ns",
            "actor",
            None,
            &mut audit,
            &persistence,
        ),
        Err(ClosureError::IntegrityMismatch(_))
    ));

    let mut bad_recipe = closure.clone();
    bad_recipe.recipe_canonical_json = r#"{"model":"ridge","lambda":99.0}"#.to_string();
    assert!(matches!(
        promote_closure(
            &research,
            &bad_recipe,
            "prod-ns",
            "actor",
            None,
            &mut audit,
            &persistence,
        ),
        Err(ClosureError::IntegrityMismatch(_))
    ));

    let mut bad_preproc = closure.clone();
    bad_preproc.preprocessing_params_json = r#"{"winsorize":0.20}"#.to_string();
    assert!(matches!(
        promote_closure(
            &research,
            &bad_preproc,
            "prod-ns",
            "actor",
            None,
            &mut audit,
            &persistence,
        ),
        Err(ClosureError::IntegrityMismatch(_))
    ));

    // (b) Unsigned promotion (`SignerHandle::disabled()`) fails closed.
    let mut unsigned_audit = new_audit_engine(false);
    assert!(matches!(
        promote_closure(
            &research,
            &closure,
            "prod-ns",
            "actor",
            None,
            &mut unsigned_audit,
            &persistence,
        ),
        Err(ClosureError::UnsignedPromotion(_))
    ));

    // Perform a valid signed promotion first.
    let receipt = promote_closure(
        &research,
        &closure,
        "prod-ns",
        "release-bot",
        Some(ApprovalId::new(7)),
        &mut audit,
        &persistence,
    )
    .expect("valid promotion");

    // (c) Forged / mismatched audit_event_id or audit_signature_id fails closed.
    // Case c1: mutating receipt directly trips digest integrity check.
    let mut mutated_receipt = receipt.clone();
    mutated_receipt.audit_signature_id = receipt.audit_signature_id + 1;
    assert!(matches!(
        admit_promoted_closure(
            &prod_ro,
            &mutated_receipt,
            &audit,
            &persistence,
            1024 * 1024
        ),
        Err(ClosureError::IntegrityMismatch(_))
    ));

    // Case c2: even if an attacker writes a self-consistent forged bundle with a forged
    // audit_event_id / audit_signature_id directly into L1 persistence, audit verification
    // fails closed with ClosureError::AuditBindingMismatch.
    let forged_closure = sample_closure("research-ns", b"forged-audit-payload");
    let forged_binding = PromotionBinding {
        closure_id: forged_closure.id.clone(),
        kind: forged_closure.kind,
        payload_sha256: forged_closure.payload_sha256.clone(),
        source_namespace: forged_closure.source_namespace.clone(),
        target_namespace: "prod-ns".to_string(),
        approval: None,
    };
    let forged_receipt = PromotionReceipt::derive(
        &forged_binding,
        "attacker",
        999,
        999,
        1_700_000_000,
        closure_persistence_key(&forged_closure.id),
    )
    .expect("derive forged receipt");
    let forged_bundle = serde_json::json!({
        "closure": forged_closure,
        "receipt": forged_receipt,
    });
    persistence
        .insert_if_absent_exact(
            &Checkpoint::new(&forged_receipt.persistence_key),
            &serde_json::to_vec(&forged_bundle).expect("encode forged bundle"),
        )
        .expect("seed forged checkpoint");
    assert!(matches!(
        admit_promoted_closure(&prod_ro, &forged_receipt, &audit, &persistence, 1024 * 1024),
        Err(ClosureError::AuditBindingMismatch(_))
    ));

    // Case c3: valid receipt presented against an audit engine missing that signed event fails closed.
    let empty_audit = new_audit_engine(true);
    assert!(matches!(
        admit_promoted_closure(&prod_ro, &receipt, &empty_audit, &persistence, 1024 * 1024),
        Err(ClosureError::AuditBindingMismatch(_))
    ));

    // (d) Conflicting mutation at the same ArtifactClosureId key in L1 CheckpointStore fails closed.
    // Re-promoting the same closure to a DIFFERENT target_namespace conflicts at the same key.
    assert!(matches!(
        promote_closure(
            &research,
            &closure,
            "prod-ns-alt",
            "release-bot",
            Some(ApprovalId::new(7)),
            &mut audit,
            &persistence,
        ),
        Err(ClosureError::PersistenceConflict(_))
    ));
    // And pre-populating conflicting bytes at a closure's persistence key fails closed.
    let conflict_closure = sample_closure("research-ns", b"conflict-key-payload");
    let conflict_key = Checkpoint::new(closure_persistence_key(&conflict_closure.id));
    persistence
        .insert_if_absent_exact(&conflict_key, b"corrupted-or-foreign-bytes")
        .expect("seed conflicting bytes");
    assert!(matches!(
        promote_closure(
            &research,
            &conflict_closure,
            "prod-ns",
            "release-bot",
            None,
            &mut audit,
            &persistence,
        ),
        Err(ClosureError::PersistenceConflict(_))
    ));

    // (e) Changing materialized_cache_hint preserves exact ArtifactClosureId & passes verification.
    let with_hint_a = closure
        .clone()
        .with_materialized_cache_hint(Some("cache/research/panel_a.parquet".to_string()));
    let with_hint_b = closure
        .clone()
        .with_materialized_cache_hint(Some("cache/prod/panel_b.parquet".to_string()));
    assert_eq!(closure.id, with_hint_a.id);
    assert_eq!(closure.id, with_hint_b.id);
    with_hint_a.verify_integrity().expect("hint a valid");
    with_hint_b.verify_integrity().expect("hint b valid");
}

#[test]
fn synchronous_parquet_leaf_index_query_and_validation_end_to_end() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path().join("sync-parquet-warehouse");
    let cfg = warehouse_config(&root, "sync-parquet-ns");
    let rw = FactorWarehouseStore::open_research_rw(&cfg).expect("open rw");
    let family = WarehouseForeignId::parse(hex('d')).expect("family");
    let mut head = rw.claim_namespace(&family, &write_ctx(1)).expect("claim");

    // Publish 3 sequential batches to exercise multi-batch validation & leaf index pagination.
    let markers = ['1', '2', '3'];
    let mut batch_ids = Vec::new();
    for (idx, marker) in markers.iter().enumerate() {
        let ts = 10 + idx as u64;
        let row = WarehouseRow::draft(
            cfg.research_namespace.clone(),
            WarehouseEntityKind::Definition,
            hex(*marker),
            family.as_str(),
            Some(family.as_str().to_string()),
            None,
            0,
            "definition-1",
            format!("sync-parquet-payload-{marker}").into_bytes(),
            hex('a'),
            &write_ctx(ts),
        )
        .expect("draft row");
        let draft = WarehouseBatchDraft::assemble(
            &cfg.research_namespace,
            WarehouseBatchTrigger::PolicyRevision,
            family.clone(),
            head.batch_id.clone(),
            head.deterministic_fingerprint.clone(),
            vec![row],
            cfg.max_batch_metadata_rows,
            cfg.max_batch_metadata_bytes,
        )
        .expect("assemble");
        let proj = PreparedFamilyProjectionDelta::w1_empty_audit(&draft, &head, vec![])
            .expect("projection");
        let prepared = rw
            .prepare_batch(draft, proj, &[], &write_ctx(ts))
            .expect("prepare");
        let batch_id = prepared.batch_id().clone();
        rw.publish_batch(&prepared).expect("publish");
        batch_ids.push(batch_id);
        head = rw.committed_view().expect("view").head().clone();
    }

    // Open in ProductionRo and verify paginated leaf-index scan + batch validation.
    let ro = FactorWarehouseStore::open_production_ro(&cfg).expect("open ro");
    assert_eq!(ro.committed_view().expect("ro view").head().sequence, 3);
    for id in &batch_ids {
        let batch = ro.committed_batch(id).expect("ro committed_batch");
        assert_eq!(&batch.id, id);
    }

    let mut seen_ids = Vec::new();
    let mut after = None;
    loop {
        let page = ro
            .rows(&WarehouseQuery {
                entity_kind: Some(WarehouseEntityKind::Definition),
                entity_id: None,
                subject_id: None,
                family_id: Some(family.as_str().to_string()),
                cohort_id: None,
                after,
                limit: 1,
            })
            .expect("paginated rows");
        for row in page.rows {
            seen_ids.push(row.entity_id);
        }
        match page.next {
            Some(cursor) => after = Some(cursor),
            None => break,
        }
    }
    assert_eq!(seen_ids.len(), 3);
    for marker in markers {
        assert!(seen_ids.contains(&hex(marker)));
    }
}
