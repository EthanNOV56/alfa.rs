//! End-to-end durability, crash tail-recovery, tamper fail-closed, and lock
//! contention contract tests for L3 `alfars-audit::wal_log::AuditWalLog`
//! backed by L1 `alfars-persistence::wal::WalStore` (ADR-009 Stage 3b, ADR-017).

use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};

use alfars_audit::{
    AuditEngine, AuditError, AuditEventKind, AuditPayload, AuditQuery, AuditSink, AuditSinkHandle,
    AuditWalConfig, AuditWalError, AuditWalLog, EventId, SignatureId, SignedAuditEvent,
    SignerHandle,
};
use alfars_contracts::domain_ids::audit::ApprovalId;
use alfars_contracts::governance::artifact_closure::{
    ArtifactClosure, ArtifactClosureId, ArtifactClosureInput, ArtifactKind, PromotionBinding,
    PromotionReceipt,
};
use alfars_core::ids::StorageHandle;
use alfars_core::time::{FrozenClock, Timestamp};
use alfars_persistence::PersistenceError;
use alfars_persistence::wal::{WalOpenMode, WalSeq};

fn sample_promotion_binding() -> PromotionBinding {
    PromotionBinding {
        closure_id: ArtifactClosureId::parse("a".repeat(64)).expect("valid closure id"),
        kind: ArtifactKind::Factor,
        payload_sha256: "b".repeat(64),
        source_namespace: "research-ns".into(),
        target_namespace: "prod-ns".into(),
        approval: Some(ApprovalId::new(42)),
    }
}

#[test]
fn audit_wal_durable_append_reopen_replay_and_verify_chain() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let wal_path = tmp.path().join("audit_chain.wal");

    // Disabled signer rejects unsigned events fail-closed.
    let mut disabled_engine = AuditEngine::new(
        &FrozenClock::new(Timestamp(1_000)),
        SignerHandle::disabled(),
        StorageHandle(1),
    );
    assert_eq!(
        disabled_engine.append(
            &AuditEventKind::ParamChange,
            "kms",
            &AuditPayload::Other("forbidden".into()),
        ),
        Err(AuditError::UnsignedEvent)
    );

    // Mint signed events via AuditEngine and durably persist them through AuditWalLog.
    let mut engine = AuditEngine::new(
        &FrozenClock::new(Timestamp(1_000)),
        SignerHandle::new(),
        StorageHandle(1),
    );
    let ev0 = engine
        .append(
            &AuditEventKind::ParamChange,
            "exec-router",
            &AuditPayload::Other("order-001".into()),
        )
        .expect("append ev0");
    let ev1 = engine
        .append(
            &AuditEventKind::ResearchCoordination,
            "distributed-coordinator",
            &AuditPayload::Structured {
                schema: "alfars.distributed.research_coordination.v1".into(),
                payload_json: r#"{"format_version":1,"kind":"AuthorityOpened"}"#.into(),
            },
        )
        .expect("append ev1");
    let ev2 = engine
        .record_artifact_promotion("release-bot", &sample_promotion_binding())
        .expect("append ev2");
    let ev3 = engine
        .append(
            &AuditEventKind::IncidentReview,
            "kms-rotator",
            &AuditPayload::Other("rotate-signing-key-v2".into()),
        )
        .expect("append ev3");

    let (mut log, open_report) = AuditWalLog::open(AuditWalConfig::for_path(
        wal_path.clone(),
        WalOpenMode::ReadWriteStrict,
    ))
    .expect("open fresh audit WAL");
    assert_eq!(open_report.valid_frames, 0);
    assert_eq!(open_report.truncated_tail_bytes, 0);

    let r0 = log.append_signed(&ev0).expect("persist ev0");
    let r1 = log.append_signed(&ev1).expect("persist ev1");
    let r2 = log.append_signed(&ev2).expect("persist ev2");
    let r3 = log.append_signed(&ev3).expect("persist ev3");

    assert_eq!(r0.seq, WalSeq(0));
    assert_eq!(r1.seq, WalSeq(1));
    assert_eq!(r1.prev_hash, r0.frame_hash);
    assert_eq!(r2.seq, WalSeq(2));
    assert_eq!(r2.prev_hash, r1.frame_hash);
    assert_eq!(r3.seq, WalSeq(3));
    assert_eq!(r3.prev_hash, r2.frame_hash);

    let verified_live = log.verify_chain().expect("verify live chain");
    assert_eq!(verified_live.valid_frames, 4);
    assert_eq!(verified_live.head_hash, r3.frame_hash);
    let expected_events = [ev0, ev1, ev2, ev3];
    let expected_head_hash = r3.frame_hash;
    drop(log);

    // Reopen in ReadOnlyStrict and verify bitwise replay parity + chain integrity.
    let (mut ro_log, ro_report) = AuditWalLog::open(AuditWalConfig::for_path(
        wal_path,
        WalOpenMode::ReadOnlyStrict,
    ))
    .expect("reopen ReadOnlyStrict");
    assert_eq!(ro_report.valid_frames, 4);
    assert_eq!(ro_report.head_hash, expected_head_hash);
    assert_eq!(ro_report.truncated_tail_bytes, 0);

    let replayed = ro_log.replay_all().expect("replay all events");
    assert_eq!(replayed.len(), 4);
    for (rec, expected) in replayed.iter().zip(expected_events.iter()) {
        assert_eq!(&rec.event, expected);
    }

    let verified_ro = ro_log.verify_chain().expect("verify chain after reopen");
    assert_eq!(verified_ro.valid_frames, 4);
    assert_eq!(verified_ro.head_hash, expected_head_hash);

    // ReadOnlyStrict rejects writes fail-closed.
    let ev4 = engine
        .append(
            &AuditEventKind::DataConfigChange,
            "exec",
            &AuditPayload::Other("denied".into()),
        )
        .expect("mint ev4");
    assert!(matches!(
        ro_log.append_signed(&ev4),
        Err(AuditWalError::Persistence(
            PersistenceError::ReadOnlyViolation(_)
        ))
    ));
}

#[test]
fn audit_wal_torn_tail_crash_recovery_and_strict_rejection() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let wal_path = tmp.path().join("audit_torn_tail.wal");
    let mut engine = AuditEngine::new(
        &FrozenClock::new(Timestamp(10)),
        SignerHandle::new(),
        StorageHandle(1),
    );

    let (mut log, _) = AuditWalLog::open(AuditWalConfig::for_path(
        wal_path.clone(),
        WalOpenMode::ReadWriteRecoverTail,
    ))
    .expect("open writable WAL");

    let ev0 = engine
        .append(
            &AuditEventKind::ParamChange,
            "quant-ops",
            &AuditPayload::Other("deploy-momentum-v3".into()),
        )
        .expect("mint 0");
    let ev1 = engine
        .append(
            &AuditEventKind::DataConfigChange,
            "exec-sim",
            &AuditPayload::Other("fill-100".into()),
        )
        .expect("mint 1");
    let ev2 = engine
        .append(
            &AuditEventKind::DataConfigChange,
            "exec-sim",
            &AuditPayload::Other("torn-inflight-fill-200".into()),
        )
        .expect("mint 2");

    let r0 = log.append_signed(&ev0).expect("record 0");
    let r1 = log.append_signed(&ev1).expect("record 1");
    let valid_end_after_r1 = log.stats().file_bytes;
    let r2 = log.append_signed(&ev2).expect("record 2");
    let full_len = log.stats().file_bytes;
    assert_eq!(r2.offset.0, valid_end_after_r1);
    drop(log);

    // Simulate power-loss torn write cutting off the last 17 bytes of frame 2.
    let torn_len = full_len - 17;
    {
        let file = OpenOptions::new()
            .write(true)
            .open(&wal_path)
            .expect("open WAL for torn-tail injection");
        file.set_len(torn_len).expect("truncate mid-frame");
        file.sync_all().expect("sync torn file");
    }

    // ReadOnlyStrict and ReadWriteStrict MUST fail closed with WalCorruption (zero truncation).
    for strict_mode in [WalOpenMode::ReadOnlyStrict, WalOpenMode::ReadWriteStrict] {
        let res = AuditWalLog::open(AuditWalConfig::for_path(wal_path.clone(), strict_mode));
        assert!(
            matches!(
                res,
                Err(AuditWalError::Persistence(
                    PersistenceError::WalCorruption { seq: Some(2), .. }
                ))
            ),
            "mode {strict_mode:?} must reject torn tail fail-closed"
        );
        assert_eq!(
            std::fs::metadata(&wal_path).expect("stat").len(),
            torn_len,
            "strict mode must not mutate file length"
        );
    }

    // ReadWriteRecoverTail truncates back to exact boundary of r1 and recovers cleanly.
    let (mut recovered, report) = AuditWalLog::open(AuditWalConfig::for_path(
        wal_path.clone(),
        WalOpenMode::ReadWriteRecoverTail,
    ))
    .expect("recover torn tail");
    assert_eq!(report.valid_frames, 2);
    assert_eq!(report.valid_bytes, valid_end_after_r1);
    assert_eq!(report.last_seq, Some(WalSeq(1)));
    assert_eq!(report.head_hash, r1.frame_hash);
    assert_eq!(report.truncated_tail_bytes, torn_len - valid_end_after_r1);
    assert!(report.truncated_tail_bytes > 0);
    assert_eq!(
        std::fs::metadata(&wal_path)
            .expect("stat after recovery")
            .len(),
        valid_end_after_r1
    );

    let replayed = recovered.replay_all().expect("replay recovered prefix");
    assert_eq!(replayed.len(), 2);
    assert_eq!(replayed[0].event, r0.event);
    assert_eq!(replayed[1].event, r1.event);

    // Continue appending new committed audit event after recovery.
    let resumed_ev = SignedAuditEvent {
        event_id: EventId(2),
        kind: AuditEventKind::DataConfigChange,
        at: Timestamp(31),
        actor: "exec-sim".into(),
        payload: AuditPayload::Other("resumed-fill-201".into()),
        signature: SignatureId(2),
        prev: Some(EventId(1)),
    };
    let r2_resumed = recovered
        .append_signed(&resumed_ev)
        .expect("append after recovery");
    assert_eq!(r2_resumed.seq, WalSeq(2));
    assert_eq!(r2_resumed.event.event_id, EventId(2));
    assert_eq!(r2_resumed.event.prev, Some(EventId(1)));
    assert_eq!(r2_resumed.prev_hash, r1.frame_hash);

    let verified = recovered
        .verify_chain()
        .expect("verify post-recovery chain");
    assert_eq!(verified.valid_frames, 3);
    assert_eq!(verified.head_hash, r2_resumed.frame_hash);
    assert_eq!(verified.truncated_tail_bytes, 0);
}

#[test]
fn audit_wal_interior_single_byte_tamper_fails_closed_in_all_modes() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let wal_path = tmp.path().join("audit_tamper.wal");
    let mut engine = AuditEngine::new(
        &FrozenClock::new(Timestamp(100)),
        SignerHandle::new(),
        StorageHandle(1),
    );

    let (mut log, _) = AuditWalLog::open(AuditWalConfig::for_path(
        wal_path.clone(),
        WalOpenMode::ReadWriteStrict,
    ))
    .expect("open WAL");

    let ev0 = engine
        .append(
            &AuditEventKind::ParamChange,
            "trader-a",
            &AuditPayload::Other("alpha-order-immutable".into()),
        )
        .expect("mint 0");
    let ev1 = engine
        .append(
            &AuditEventKind::ParamChange,
            "trader-a",
            &AuditPayload::Other("beta-fill-immutable".into()),
        )
        .expect("mint 1");
    let ev2 = engine
        .append(
            &AuditEventKind::ParamChange,
            "trader-a",
            &AuditPayload::Other("gamma-fill-immutable".into()),
        )
        .expect("mint 2");

    let r0 = log.append_signed(&ev0).expect("record 0");
    let _r1 = log.append_signed(&ev1).expect("record 1");
    let _r2 = log.append_signed(&ev2).expect("record 2");
    let orig_len = log.stats().file_bytes;
    drop(log);

    // Flip 1 byte inside the payload of the 1st committed audit event (frame 0).
    // Frame header is 52 bytes, so offset + 52 + 4 lands squarely inside frame 0 JSON payload.
    let tamper_offset = r0.offset.0 + 52 + 4;
    {
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&wal_path)
            .expect("open WAL for tamper");
        file.seek(SeekFrom::Start(tamper_offset)).expect("seek");
        let mut byte = [0u8; 1];
        file.read_exact(&mut byte).expect("read target byte");
        file.seek(SeekFrom::Start(tamper_offset))
            .expect("seek back");
        file.write_all(&[byte[0] ^ 0x01]).expect("flip 1 bit");
        file.sync_all().expect("sync tampered file");
    }

    // MUST fail closed with WalCorruption in ALL modes including ReadWriteRecoverTail
    // and NEVER truncate or silently skip committed audit records.
    for mode in [
        WalOpenMode::ReadOnlyStrict,
        WalOpenMode::ReadWriteStrict,
        WalOpenMode::ReadWriteRecoverTail,
    ] {
        let res = AuditWalLog::open(AuditWalConfig::for_path(wal_path.clone(), mode));
        assert!(
            matches!(
                res,
                Err(AuditWalError::Persistence(
                    PersistenceError::WalCorruption {
                        offset: 16,
                        seq: Some(0),
                        ..
                    }
                ))
            ),
            "mode {mode:?} must fail closed with WalCorruption on interior byte flip"
        );
        assert_eq!(
            std::fs::metadata(&wal_path).expect("stat").len(),
            orig_len,
            "interior audit tamper must NEVER truncate WAL file (mode={mode:?})"
        );
    }
}

#[test]
fn audit_wal_concurrent_dual_writer_contention_returns_busy() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let wal_path = tmp.path().join("audit_locked.wal");
    let mut engine = AuditEngine::new(
        &FrozenClock::new(Timestamp(1)),
        SignerHandle::new(),
        StorageHandle(1),
    );
    let ev0 = engine
        .append(
            &AuditEventKind::ParamChange,
            "writer-1",
            &AuditPayload::Other("held-lock".into()),
        )
        .expect("mint ev0");

    let (mut writer1, _) = AuditWalLog::open(AuditWalConfig::for_path(
        wal_path.clone(),
        WalOpenMode::ReadWriteStrict,
    ))
    .expect("open writer 1");
    writer1.append_signed(&ev0).expect("writer 1 append");

    // Second concurrent writer MUST fail immediately with PersistenceError::Busy.
    for contending_mode in [
        WalOpenMode::ReadWriteStrict,
        WalOpenMode::ReadWriteRecoverTail,
    ] {
        let err = AuditWalLog::open(AuditWalConfig::for_path(wal_path.clone(), contending_mode));
        assert!(
            matches!(
                err,
                Err(AuditWalError::Persistence(PersistenceError::Busy(_)))
            ),
            "contending mode {contending_mode:?} must fail closed with Busy"
        );
    }

    // Forensic ReadOnlyStrict reader succeeds without contending on the writer lock.
    let (ro, report) = AuditWalLog::open(AuditWalConfig::for_path(
        wal_path.clone(),
        WalOpenMode::ReadOnlyStrict,
    ))
    .expect("read-only inspection while writer holds lock");
    assert_eq!(report.valid_frames, 1);
    assert_eq!(ro.replay_all().expect("ro replay").len(), 1);
    drop(ro);
    drop(writer1);

    // Once writer 1 releases its exclusive lock, writer 2 opens cleanly.
    let (writer2, report2) = AuditWalLog::open(AuditWalConfig::for_path(
        wal_path,
        WalOpenMode::ReadWriteStrict,
    ))
    .expect("writer 2 acquires lock after writer 1 drops");
    assert_eq!(report2.valid_frames, 1);
    assert_eq!(writer2.stats().next_seq, WalSeq(1));
    assert_eq!(writer2.replay_all().expect("writer 2 replay").len(), 1);
}

#[test]
fn audit_engine_with_wal_append_reopen_replay_clock_hydration_and_verify() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let wal_path = tmp.path().join("engine_chain.wal");

    // In-memory engine reports None for verify_wal_chain and wal_stats.
    let mem = AuditEngine::new(
        &FrozenClock::new(Timestamp(10)),
        SignerHandle::new(),
        StorageHandle(1),
    );
    assert_eq!(mem.verify_wal_chain().expect("in-memory verify"), None);
    assert_eq!(mem.wal_stats().expect("in-memory stats"), None);

    // Open WAL-backed engine at high clock timestamp.
    let (mut engine, open_report) = AuditEngine::with_wal(
        &FrozenClock::new(Timestamp(50_000)),
        SignerHandle::new(),
        AuditWalConfig::for_path(wal_path.clone(), WalOpenMode::ReadWriteStrict),
    )
    .expect("open fresh AuditEngine::with_wal");
    assert_eq!(open_report.valid_frames, 0);
    assert_eq!(open_report.truncated_tail_bytes, 0);

    let ev0 = engine
        .append(
            &AuditEventKind::ParamChange,
            "risk-ops",
            &AuditPayload::Other("limit-v1".into()),
        )
        .expect("append ev0");
    let mut sink = AuditSinkHandle::from_engine(&engine);
    let ev1 = sink
        .append(
            &AuditEventKind::ResearchCoordination,
            "distributed-coordinator",
            &AuditPayload::Structured {
                schema: "alfars.distributed.research_coordination.v1".into(),
                payload_json: r#"{"format_version":1,"kind":"AuthorityOpened"}"#.into(),
            },
        )
        .expect("append ev1 via sink");

    let closure = ArtifactClosure::seal(ArtifactClosureInput {
        kind: ArtifactKind::Factor,
        source_namespace: "research-ns".into(),
        source_artifact_id: "wal-factor-1".into(),
        source_batch_id: None,
        dependency_ids: vec![],
        recipe_canonical_json: r#"{"expr":"close"}"#.into(),
        preprocessing_params_json: r#"{}"#.into(),
        code_git_hash: "waltest".into(),
        created_at_micros: 50_000,
        payload: b"wal-payload".to_vec(),
    })
    .expect("seal closure");
    let binding = PromotionBinding {
        closure_id: closure.id.clone(),
        kind: closure.kind,
        payload_sha256: closure.payload_sha256.clone(),
        source_namespace: closure.source_namespace.clone(),
        target_namespace: "prod-ns".into(),
        approval: Some(ApprovalId::new(99)),
    };
    let ev2 = engine
        .record_artifact_promotion("release-bot", &binding)
        .expect("record promotion through WAL engine");
    let receipt = PromotionReceipt::derive(
        &binding,
        "release-bot",
        ev2.event_id.0,
        ev2.signature.0,
        ev2.at.0,
        format!("artifact-closure/v1/{}", closure.id),
    )
    .expect("derive receipt");

    let stats_live = engine
        .wal_stats()
        .expect("wal_stats")
        .expect("wal attached");
    assert_eq!(stats_live.frame_count, 3);
    assert_eq!(stats_live.next_seq, WalSeq(3));

    let verified_live = engine
        .verify_wal_chain()
        .expect("verify_wal_chain")
        .expect("wal attached");
    assert_eq!(verified_live.valid_frames, 3);
    assert_eq!(verified_live.head_hash, stats_live.head_hash);
    assert_eq!(verified_live.truncated_tail_bytes, 0);
    let expected_head = stats_live.head_hash;
    drop(sink);
    drop(engine);

    // Reopen with a *lower* clock seed (Timestamp(100) < ev2.at = 50_003):
    // monotonic clock hydration MUST advance seed to max(100, 50_003) = 50_003.
    let (mut reopened, reopen_report) = AuditEngine::with_wal(
        &FrozenClock::new(Timestamp(100)),
        SignerHandle::new(),
        AuditWalConfig::for_path(wal_path.clone(), WalOpenMode::ReadWriteStrict),
    )
    .expect("reopen AuditEngine::with_wal");
    assert_eq!(reopen_report.valid_frames, 3);
    assert_eq!(reopen_report.head_hash, expected_head);
    reopened
        .verify_artifact_promotion(&receipt, &closure)
        .expect("promotion binding survives WAL reopen");

    let all_before = reopened.query(&AuditQuery::default());
    assert_eq!(all_before.total, 3);
    assert_eq!(all_before.events, vec![ev0, ev1, ev2.clone()]);
    assert_eq!(all_before.query_at, ev2.at);

    let ev3 = reopened
        .append(
            &AuditEventKind::IncidentReview,
            "oncall",
            &AuditPayload::Other("post-reopen".into()),
        )
        .expect("append ev3 after reopen");
    assert_eq!(ev3.event_id, EventId(3));
    assert_eq!(ev3.prev, Some(EventId(2)));
    assert_eq!(ev3.at, Timestamp(ev2.at.0 + 1));
    let stats_after = reopened
        .wal_stats()
        .expect("wal_stats after")
        .expect("wal attached");
    assert_eq!(stats_after.frame_count, 4);
    assert_eq!(stats_after.next_seq, WalSeq(4));
    drop(reopened);

    // ReadOnlyStrict reopen rejects mutating append fail-closed with ZERO in-memory mutation.
    let (mut ro_engine, ro_report) = AuditEngine::with_wal(
        &FrozenClock::new(Timestamp(0)),
        SignerHandle::new(),
        AuditWalConfig::for_path(wal_path.clone(), WalOpenMode::ReadOnlyStrict),
    )
    .expect("open ReadOnlyStrict engine");
    assert_eq!(ro_report.valid_frames, 4);
    let ro_err = ro_engine.append(
        &AuditEventKind::ParamChange,
        "operator",
        &AuditPayload::Other("must-not-commit".into()),
    );
    assert!(matches!(ro_err, Err(AuditError::StorageUnavailable(_))));
    assert_eq!(ro_engine.query(&AuditQuery::default()).total, 4);
    assert_eq!(
        ro_engine
            .wal_stats()
            .expect("ro stats")
            .expect("attached")
            .frame_count,
        4
    );
    let ro_verify = ro_engine
        .verify_wal_chain()
        .expect("ro verify")
        .expect("attached");
    assert_eq!(ro_verify.valid_frames, 4);
    assert_eq!(ro_verify.head_hash, stats_after.head_hash);
    drop(ro_engine);

    // Disabled signer rejects append fail-closed with AuditError::UnsignedEvent and 0 WAL writes.
    let (mut disabled_wal, _) = AuditEngine::with_wal(
        &FrozenClock::new(Timestamp(0)),
        SignerHandle::disabled(),
        AuditWalConfig::for_path(wal_path, WalOpenMode::ReadWriteStrict),
    )
    .expect("open disabled-signer WAL engine");
    assert_eq!(
        disabled_wal.append(
            &AuditEventKind::ParamChange,
            "operator",
            &AuditPayload::Other("unsigned".into()),
        ),
        Err(AuditError::UnsignedEvent)
    );
    assert_eq!(disabled_wal.query(&AuditQuery::default()).total, 4);
    assert_eq!(
        disabled_wal
            .wal_stats()
            .expect("disabled stats")
            .expect("attached")
            .frame_count,
        4
    );
}

#[test]
fn audit_engine_with_wal_torn_tail_recovery_and_interior_tamper_fail_closed() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let wal_path = tmp.path().join("engine_crash.wal");

    let (mut engine, _) = AuditEngine::with_wal(
        &FrozenClock::new(Timestamp(1_000)),
        SignerHandle::new(),
        AuditWalConfig::for_path(wal_path.clone(), WalOpenMode::ReadWriteRecoverTail),
    )
    .expect("open fresh WAL engine");
    let ev0 = engine
        .append(
            &AuditEventKind::ParamChange,
            "ops",
            &AuditPayload::Other("committed-0".into()),
        )
        .expect("ev0");
    let ev1 = engine
        .append(
            &AuditEventKind::ParamChange,
            "ops",
            &AuditPayload::Other("committed-1".into()),
        )
        .expect("ev1");
    let valid_end_after_ev1 = engine
        .wal_stats()
        .expect("stats after ev1")
        .expect("attached")
        .file_bytes;
    let _ev2 = engine
        .append(
            &AuditEventKind::ParamChange,
            "ops",
            &AuditPayload::Other("inflight-torn-2".into()),
        )
        .expect("ev2");
    let full_len = engine
        .wal_stats()
        .expect("stats after ev2")
        .expect("attached")
        .file_bytes;
    drop(engine);

    // Inject torn final frame (13 bytes truncated off EOF).
    let torn_len = full_len - 13;
    {
        let file = OpenOptions::new()
            .write(true)
            .open(&wal_path)
            .expect("open for torn tail");
        file.set_len(torn_len).expect("truncate");
        file.sync_all().expect("sync");
    }

    // Strict modes reject fail-closed without mutating file length.
    for mode in [WalOpenMode::ReadOnlyStrict, WalOpenMode::ReadWriteStrict] {
        let res = AuditEngine::with_wal(
            &FrozenClock::new(Timestamp(0)),
            SignerHandle::disabled(),
            AuditWalConfig::for_path(wal_path.clone(), mode),
        );
        assert!(
            matches!(res, Err(AuditError::StorageUnavailable(_))),
            "strict mode {mode:?} must reject torn tail"
        );
        assert_eq!(std::fs::metadata(&wal_path).expect("stat").len(), torn_len);
    }

    // ReadWriteRecoverTail truncates torn tail, hydrates [ev0, ev1], and resumes cleanly.
    let (mut recovered, rec_report) = AuditEngine::with_wal(
        &FrozenClock::new(Timestamp(500)),
        SignerHandle::new(),
        AuditWalConfig::for_path(wal_path.clone(), WalOpenMode::ReadWriteRecoverTail),
    )
    .expect("recover torn tail via AuditEngine::with_wal");
    assert_eq!(rec_report.valid_frames, 2);
    assert_eq!(rec_report.valid_bytes, valid_end_after_ev1);
    assert_eq!(
        rec_report.truncated_tail_bytes,
        torn_len - valid_end_after_ev1
    );
    assert_eq!(
        recovered.query(&AuditQuery::default()).events,
        vec![ev0, ev1.clone()]
    );

    let resumed = recovered
        .append(
            &AuditEventKind::DataConfigChange,
            "ops",
            &AuditPayload::Other("resumed-2".into()),
        )
        .expect("append after recovery");
    assert_eq!(resumed.event_id, EventId(2));
    assert_eq!(resumed.prev, Some(EventId(1)));
    assert_eq!(resumed.at, Timestamp(ev1.at.0 + 1));
    let verified = recovered
        .verify_wal_chain()
        .expect("verify post-recovery")
        .expect("attached");
    assert_eq!(verified.valid_frames, 3);
    assert_eq!(verified.truncated_tail_bytes, 0);
    let intact_len = recovered
        .wal_stats()
        .expect("stats intact")
        .expect("attached")
        .file_bytes;
    drop(recovered);

    // Flip 1 byte inside interior frame 0 payload (16B file header + 52B frame header + 5B).
    let tamper_offset = 16 + 52 + 5;
    {
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&wal_path)
            .expect("open for interior tamper");
        file.seek(SeekFrom::Start(tamper_offset)).expect("seek");
        let mut byte = [0u8; 1];
        file.read_exact(&mut byte).expect("read byte");
        file.seek(SeekFrom::Start(tamper_offset))
            .expect("seek back");
        file.write_all(&[byte[0] ^ 0x01]).expect("flip bit");
        file.sync_all().expect("sync tamper");
    }

    for mode in [
        WalOpenMode::ReadOnlyStrict,
        WalOpenMode::ReadWriteStrict,
        WalOpenMode::ReadWriteRecoverTail,
    ] {
        let res = AuditEngine::with_wal(
            &FrozenClock::new(Timestamp(0)),
            SignerHandle::disabled(),
            AuditWalConfig::for_path(wal_path.clone(), mode),
        );
        assert!(
            matches!(res, Err(AuditError::StorageUnavailable(_))),
            "interior tamper must fail closed in mode {mode:?}"
        );
        assert_eq!(
            std::fs::metadata(&wal_path).expect("stat").len(),
            intact_len,
            "interior tamper must never truncate WAL"
        );
    }
}
