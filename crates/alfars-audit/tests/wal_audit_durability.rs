//! End-to-end durability, crash tail-recovery, tamper fail-closed, and lock
//! contention contract tests for L3 `alfars-audit::wal_log::AuditWalLog`
//! backed by L1 `alfars-persistence::wal::WalStore` (ADR-009 Stage 3b).

use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};

use alfars_audit::{
    AuditEngine, AuditEventKind, AuditPayload, AuditWalConfig, AuditWalError, AuditWalLog,
    DecisionStatement, DecisionType, EventId, SecurityEvent, SecurityEventKind, SignerHandle,
};
use alfars_contracts::domain_ids::audit::ApprovalId;
use alfars_contracts::governance::artifact_closure::{
    ArtifactClosureId, ArtifactKind, PromotionBinding,
};
use alfars_contracts::governance::decision_facts::{DecisionFact, RiskInterventionFact};
use alfars_contracts::governance::risk_exec_facts::{InterventionMode, RiskDecision};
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

    // Mint signed events via existing AuditEngine (preserving 100% existing API)
    // and durably persist them through AuditWalLog.
    let mut engine = AuditEngine::new(
        &FrozenClock::new(Timestamp(1_000)),
        SignerHandle::new(),
        StorageHandle(1),
    );
    let ev0 = engine
        .append(
            &AuditEventKind::OrderSubmitted,
            "exec-router",
            &AuditPayload::Other("order-001".into()),
        )
        .expect("append ev0");
    let ev1 = engine
        .record_decision_fact(&DecisionFact::RiskIntervention(RiskInterventionFact {
            actor: "risk-guard".into(),
            at: Timestamp(1_002),
            mode: InterventionMode::Intraday,
            action: RiskDecision::Block {
                reason: "max-drawdown".into(),
            },
            approval: None,
        }))
        .expect("append ev1");
    let ev2 = engine
        .record_artifact_promotion("release-bot", &sample_promotion_binding())
        .expect("append ev2");

    let (mut log, open_report) = AuditWalLog::open(AuditWalConfig::for_path(
        wal_path.clone(),
        WalOpenMode::ReadWriteStrict,
    ))
    .expect("open fresh audit WAL");
    assert_eq!(open_report.valid_frames, 0);
    assert_eq!(open_report.truncated_tail_bytes, 0);

    let r0 = log.append_signed(&ev0).expect("persist ev0");
    let batch = log
        .append_batch_signed(&[ev1.clone(), ev2.clone()])
        .expect("persist ev1+ev2 batch");
    assert_eq!(r0.seq, WalSeq(0));
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[0].seq, WalSeq(1));
    assert_eq!(batch[0].prev_hash, r0.frame_hash);
    assert_eq!(batch[1].seq, WalSeq(2));
    assert_eq!(batch[1].prev_hash, batch[0].frame_hash);

    // Standalone signed record via record_event (also verify disabled signer fails closed).
    let disabled = SignerHandle::disabled();
    assert!(matches!(
        log.record_event(
            &disabled,
            Timestamp(1_004),
            AuditEventKind::SecurityEvent,
            "kms",
            AuditPayload::Other("forbidden".into()),
        ),
        Err(AuditWalError::AuditInvariant(_))
    ));
    let r3 = log
        .record_event(
            &SignerHandle::new(),
            Timestamp(1_005),
            AuditEventKind::SecurityEvent,
            "kms-rotator",
            AuditPayload::Security(SecurityEvent {
                kind: SecurityEventKind::KeyOperation,
                at: Timestamp(1_005),
                actor: "kms-rotator".into(),
                detail: "rotate-signing-key-v2".into(),
                version: Some("v2".into()),
            }),
        )
        .expect("record ev3");
    assert_eq!(r3.seq, WalSeq(3));
    assert_eq!(r3.prev_hash, batch[1].frame_hash);

    let verified_live = log.verify_chain().expect("verify live chain");
    assert_eq!(verified_live.valid_frames, 4);
    assert_eq!(verified_live.head_hash, r3.frame_hash);
    let expected_events = vec![ev0, ev1, ev2, r3.event.clone()];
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
    let slice = ro_log
        .replay(WalSeq(2), 10, 64 * 1024)
        .expect("replay from seq 2");
    assert_eq!(slice.len(), 2);
    assert_eq!(slice[0].event, expected_events[2]);
    assert_eq!(slice[1].event, expected_events[3]);

    let verified_ro = ro_log.verify_chain().expect("verify chain after reopen");
    assert_eq!(verified_ro.valid_frames, 4);
    assert_eq!(verified_ro.head_hash, expected_head_hash);

    // ReadOnlyStrict rejects writes fail-closed.
    assert!(matches!(
        ro_log.record_event(
            &SignerHandle::new(),
            Timestamp(1_006),
            AuditEventKind::OrderSubmitted,
            "exec",
            AuditPayload::Other("denied".into()),
        ),
        Err(AuditWalError::Persistence(
            PersistenceError::ReadOnlyViolation(_)
        ))
    ));
}

#[test]
fn audit_wal_torn_tail_crash_recovery_and_strict_rejection() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let wal_path = tmp.path().join("audit_torn_tail.wal");
    let signer = SignerHandle::new();

    let (mut log, _) = AuditWalLog::open(AuditWalConfig::for_path(
        wal_path.clone(),
        WalOpenMode::ReadWriteRecoverTail,
    ))
    .expect("open writable WAL");

    let r0 = log
        .record_event(
            &signer,
            Timestamp(10),
            AuditEventKind::ParamChange,
            "quant-ops",
            AuditPayload::Human(DecisionStatement {
                decision_id: "dec-01".into(),
                subject: "momentum-v3".into(),
                at: Timestamp(10),
                user: "quant-ops".into(),
                decision_type: DecisionType::DeployToProduction,
                rationale: "Validated out-of-sample sharpe and turnover limits".into(),
                risk_acknowledgment: "approved".into(),
                mitigation_plan: Some("circuit-breaker".into()),
            }),
        )
        .expect("record 0");
    let r1 = log
        .record_event(
            &signer,
            Timestamp(20),
            AuditEventKind::Fill,
            "exec-sim",
            AuditPayload::Other("fill-100".into()),
        )
        .expect("record 1");
    let valid_end_after_r1 = log.stats().file_bytes;
    let r2 = log
        .record_event(
            &signer,
            Timestamp(30),
            AuditEventKind::Fill,
            "exec-sim",
            AuditPayload::Other("torn-inflight-fill-200".into()),
        )
        .expect("record 2");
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
    let r2_resumed = recovered
        .record_event(
            &signer,
            Timestamp(31),
            AuditEventKind::Fill,
            "exec-sim",
            AuditPayload::Other("resumed-fill-201".into()),
        )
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
    let signer = SignerHandle::new();

    let (mut log, _) = AuditWalLog::open(AuditWalConfig::for_path(
        wal_path.clone(),
        WalOpenMode::ReadWriteStrict,
    ))
    .expect("open WAL");

    let r0 = log
        .record_event(
            &signer,
            Timestamp(100),
            AuditEventKind::OrderSubmitted,
            "trader-a",
            AuditPayload::Other("alpha-order-immutable".into()),
        )
        .expect("record 0");
    let _r1 = log
        .record_event(
            &signer,
            Timestamp(101),
            AuditEventKind::Fill,
            "trader-a",
            AuditPayload::Other("beta-fill-immutable".into()),
        )
        .expect("record 1");
    let _r2 = log
        .record_event(
            &signer,
            Timestamp(102),
            AuditEventKind::Fill,
            "trader-a",
            AuditPayload::Other("gamma-fill-immutable".into()),
        )
        .expect("record 2");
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

    let (mut writer1, _) = AuditWalLog::open(AuditWalConfig::for_path(
        wal_path.clone(),
        WalOpenMode::ReadWriteStrict,
    ))
    .expect("open writer 1");
    writer1
        .record_event(
            &SignerHandle::new(),
            Timestamp(1),
            AuditEventKind::OrderSubmitted,
            "writer-1",
            AuditPayload::Other("held-lock".into()),
        )
        .expect("writer 1 append");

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
    assert_eq!(writer2.next_event_id(), EventId(1));
}
