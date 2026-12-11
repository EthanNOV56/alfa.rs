//! External public-API contract suite for L3 `alfars-audit` (ADR-017 Stage 1).
//!
//! Exercises the crate root facade strictly as an external consumer:
//! - Fail-closed unsigned event rejection (`SignerHandle::disabled`)
//! - `AuditPayload::Structured` schema and bounded JSON validation + subject query matching
//! - UTC civil-date `covers(period, at)` boundary queries & archiving (`DEBT-044` regression)
//! - Non-zero monotonic `AuditResult::query_at`
//! - `ExchangeAuditEntry::approval_evidence_ok` & clean core `CheckpointStore` recording

use alfars_audit::{
    AUDIT_WAL_FORMAT_VERSION, AuditEngine, AuditError, AuditEventKind, AuditPayload, AuditQuery,
    AuditResult, AuditSink, AuditSinkHandle, AuditWalConfig, AuditWalError, AuditWalLog,
    AuditWalRecord, DEFAULT_AUDIT_MAX_FILE_BYTES, DEFAULT_AUDIT_MAX_FRAME_BYTES,
    DEFAULT_AUDIT_MAX_JSON_DEPTH, EventId, ExchangeAuditEntry, ExchangeKind, RetentionKind,
    RetentionPolicy, SignatureId, SignedAuditEvent, SignerHandle,
};
use alfars_contracts::domain_ids::audit::ApprovalId;
use alfars_contracts::governance::artifact_closure::{
    ArtifactClosureId, ArtifactKind, PromotionBinding,
};
use alfars_core::codec::json::{JsonLimits, deserialize_json_bounded};
use alfars_core::ids::StorageHandle;
use alfars_core::time::{Date, DateRange, Duration, FrozenClock, Timestamp};
use alfars_persistence::{Checkpoint, CheckpointStore, PersistenceStore};

const MICROS_PER_DAY: u64 = 86_400_000_000;

#[test]
fn root_reexports_and_unsigned_rejection_contract() {
    assert_eq!(AUDIT_WAL_FORMAT_VERSION, 1);
    assert_eq!(DEFAULT_AUDIT_MAX_FRAME_BYTES, 1024 * 1024);
    assert_eq!(DEFAULT_AUDIT_MAX_FILE_BYTES, 64 * 1024 * 1024);
    assert_eq!(DEFAULT_AUDIT_MAX_JSON_DEPTH, JsonLimits::DEFAULT_MAX_DEPTH);

    // Ensure WAL types are reachable from crate root.
    let _ = (
        std::any::type_name::<AuditWalConfig>(),
        std::any::type_name::<AuditWalError>(),
        std::any::type_name::<AuditWalLog>(),
        std::any::type_name::<AuditWalRecord>(),
        std::any::type_name::<AuditResult>(),
        std::any::type_name::<SignedAuditEvent>(),
    );

    let mut disabled = AuditEngine::new(
        &FrozenClock::new(Timestamp(10)),
        SignerHandle::disabled(),
        StorageHandle(1),
    );
    assert_eq!(
        disabled.append(
            &AuditEventKind::ParamChange,
            "operator",
            &AuditPayload::Other("rejected".into()),
        ),
        Err(AuditError::UnsignedEvent)
    );

    let mut sink = AuditSinkHandle::from_engine(&disabled);
    assert_eq!(
        sink.append(
            &AuditEventKind::IncidentReview,
            "operator",
            &AuditPayload::Other("rejected-via-sink".into()),
        ),
        Err(AuditError::UnsignedEvent)
    );

    let binding = PromotionBinding {
        closure_id: ArtifactClosureId::parse("c".repeat(64)).expect("closure id"),
        kind: ArtifactKind::Model,
        payload_sha256: "d".repeat(64),
        source_namespace: "research".into(),
        target_namespace: "prod".into(),
        approval: Some(ApprovalId::new(7)),
    };
    assert_eq!(
        disabled.record_artifact_promotion("release-bot", &binding),
        Err(AuditError::UnsignedEvent)
    );
    assert_eq!(disabled.query(&AuditQuery::default()).total, 0);
}

#[test]
fn structured_payload_validation_and_query_subject_contract() {
    let mut engine = AuditEngine::new(
        &FrozenClock::new(Timestamp(100)),
        SignerHandle::new(),
        StorageHandle(1),
    );

    // Invalid actor rejected fail-closed.
    assert_eq!(
        engine.append(
            &AuditEventKind::ParamChange,
            "   ",
            &AuditPayload::Other("x".into()),
        ),
        Err(AuditError::ValidationFailed)
    );

    // Invalid Structured payloads rejected fail-closed (empty schema, over-256B, NUL, malformed, duplicate key).
    for (schema, payload_json) in [
        ("", r#"{"ok":true}"#),
        (" leading", r#"{"ok":true}"#),
        ("x\0y", r#"{"ok":true}"#),
        ("alfars.test.v1", ""),
        ("alfars.test.v1", "{malformed"),
        ("alfars.test.v1", r#"{"a":1,"a":2}"#),
    ] {
        assert_eq!(
            engine.append(
                &AuditEventKind::ResearchCoordination,
                "coordinator",
                &AuditPayload::Structured {
                    schema: schema.into(),
                    payload_json: payload_json.into(),
                },
            ),
            Err(AuditError::ValidationFailed),
            "must reject schema={schema:?}, payload={payload_json:?}"
        );
    }
    assert_eq!(
        engine.append(
            &AuditEventKind::ResearchCoordination,
            "coordinator",
            &AuditPayload::Structured {
                schema: "s".repeat(257),
                payload_json: "{}".into(),
            },
        ),
        Err(AuditError::ValidationFailed)
    );
    assert_eq!(engine.query(&AuditQuery::default()).total, 0);

    // Valid Structured payload accepted, signed, and matchable by schema or JSON content.
    let ev = engine
        .append(
            &AuditEventKind::ResearchCoordination,
            "coordinator",
            &AuditPayload::Structured {
                schema: "alfars.distributed.research_coordination.v1".into(),
                payload_json: r#"{"wave_id":"wave-99"}"#.into(),
            },
        )
        .expect("valid structured event");
    assert_eq!(ev.event_id, EventId(0));
    assert_eq!(ev.signature, SignatureId(0));
    assert_eq!(ev.prev, None);

    let by_schema = engine.query(&AuditQuery {
        subject: Some("research_coordination.v1".into()),
        ..AuditQuery::default()
    });
    assert_eq!(by_schema.total, 1);
    assert_eq!(by_schema.events[0], ev);

    let by_body = engine.query(&AuditQuery {
        kinds: vec![AuditEventKind::ResearchCoordination],
        subject: Some("wave-99".into()),
        ..AuditQuery::default()
    });
    assert_eq!(by_body.total, 1);
    assert_eq!(by_body.events[0], ev);
}

#[test]
fn debt_044_utc_day_boundaries_and_nonzero_query_at_contract() {
    // Non-zero query_at even on empty engine seeded at Timestamp(0).
    let empty_engine = AuditEngine::new(
        &FrozenClock::new(Timestamp(0)),
        SignerHandle::new(),
        StorageHandle(1),
    );
    let empty_res = empty_engine.query(&AuditQuery::default());
    assert_eq!(empty_res.total, 0);
    assert_eq!(empty_res.query_at, Timestamp(1));
    assert!(empty_res.degraded.is_none());

    // Leap day 2024-02-29 exact UTC microsecond boundaries.
    let leap = Date::from_civil(2024, 2, 29).expect("leap day");
    let leap_start = u64::from(leap.days()) * MICROS_PER_DAY;
    let leap_end = (u64::from(leap.days()) + 1) * MICROS_PER_DAY - 1;
    let leap_range = DateRange::new(leap, leap).expect("leap range");

    // Seed 2 µs before leap_start so:
    //   ev0.at = leap_start - 1 (2024-02-28T23:59:59.999999Z) -> OUTSIDE
    //   ev1.at = leap_start     (2024-02-29T00:00:00.000000Z) -> INSIDE
    let mut e_start = AuditEngine::new(
        &FrozenClock::new(Timestamp(leap_start - 2)),
        SignerHandle::new(),
        StorageHandle(1),
    );
    let ev_before = e_start
        .append(
            &AuditEventKind::ParamChange,
            "lab",
            &AuditPayload::Other("before-leap".into()),
        )
        .expect("ev_before");
    let ev_at_start = e_start
        .append(
            &AuditEventKind::ParamChange,
            "lab",
            &AuditPayload::Other("at-leap-start".into()),
        )
        .expect("ev_at_start");
    assert_eq!(ev_before.at, Timestamp(leap_start - 1));
    assert_eq!(ev_at_start.at, Timestamp(leap_start));

    let res_start = e_start.query(&AuditQuery {
        period: Some(leap_range),
        ..AuditQuery::default()
    });
    assert_eq!(res_start.total, 1);
    assert_eq!(res_start.events[0], ev_at_start);
    assert!(res_start.query_at >= ev_at_start.at);

    // Seed 1 µs before leap_end so:
    //   ev_at_end.at = leap_end     (2024-02-29T23:59:59.999999Z) -> INSIDE
    //   ev_after.at  = leap_end + 1 (2024-03-01T00:00:00.000000Z) -> OUTSIDE
    let mut e_end = AuditEngine::new(
        &FrozenClock::new(Timestamp(leap_end - 1)),
        SignerHandle::new(),
        StorageHandle(1),
    );
    let ev_at_end = e_end
        .append(
            &AuditEventKind::ParamChange,
            "lab",
            &AuditPayload::Other("at-leap-end".into()),
        )
        .expect("ev_at_end");
    let ev_after = e_end
        .append(
            &AuditEventKind::ParamChange,
            "lab",
            &AuditPayload::Other("after-leap".into()),
        )
        .expect("ev_after");
    assert_eq!(ev_at_end.at, Timestamp(leap_end));
    assert_eq!(ev_after.at, Timestamp(leap_end + 1));

    let policy = RetentionPolicy {
        kind: RetentionKind::Permanent,
        duration: Duration::from_micros(0),
        backup_required: false,
    };
    let archive_id = e_end.archive(&leap_range, &policy).expect("archive leap");
    let archived = e_end.query(&AuditQuery {
        archive_id: Some(archive_id),
        ..AuditQuery::default()
    });
    assert_eq!(archived.total, 1);
    assert_eq!(archived.events[0], ev_at_end);
    assert_eq!(archived.query_at, ev_after.at);
}

#[test]
fn exchange_audit_approval_evidence_and_checkpoint_record_contract() {
    let valid_json = r#"{"fingerprint_ref":"fp-9","release_diff_summary":"ok","gate_conclusion_ref":"pass","approver":"ops-lead","at":777}"#;
    let valid = ExchangeAuditEntry {
        kind: ExchangeKind::Approval,
        artifact_ref: "pkg-7.2".into(),
        writer_role: "refresh".into(),
        actor: Some("ops-lead".into()),
        evidence: Some(valid_json.into()),
        at: 777,
    };
    assert!(valid.approval_evidence_ok());

    let duplicate_key = ExchangeAuditEntry {
        evidence: Some(
            r#"{"fingerprint_ref":"fp-9","release_diff_summary":"ok","gate_conclusion_ref":"pass","approver":"attacker","approver":"ops-lead","at":777}"#
                .into(),
        ),
        ..valid.clone()
    };
    assert!(!duplicate_key.approval_evidence_ok());

    let wrong_at = ExchangeAuditEntry {
        at: 778,
        ..valid.clone()
    };
    assert!(!wrong_at.approval_evidence_ok());

    let wrong_approver = ExchangeAuditEntry {
        actor: Some("other-user".into()),
        ..valid.clone()
    };
    assert!(!wrong_approver.approval_evidence_ok());

    let store = PersistenceStore::new(StorageHandle(9), "v1".into());
    valid
        .record(&store, "pkg-7")
        .expect("record exchange entry");
    let bytes = CheckpointStore::new(&store)
        .load(&Checkpoint::new("lab.exchange.audit.pkg-7"))
        .expect("load persisted exchange audit checkpoint");
    let roundtrip: ExchangeAuditEntry =
        deserialize_json_bounded(&bytes, JsonLimits::new(1024 * 1024, 64))
            .expect("decode persisted exchange audit entry");
    assert_eq!(roundtrip, valid);
}
