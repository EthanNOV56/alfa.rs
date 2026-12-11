//! External public-API contract suite for L3 `alfars-audit` (ADR-017 Stages 1–2).
//!
//! Exercises the crate root facade strictly as an external consumer:
//! - Fail-closed unsigned event rejection (`SignerHandle::disabled`)
//! - `AuditPayload::Structured` schema and bounded JSON validation + subject query matching
//! - UTC civil-date `covers(period, at)` boundary queries & archiving (`DEBT-044` regression)
//! - Non-zero monotonic `AuditResult::query_at`
//! - `ExchangeAuditEntry::approval_evidence_ok` & clean core `CheckpointStore` recording
//! - Stage 2: `AuditEngine::verify_artifact_promotion`, `factor_decision` SHA-256 issuance/replay,
//!   and `recon::reconcile_plan_fills` gross & fail-closed slippage contracts

use alfars_audit::{
    AUDIT_WAL_FORMAT_VERSION, AuditEngine, AuditError, AuditEventKind, AuditPayload, AuditQuery,
    AuditResult, AuditSink, AuditSinkHandle, AuditWalConfig, AuditWalError, AuditWalLog,
    AuditWalRecord, DEFAULT_AUDIT_MAX_FILE_BYTES, DEFAULT_AUDIT_MAX_FRAME_BYTES,
    DEFAULT_AUDIT_MAX_JSON_DEPTH, EventId, ExchangeAuditEntry, ExchangeKind,
    ExecutionReconcileReport, ExpectedFill, FactorCurrentState, FactorDecisionEvent,
    FactorDecisionInput, FactorDecisionKind, FamilyDecisionEvent, FamilyDecisionInput,
    FamilyDecisionKind, PlanTargetRef, RetentionKind, RetentionPolicy, SignatureId,
    SignedAuditEvent, SignerHandle, reconcile_plan_fills, replay_factor_decisions,
    replay_family_decisions,
};
use alfars_contracts::domain_ids::audit::ApprovalId;
use alfars_contracts::domain_ids::diag::{
    CohortId, FamilyAliasId, FamilyPolicyId, HypothesisAttemptId, HypothesisFamilyId,
};
use alfars_contracts::domain_ids::expr::{
    FactorAdmissionRejection, FactorFreshness, FactorLifecycle, FactorReleaseId,
};
use alfars_contracts::domain_ids::warehouse::{FactorValueId, PerformanceSnapshotId};
use alfars_contracts::governance::artifact_closure::{
    ArtifactClosure, ArtifactClosureId, ArtifactClosureInput, ArtifactKind, ClosureError,
    PromotionBinding, PromotionReceipt,
};
use alfars_contracts::trading::exec::{Fill, FillStatus, OrderId, PartialReason, RejectReason};
use alfars_core::codec::canonical_json::{Sha256Sink, canonical_json_to_vec_bounded};
use alfars_core::codec::json::{JsonLimits, deserialize_json_bounded};
use alfars_core::ids::{InstrumentId, Sha256Hex, StorageHandle};
use alfars_core::time::{Date, DateRange, Duration, FrozenClock, Timestamp};
use alfars_persistence::{Checkpoint, CheckpointStore, PersistenceStore};
use std::io::Write;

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

fn sha256_label(label: &str) -> String {
    let mut sink = Sha256Sink::new();
    sink.write_all(label.as_bytes()).expect("sha256 write");
    let (_, digest) = sink.finish();
    Sha256Hex::<()>::from_bytes(digest).into_inner()
}

#[test]
fn verify_artifact_promotion_contract_pass_and_tamper_fail_closed() {
    let closure = ArtifactClosure::seal(ArtifactClosureInput {
        kind: ArtifactKind::Factor,
        source_namespace: "research-ns".into(),
        source_artifact_id: "alpha-factor-1".into(),
        source_batch_id: None,
        dependency_ids: vec![],
        recipe_canonical_json: r#"{"expr":"cs_rank(ret_20d)"}"#.into(),
        preprocessing_params_json: r#"{"winsorize":0.01}"#.into(),
        code_git_hash: "contract-sha".into(),
        created_at_micros: 1_700_000_000_000_000,
        payload: b"immutable-factor-closure".to_vec(),
    })
    .expect("seal closure");
    let binding = PromotionBinding {
        closure_id: closure.id.clone(),
        kind: closure.kind,
        payload_sha256: closure.payload_sha256.clone(),
        source_namespace: closure.source_namespace.clone(),
        target_namespace: "prod-ns".into(),
        approval: Some(ApprovalId::new(42)),
    };

    let mut engine = AuditEngine::new(
        &FrozenClock::new(Timestamp(500)),
        SignerHandle::new(),
        StorageHandle(3),
    );
    let signed = engine
        .record_artifact_promotion("release-lead", &binding)
        .expect("record promotion");
    let receipt = PromotionReceipt::derive(
        &binding,
        "release-lead",
        signed.event_id.0,
        signed.signature.0,
        signed.at.0,
        format!("artifact-closure/v1/{}", closure.id),
    )
    .expect("derive receipt");

    assert!(engine.verify_artifact_promotion(&receipt, &closure).is_ok());

    // Tampered signature fails closed.
    let mut tampered_sig = receipt.clone();
    tampered_sig.audit_signature_id = signed.signature.0 + 7;
    assert!(matches!(
        engine.verify_artifact_promotion(&tampered_sig, &closure),
        Err(ClosureError::AuditBindingMismatch(_))
    ));

    // Tampered approval fails closed.
    let mut tampered_approval = receipt.clone();
    tampered_approval.approval = None;
    assert!(matches!(
        engine.verify_artifact_promotion(&tampered_approval, &closure),
        Err(ClosureError::AuditBindingMismatch(_))
    ));

    // Empty engine lacking the signed promotion fails closed.
    let empty = AuditEngine::new(
        &FrozenClock::new(Timestamp(500)),
        SignerHandle::new(),
        StorageHandle(3),
    );
    assert!(matches!(
        empty.verify_artifact_promotion(&receipt, &closure),
        Err(ClosureError::AuditBindingMismatch(_))
    ));
}

#[test]
fn factor_decision_and_family_decision_issuance_codec_and_replay_contract() {
    let release_id = FactorReleaseId::parse(sha256_label("contract-release")).expect("release");
    let reserve = FactorDecisionEvent::issue(FactorDecisionInput {
        release_id: release_id.clone(),
        sequence: 1,
        predecessor_event_id: None,
        value_id: None,
        performance_id: None,
        phase_one_incomplete_fingerprint: None,
        family_id: None,
        policy_id: None,
        cohort_id: None,
        attempt_id: None,
        from_lifecycle: None,
        to_lifecycle: FactorLifecycle::Candidate,
        from_freshness: None,
        to_freshness: FactorFreshness::Valid,
        decision: FactorDecisionKind::Reserve,
        admission_rejections: vec![],
        evidence_fingerprints: vec![],
        actor: "researcher".into(),
        reason: "reserve candidate".into(),
        at_micros: 1_000,
    })
    .expect("reserve");

    let attempt_id = HypothesisAttemptId::parse(sha256_label("contract-attempt")).expect("attempt");
    let register = FactorDecisionEvent::issue(FactorDecisionInput {
        release_id: release_id.clone(),
        sequence: 2,
        predecessor_event_id: Some(reserve.id.clone()),
        value_id: Some(FactorValueId::parse(sha256_label("contract-value")).expect("value")),
        performance_id: Some(
            PerformanceSnapshotId::parse(sha256_label("contract-perf")).expect("perf"),
        ),
        phase_one_incomplete_fingerprint: None,
        family_id: Some(HypothesisFamilyId::parse(sha256_label("contract-family")).expect("fam")),
        policy_id: Some(FamilyPolicyId::parse(sha256_label("contract-policy")).expect("pol")),
        cohort_id: Some(CohortId::parse(sha256_label("contract-cohort")).expect("coh")),
        attempt_id: Some(attempt_id.clone()),
        from_lifecycle: Some(FactorLifecycle::Candidate),
        to_lifecycle: FactorLifecycle::Registered,
        from_freshness: Some(FactorFreshness::Valid),
        to_freshness: FactorFreshness::Valid,
        decision: FactorDecisionKind::Register,
        admission_rejections: vec![],
        evidence_fingerprints: vec![sha256_label("contract-evidence")],
        actor: "researcher".into(),
        reason: "admit factor".into(),
        at_micros: 1_010,
    })
    .expect("register");

    let encoded = register.encode_canonical().expect("encode canonical");
    let decoded = FactorDecisionEvent::decode_canonical(&encoded).expect("decode canonical");
    assert_eq!(decoded, register);

    // Shuffled + duplicate event replay yields deterministic state.
    let states: Vec<FactorCurrentState> =
        replay_factor_decisions(&[register.clone(), reserve.clone(), register.clone()])
            .expect("replay factor decisions");
    assert_eq!(states.len(), 1);
    assert_eq!(states[0].release_id, release_id);
    assert_eq!(states[0].lifecycle, Some(FactorLifecycle::Registered));
    assert_eq!(states[0].freshness, Some(FactorFreshness::Valid));
    assert_eq!(states[0].current_admission_attempt_id, Some(attempt_id));
    assert_eq!(states[0].last_event_id, register.id);

    // Format v2 incomplete phase-one reject validates & roundtrips.
    let inc_release = FactorReleaseId::parse(sha256_label("inc-release")).expect("inc-release");
    let inc_reserve = FactorDecisionEvent::issue(FactorDecisionInput {
        release_id: inc_release.clone(),
        sequence: 1,
        predecessor_event_id: None,
        value_id: None,
        performance_id: None,
        phase_one_incomplete_fingerprint: None,
        family_id: None,
        policy_id: None,
        cohort_id: None,
        attempt_id: None,
        from_lifecycle: None,
        to_lifecycle: FactorLifecycle::Candidate,
        from_freshness: None,
        to_freshness: FactorFreshness::Valid,
        decision: FactorDecisionKind::Reserve,
        admission_rejections: vec![],
        evidence_fingerprints: vec![],
        actor: "researcher".into(),
        reason: "reserve incomplete".into(),
        at_micros: 2_000,
    })
    .expect("inc reserve");
    let inc_fp = sha256_label("phase-one-incomplete");
    let inc_reject = FactorDecisionEvent::issue(FactorDecisionInput {
        release_id: inc_release,
        sequence: 2,
        predecessor_event_id: Some(inc_reserve.id.clone()),
        value_id: Some(FactorValueId::parse(sha256_label("inc-value")).expect("val")),
        performance_id: None,
        phase_one_incomplete_fingerprint: Some(inc_fp.clone()),
        family_id: Some(HypothesisFamilyId::parse(sha256_label("contract-family")).expect("fam")),
        policy_id: Some(FamilyPolicyId::parse(sha256_label("contract-policy")).expect("pol")),
        cohort_id: Some(CohortId::parse(sha256_label("contract-cohort")).expect("coh")),
        attempt_id: Some(HypothesisAttemptId::parse(sha256_label("inc-attempt")).expect("att")),
        from_lifecycle: Some(FactorLifecycle::Candidate),
        to_lifecycle: FactorLifecycle::Rejected,
        from_freshness: Some(FactorFreshness::Valid),
        to_freshness: FactorFreshness::Valid,
        decision: FactorDecisionKind::Reject,
        admission_rejections: vec![FactorAdmissionRejection::MultipleTestingNotSelected],
        evidence_fingerprints: vec![inc_fp],
        actor: "researcher".into(),
        reason: "phase one incomplete".into(),
        at_micros: 2_010,
    })
    .expect("inc reject");
    assert_eq!(inc_reject.format_version, 2);
    assert!(inc_reject.validate().is_ok());

    // Tampered decision fails validation.
    let mut tampered = inc_reject.clone();
    tampered.reason = "tampered".into();
    assert_eq!(tampered.validate(), Err(AuditError::ValidationFailed));

    // Family lifecycle replay contract.
    let fam_id = HypothesisFamilyId::parse(sha256_label("fam-contract")).expect("fam-contract");
    let p1 = FamilyPolicyId::parse(sha256_label("p1")).expect("p1");
    let p2 = FamilyPolicyId::parse(sha256_label("p2")).expect("p2");
    let create = FamilyDecisionEvent::issue(FamilyDecisionInput {
        family_id: fam_id.clone(),
        sequence: 1,
        predecessor_event_id: None,
        alias_id: None,
        prior_policy_id: None,
        policy_id: p1.clone(),
        decision: FamilyDecisionKind::Create,
        actor: "researcher".into(),
        reason: "create".into(),
        at_micros: 100,
    })
    .expect("create");
    let alias = FamilyDecisionEvent::issue(FamilyDecisionInput {
        family_id: fam_id.clone(),
        sequence: 2,
        predecessor_event_id: Some(create.id.clone()),
        alias_id: Some(FamilyAliasId::parse(sha256_label("alias-1")).expect("alias")),
        prior_policy_id: Some(p1.clone()),
        policy_id: p1.clone(),
        decision: FamilyDecisionKind::AddAlias,
        actor: "researcher".into(),
        reason: "alias".into(),
        at_micros: 110,
    })
    .expect("alias");
    let revise = FamilyDecisionEvent::issue(FamilyDecisionInput {
        family_id: fam_id.clone(),
        sequence: 3,
        predecessor_event_id: Some(alias.id.clone()),
        alias_id: None,
        prior_policy_id: Some(p1),
        policy_id: p2.clone(),
        decision: FamilyDecisionKind::RevisePolicy,
        actor: "researcher".into(),
        reason: "revise".into(),
        at_micros: 120,
    })
    .expect("revise");
    let fam_encoded = revise.encode_canonical().expect("encode family");
    assert_eq!(
        FamilyDecisionEvent::decode_canonical(&fam_encoded).expect("decode family"),
        revise
    );
    assert_eq!(
        replay_family_decisions(&[revise, create, alias]).expect("family replay"),
        vec![(fam_id, p2)]
    );
}

#[test]
fn reconcile_plan_fills_contract_gross_partial_rejected_and_fail_closed() {
    let targets = vec![
        PlanTargetRef {
            instrument: 1,
            quantity: 100.0,
            value: 1_000.0,
        },
        PlanTargetRef {
            instrument: 2,
            quantity: -50.0,
            value: -1_000.0,
        },
    ];
    let fills = vec![
        Fill {
            order_id: OrderId(1),
            instrument: InstrumentId::new(1),
            filled_qty: 60.0,
            price: 10.1,
            fees: 0.5,
            status: FillStatus::Partial {
                reason: PartialReason::Liquidity,
            },
            at: Timestamp::from_micros(86_400_000_000),
            event_id: None,
        },
        Fill {
            order_id: OrderId(2),
            instrument: InstrumentId::new(2),
            filled_qty: -50.0,
            price: 20.0,
            fees: 0.5,
            status: FillStatus::Filled,
            at: Timestamp::from_micros(86_400_000_000),
            event_id: None,
        },
        Fill {
            order_id: OrderId(3),
            instrument: InstrumentId::new(999),
            filled_qty: 10.0,
            price: 5.0,
            fees: 0.0,
            status: FillStatus::Rejected {
                reason: RejectReason::Suspended,
            },
            at: Timestamp::from_micros(86_400_000_000),
            event_id: None,
        },
    ];

    let report = reconcile_plan_fills("contract-plan", &targets, fills, "v1", 86_400_000_000)
        .expect("reconcile");
    assert_eq!(
        report.expected,
        vec![
            ExpectedFill {
                instrument: 1,
                qty: 100.0
            },
            ExpectedFill {
                instrument: 2,
                qty: -50.0
            },
        ]
    );
    assert_eq!(report.fills.len(), 3);
    assert!((report.expected_qty - 150.0).abs() < 1e-12);
    assert!((report.actual_qty - 110.0).abs() < 1e-12);
    assert!((report.fill_rate - 110.0 / 150.0).abs() < 1e-12);
    assert!((report.deviation - 40.0).abs() < 1e-12);
    // slip_num = 60 * 0.1 + 50 * 0 = 6.0; slip_den = 60 * 10 + 50 * 20 = 1600 -> 37.5 bps
    assert!((report.slippage_bps - 37.5).abs() < 1e-12);

    // Wire JSON round-trip preserves ExecutionReconcileReport exactly.
    let wire = canonical_json_to_vec_bounded(&report, 1024 * 1024).expect("serialize report");
    let parsed: ExecutionReconcileReport =
        deserialize_json_bounded(&wire, JsonLimits::new(1024 * 1024, 64))
            .expect("deserialize report");
    assert_eq!(parsed, report);

    // Fail-closed unknown active fill instrument.
    assert_eq!(
        reconcile_plan_fills(
            "bad-inst",
            &targets,
            vec![Fill {
                order_id: OrderId(4),
                instrument: InstrumentId::new(777),
                filled_qty: 10.0,
                price: 10.0,
                fees: 0.0,
                status: FillStatus::Filled,
                at: Timestamp::from_micros(1),
                event_id: None,
            }],
            "v1",
            1,
        ),
        Err(AuditError::ValidationFailed)
    );
}
