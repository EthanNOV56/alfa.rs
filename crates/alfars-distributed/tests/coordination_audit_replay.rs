//! Integration contract tests for `alfars_distributed::coordination_audit`
//! relocated from `alfars-audit` under ADR-017 Stage 1.

use alfars_audit::{
    AuditEngine, AuditError, AuditEventKind, AuditPayload, AuditQuery, SignerHandle,
};
use alfars_contracts::domain_ids::distributed::{
    MiningWaveId, ResearchTaskId, ResearchWorkerId, ResearchWorkerSessionId,
};
use alfars_core::codec::canonical_json::canonical_json_to_vec_bounded;
use alfars_core::ids::StorageHandle;
use alfars_core::time::{FrozenClock, Timestamp};
use alfars_distributed::coordination_audit::{
    RESEARCH_COORDINATION_AUDIT_SCHEMA, ResearchCoordinationAudit, ResearchCoordinationAuditKind,
    replay_research_coordination,
};
use alfars_persistence::legacy::research_transfer::ResearchCoordinatorAuthorityId;

fn encode_payload(payload: &ResearchCoordinationAudit) -> AuditPayload {
    let bytes = canonical_json_to_vec_bounded(payload, 1024 * 1024).expect("canonical encode");
    AuditPayload::Structured {
        schema: RESEARCH_COORDINATION_AUDIT_SCHEMA.to_string(),
        payload_json: String::from_utf8(bytes).expect("utf8"),
    }
}

#[test]
fn coordination_audit_structured_roundtrip_and_fail_closed_validation() {
    let authority_id =
        ResearchCoordinatorAuthorityId::parse("1".repeat(64)).expect("valid authority id");
    let wave_id = MiningWaveId::parse("2".repeat(64)).expect("valid wave id");
    let worker_id = ResearchWorkerId::parse("3".repeat(64)).expect("valid worker id");
    let session_id = ResearchWorkerSessionId::parse("4".repeat(64)).expect("valid session id");
    let task_id = ResearchTaskId::parse("5".repeat(64)).expect("valid task id");

    let mut engine = AuditEngine::new(
        &FrozenClock::new(Timestamp(1_000_000)),
        SignerHandle::new(),
        StorageHandle(1),
    );

    let p0 = ResearchCoordinationAudit {
        format_version: 1,
        kind: ResearchCoordinationAuditKind::AuthorityOpened,
        authority_id: authority_id.clone(),
        coordinator_generation: 1,
        wave_id: None,
        worker_id: None,
        session_id: None,
        task_id: None,
        fencing_epoch: None,
        owner_ids: vec![],
        error: None,
    };
    let p1 = ResearchCoordinationAudit {
        format_version: 1,
        kind: ResearchCoordinationAuditKind::WorkerRegistered,
        authority_id: authority_id.clone(),
        coordinator_generation: 1,
        wave_id: None,
        worker_id: Some(worker_id),
        session_id: Some(session_id.clone()),
        task_id: None,
        fencing_epoch: None,
        owner_ids: vec!["a".into(), "b".into()],
        error: None,
    };
    let p2 = ResearchCoordinationAudit {
        format_version: 1,
        kind: ResearchCoordinationAuditKind::LeaseGranted,
        authority_id: authority_id.clone(),
        coordinator_generation: 1,
        wave_id: Some(wave_id),
        worker_id: None,
        session_id: Some(session_id),
        task_id: Some(task_id),
        fencing_epoch: Some(1),
        owner_ids: vec!["a".into()],
        error: None,
    };

    for payload in [&p0, &p1, &p2] {
        engine
            .append(
                &AuditEventKind::ResearchCoordination,
                "distributed-coordinator",
                &encode_payload(payload),
            )
            .expect("append coordination audit");
    }
    // Non-coordination event interleaved in the chain is ignored when schema differs.
    engine
        .append(
            &AuditEventKind::ParamChange,
            "lab",
            &AuditPayload::Other("unrelated".into()),
        )
        .expect("append unrelated");

    let events = engine.query(&AuditQuery::default()).events;
    let replayed = replay_research_coordination(&events).expect("replay valid chain");
    assert_eq!(replayed, vec![p0.clone(), p1.clone(), p2.clone()]);

    // Broken prev linkage (missing event) fails closed.
    let mut missing = events.clone();
    missing.remove(1);
    assert_eq!(
        replay_research_coordination(&missing),
        Err(AuditError::ValidationFailed)
    );

    // Non-canonical JSON formatting fails closed.
    let mut non_canonical = events.clone();
    if let AuditPayload::Structured { payload_json, .. } = &mut non_canonical[0].payload {
        *payload_json = payload_json.replacen(':', ": ", 1);
    }
    assert_eq!(
        replay_research_coordination(&non_canonical),
        Err(AuditError::ValidationFailed)
    );

    // Mismatched schema under ResearchCoordination kind fails closed.
    let mut bad_schema = events.clone();
    if let AuditPayload::Structured { schema, .. } = &mut bad_schema[0].payload {
        *schema = "alfars.other.v1".into();
    }
    assert_eq!(
        replay_research_coordination(&bad_schema),
        Err(AuditError::ValidationFailed)
    );

    // Matching coordination schema under non-ResearchCoordination kind fails closed.
    let mut bad_kind = events.clone();
    bad_kind[0].kind = AuditEventKind::ParamChange;
    assert_eq!(
        replay_research_coordination(&bad_kind),
        Err(AuditError::ValidationFailed)
    );
}
