//! External public API contract tests for `alfars-distributed` (ADR-021 Stage 1b).
//!
//! Exercises strictly the crate-root public surface with synthetic offline fixtures
//! (zero external market data dependencies).

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration as StdDuration, Instant};

use alfars_audit::{
    AuditEngine, AuditError, AuditEventKind, AuditPayload, AuditQuery, SignerHandle,
};
use alfars_contracts::domain_ids::distributed::{
    DistributedResearchErrorCode, MiningWaveId, ResearchCoordinatorAuthorityId, ResearchTaskId,
    ResearchWorkerSessionId,
};
use alfars_contracts::domain_ids::expr::FactorResearchScopeId;
use alfars_core::codec::canonical_json::{Sha256Sink, canonical_json_to_vec_bounded};
use alfars_core::ids::{Sha256Hex, StorageHandle};
use alfars_core::time::{Date, DateRange, FrozenClock, Timestamp, TradingDate};
use alfars_data::legacy::research::MiningDataSnapshotId;
use alfars_distributed::coordination_audit::{
    RESEARCH_COORDINATION_AUDIT_SCHEMA, ResearchCoordinationAudit, ResearchCoordinationAuditKind,
    replay_research_coordination,
};
use alfars_distributed::{
    CoordinatorServerHandle, DistributedTaskLimits, MiningWaveSpec, MiningWaveState,
    ResearchWorkerArchitecture, ResearchWorkerCapability, ResearchWorkerCompute,
    ResearchWorkerOperatingSystem, ResearchWorkerState, open_distributed_coordinator_from_toml,
    run_research_coordinator_until,
};
use alfars_lab::legacy::factor_warehouse::FactorResearchProfile;
use alfars_lab::legacy::task_graph::records::{ChronologicalFold, FactorDateRange};
use alfars_lab::{AlfarsLab, LabError};
use alfars_mine::{MineRunRequest, MineRunSourceDecl};
use alfars_persistence::PersistenceStore;
use alfars_warehouse::FalseDiscoveryRateMethod;

fn assert_code(error: LabError, expected: DistributedResearchErrorCode) {
    assert!(
        matches!(
            error,
            LabError::DistributedResearch { code, .. } if code == expected
        ),
        "expected {expected:?}, got {error:?}"
    );
}

fn valid_limits() -> DistributedTaskLimits {
    DistributedTaskLimits::new(
        64,
        1024 * 1024,
        16 * 1024 * 1024,
        8,
        4,
        8,
        16,
        64,
        1024 * 1024,
        1024 * 1024,
        1024 * 1024,
        2 * 1024 * 1024,
        4,
        2,
        8 * 1024 * 1024,
    )
    .expect("valid closed task limits")
}

fn synthetic_profile() -> FactorResearchProfile {
    let fold = |train_start, train_end, validation_start, validation_end| ChronologicalFold {
        train: FactorDateRange {
            start: TradingDate::from_days(train_start),
            end: TradingDate::from_days(train_end),
        },
        validation: FactorDateRange {
            start: TradingDate::from_days(validation_start),
            end: TradingDate::from_days(validation_end),
        },
    };
    let mut profile = FactorResearchProfile {
        family_alias: "distributed-contract-family".into(),
        family_description: "Synthetic offline public API contract fixture".into(),
        market: "CN".into(),
        universe: "cap_top(64)".into(),
        fdr_method: FalseDiscoveryRateMethod::BenjaminiHochberg,
        fdr_alpha: 0.05,
        minimum_effect: 0.01,
        desired_power: 0.8,
        actor: "contract-test".into(),
        window: DateRange::new(Date::from_days(1), Date::from_days(40)).expect("window"),
        folds: vec![fold(1, 10, 11, 15), fold(16, 25, 26, 30)],
        final_holdout: DateRange::new(Date::from_days(31), Date::from_days(40)).expect("holdout"),
        bins: 5,
        booksize: 1_000_000.0,
        capacity_booksize: 1_000_000.0,
        participation_cap: 0.05,
        max_task_allocation_bytes: 64 * 1024 * 1024,
        deterministic_fingerprint: String::new(),
    };
    let encoded = serde_json::to_vec(&profile).expect("encode profile");
    let mut sink = Sha256Sink::new();
    sink.write_all(b"alfars.factor-research-profile\0")
        .and_then(|()| sink.write_all(&(encoded.len() as u64).to_be_bytes()))
        .and_then(|()| sink.write_all(&encoded))
        .expect("hash profile");
    profile.deterministic_fingerprint = Sha256Hex::<()>::from_bytes(sink.finish().1).into_inner();
    profile.validate().expect("valid synthetic profile");
    profile
}

fn synthetic_requests(profile: &FactorResearchProfile) -> Vec<MineRunRequest> {
    profile
        .folds
        .iter()
        .map(|fold| MineRunRequest {
            objective: "rank_ic".into(),
            universe: vec![1, 2, 3],
            operators: vec!["add".into(), "sub".into()],
            fields: vec!["close".into(), "volume".into()],
            train: DateRange::new(
                Date::try_from(fold.train.start).expect("date"),
                Date::try_from(fold.train.end).expect("date"),
            )
            .expect("train range"),
            validation: DateRange::new(
                Date::try_from(fold.validation.start).expect("date"),
                Date::try_from(fold.validation.end).expect("date"),
            )
            .expect("val range"),
            test: None,
            budget: 16,
            max_task_allocation_bytes: 1024 * 1024,
            source: MineRunSourceDecl::Gp,
        })
        .collect()
}

fn toml_path(path: &std::path::Path) -> String {
    path.display().to_string().replace('\\', "\\\\")
}

#[test]
fn open_distributed_coordinator_from_toml_and_bounded_reads() {
    let dir = tempfile::tempdir().expect("tempdir");

    // 1. Valid version = 1 config without [distributed_research] returns Ok(None).
    let minimal = dir.path().join("minimal.toml");
    std::fs::write(&minimal, "version = 1\n[env]\n[data]\n").expect("write minimal");
    assert!(
        open_distributed_coordinator_from_toml(&minimal)
            .expect("minimal config")
            .is_none()
    );

    // 2. Unsupported version = 2 fails closed with UnsupportedVersion.
    let bad_ver = dir.path().join("bad_ver.toml");
    std::fs::write(&bad_ver, "version = 2\n[env]\n[data]\n").expect("write bad_ver");
    assert_code(
        open_distributed_coordinator_from_toml(&bad_ver)
            .err()
            .expect("bad version"),
        DistributedResearchErrorCode::UnsupportedVersion,
    );

    // 3. Valid loopback [distributed_research] advances past config validation (failing on
    // incomplete [data]/[factor_warehouse] on Linux or UnsupportedCapability on non-Linux);
    // non-loopback & duplicate credentials fail closed at config validation.
    let journal = dir.path().join("journal");
    let transfer = dir.path().join("transfer");
    let make_cfg = |listen: &str, roster: &str| {
        format!(
            r#"version = 1
[env]
[data]
[distributed_research]
format_version = 1
listen = "{listen}"
journal_schema = "distributed-research-v1"
journal_root = "{journal}"
journal_max_key_bytes = 256
journal_max_record_bytes = 1048576
journal_max_records = 128
journal_max_state_bytes = 8388608
journal_max_stale_tmp_entries = 16
journal_max_task_allocation_bytes = 16777216
transfer_root = "{transfer}"
transfer_max_blob_bytes = 1048576
transfer_max_total_bytes = 8388608
transfer_max_blob_count = 128
transfer_buffer_bytes = 4096
transfer_max_task_allocation_bytes = 16777216
code_git_hash = "{git}"
cargo_lock_sha256 = "{lock}"
rustc_semver = "rustc 1.97.0"
feature_fingerprint = "{feat}"
credential_roster = [
{roster}
]
allowed_binaries = [
  {{ operating_system = "linux", architecture = "x86_64", pointer_width = 64, compute = "cpu", binary_sha256 = "{bin}" }},
]
"#,
            journal = toml_path(&journal),
            transfer = toml_path(&transfer),
            git = "a".repeat(40),
            lock = "b".repeat(64),
            feat = "d".repeat(64),
            bin = "e".repeat(64),
        )
    };

    let valid_path = dir.path().join("valid.toml");
    let single_roster = format!(
        r#"  {{ node_name = "worker-a", credential_sha256 = "{}" }},"#,
        "c".repeat(64)
    );
    std::fs::write(&valid_path, make_cfg("127.0.0.1:0", &single_roster)).expect("write valid");
    let err = open_distributed_coordinator_from_toml(&valid_path)
        .err()
        .expect("missing [data]/[factor_warehouse] details must fail closed");
    #[cfg(target_os = "linux")]
    assert_code(err, DistributedResearchErrorCode::InvalidRequest);
    #[cfg(not(target_os = "linux"))]
    assert_code(err, DistributedResearchErrorCode::UnsupportedCapability);

    let non_loopback = dir.path().join("non_loopback.toml");
    std::fs::write(&non_loopback, make_cfg("0.0.0.0:8080", &single_roster))
        .expect("write non-loopback");
    assert_code(
        open_distributed_coordinator_from_toml(&non_loopback)
            .err()
            .expect("non-loopback rejected"),
        DistributedResearchErrorCode::InvalidRequest,
    );

    let dup_cred = dir.path().join("dup_cred.toml");
    let dup_roster = format!(
        r#"  {{ node_name = "worker-a", credential_sha256 = "{h}" }},
  {{ node_name = "worker-b", credential_sha256 = "{h}" }},"#,
        h = "c".repeat(64)
    );
    std::fs::write(&dup_cred, make_cfg("127.0.0.1:0", &dup_roster)).expect("write dup_cred");
    assert_code(
        open_distributed_coordinator_from_toml(&dup_cred)
            .err()
            .expect("duplicate digest rejected"),
        DistributedResearchErrorCode::InvalidRequest,
    );

    // 4. Oversize config (> 1 MiB) fails closed with ResourceLimit before TOML parse.
    let huge = dir.path().join("huge.toml");
    std::fs::write(&huge, vec![b' '; 1_048_577]).expect("write huge");
    assert_code(
        open_distributed_coordinator_from_toml(&huge)
            .err()
            .expect("oversize rejected"),
        DistributedResearchErrorCode::ResourceLimit,
    );

    // 5. Symlink config rejected on Unix (O_NOFOLLOW).
    #[cfg(unix)]
    {
        let link = dir.path().join("link.toml");
        std::os::unix::fs::symlink(&valid_path, &link).expect("symlink");
        assert_code(
            open_distributed_coordinator_from_toml(&link)
                .err()
                .expect("symlink rejected"),
            DistributedResearchErrorCode::InvalidRequest,
        );
    }
}

#[test]
fn distributed_task_limits_boundary_matrix() {
    let base = valid_limits();
    base.validate().expect("base limits valid");

    let cases: &[fn(&mut DistributedTaskLimits)] = &[
        |l| l.max_manifest_members = 0,
        |l| l.max_manifest_members = 1_000_001,
        |l| l.max_workers = 0,
        |l| l.max_workers = 1_025,
        |l| l.max_json_depth = 0,
        |l| l.max_json_depth = 129,
        |l| l.max_manifest_bytes = l.max_snapshot_bytes + 1,
        |l| l.max_task_bytes = l.max_transfer_blob_bytes + 1,
        |l| l.max_checkpoint_bytes = l.max_transfer_blob_bytes + 1,
        |l| l.max_result_bytes = l.max_transfer_blob_bytes + 1,
        |l| l.max_lease_batch = l.max_wave_tasks + 1,
        |l| l.max_concurrent_tasks_per_worker = l.max_wave_tasks + 1,
        |l| l.max_task_allocation_bytes = 0,
    ];
    for (idx, mutate) in cases.iter().enumerate() {
        let mut candidate = base.clone();
        mutate(&mut candidate);
        assert_code(
            candidate
                .validate()
                .expect_err(&format!("case {idx} must fail")),
            DistributedResearchErrorCode::ResourceLimit,
        );
    }
}

#[test]
fn mining_wave_spec_validation_and_deterministic_identity() {
    let profile = synthetic_profile();
    let requests = synthetic_requests(&profile);
    let scope_id = FactorResearchScopeId::parse("1".repeat(64)).expect("scope");
    let snap_id = MiningDataSnapshotId::parse("2".repeat(64)).expect("snap");
    let limits = valid_limits();

    let spec_a = MiningWaveSpec::new(
        "synthetic-ns".into(),
        profile.clone(),
        scope_id.clone(),
        snap_id.clone(),
        requests.clone(),
        limits.clone(),
    )
    .expect("valid spec");
    let spec_b = MiningWaveSpec::new(
        "synthetic-ns".into(),
        profile.clone(),
        scope_id.clone(),
        snap_id.clone(),
        requests.clone(),
        limits.clone(),
    )
    .expect("deterministic spec");
    assert_eq!(spec_a.spec_id, spec_b.spec_id);

    // Empty namespace rejected.
    assert_code(
        MiningWaveSpec::new(
            "   ".into(),
            profile.clone(),
            scope_id.clone(),
            snap_id.clone(),
            requests.clone(),
            limits.clone(),
        )
        .expect_err("empty namespace"),
        DistributedResearchErrorCode::InvalidRequest,
    );

    // Non-None test range on discovery request rejected (holdout isolation).
    let mut with_test = requests.clone();
    with_test[0].test = Some(profile.final_holdout);
    assert_code(
        MiningWaveSpec::new(
            "synthetic-ns".into(),
            profile.clone(),
            scope_id.clone(),
            snap_id.clone(),
            with_test,
            limits.clone(),
        )
        .expect_err("discovery test range rejected"),
        DistributedResearchErrorCode::InvalidRequest,
    );

    // Mismatched fold count rejected.
    let mut short = requests.clone();
    short.pop();
    assert_code(
        MiningWaveSpec::new(
            "synthetic-ns".into(),
            profile.clone(),
            scope_id.clone(),
            snap_id.clone(),
            short,
            limits.clone(),
        )
        .expect_err("fold count mismatch"),
        DistributedResearchErrorCode::InvalidRequest,
    );

    // Mixed universe across folds rejected.
    let mut mixed = requests.clone();
    mixed[1].universe.push(99);
    assert_code(
        MiningWaveSpec::new(
            "synthetic-ns".into(),
            profile.clone(),
            scope_id,
            snap_id,
            mixed,
            limits.clone(),
        )
        .expect_err("mixed universe"),
        DistributedResearchErrorCode::InvalidRequest,
    );

    let spec_raw = MiningWaveSpec::from_raw_ids(
        "synthetic-ns".into(),
        profile.clone(),
        "1".repeat(64),
        "2".repeat(64),
        requests.clone(),
        limits.clone(),
    )
    .expect("from_raw_ids valid spec");
    assert_eq!(spec_a.spec_id, spec_raw.spec_id);

    // Invalid raw research_scope_id and data_snapshot_id fail closed with InvalidRequest.
    assert_code(
        MiningWaveSpec::from_raw_ids(
            "synthetic-ns".into(),
            profile.clone(),
            "UPPERCASE_INVALID",
            "2".repeat(64),
            requests.clone(),
            limits.clone(),
        )
        .expect_err("invalid raw scope rejected"),
        DistributedResearchErrorCode::InvalidRequest,
    );
    assert_code(
        MiningWaveSpec::from_raw_ids(
            "synthetic-ns".into(),
            profile.clone(),
            "1".repeat(64),
            "short_snapshot",
            requests.clone(),
            limits.clone(),
        )
        .expect_err("invalid raw snapshot rejected"),
        DistributedResearchErrorCode::InvalidRequest,
    );

    // Tampered spec_id fails validate().
    let mut tampered = spec_a;
    tampered.spec_id = alfars_distributed::MiningWaveSpecId::from_digest([0xff; 32]);
    assert_code(
        tampered.validate().expect_err("tampered spec_id"),
        DistributedResearchErrorCode::InvalidRequest,
    );
}

#[test]
fn exhaustive_enum_as_str_matches_serde_json_wire_values() {
    fn assert_wire<
        T: serde::Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
    >(
        value: T,
        as_str: &str,
    ) {
        let encoded = serde_json::to_string(&value).expect("serialize enum");
        assert_eq!(encoded, format!("\"{as_str}\""));
        let decoded: T = serde_json::from_str(&encoded).expect("deserialize enum");
        assert_eq!(decoded, value);
    }

    for code in [
        DistributedResearchErrorCode::InvalidRequest,
        DistributedResearchErrorCode::UnsupportedVersion,
        DistributedResearchErrorCode::UnsupportedCapability,
        DistributedResearchErrorCode::AuthenticationFailed,
        DistributedResearchErrorCode::ScopeMismatch,
        DistributedResearchErrorCode::NotFound,
        DistributedResearchErrorCode::Integrity,
        DistributedResearchErrorCode::ResourceLimit,
        DistributedResearchErrorCode::AuthorityBusy,
        DistributedResearchErrorCode::AuthorityBindingMismatch,
        DistributedResearchErrorCode::CoordinatorUnavailable,
        DistributedResearchErrorCode::LeaseExpired,
        DistributedResearchErrorCode::StaleSession,
        DistributedResearchErrorCode::StaleGeneration,
        DistributedResearchErrorCode::StaleFence,
        DistributedResearchErrorCode::InvalidResult,
        DistributedResearchErrorCode::NondeterministicResult,
        DistributedResearchErrorCode::Conflict,
        DistributedResearchErrorCode::Internal,
    ] {
        assert_wire(code, code.as_str());
    }
    assert_eq!(
        DistributedResearchErrorCode::NondeterministicResult.as_str(),
        "nondeterministic_result"
    );
    assert_eq!(
        DistributedResearchErrorCode::AuthorityBusy.as_str(),
        "authority_busy"
    );

    for state in [
        MiningWaveState::Draft,
        MiningWaveState::Discovering,
        MiningWaveState::DiscoveryClosed,
        MiningWaveState::Admitting,
        MiningWaveState::Published,
        MiningWaveState::Aborted,
    ] {
        assert_wire(state, state.as_str());
    }

    for state in [
        ResearchWorkerState::Active,
        ResearchWorkerState::Draining,
        ResearchWorkerState::Offline,
    ] {
        assert_wire(state, state.as_str());
    }

    for os in [
        ResearchWorkerOperatingSystem::Linux,
        ResearchWorkerOperatingSystem::Windows,
    ] {
        assert_wire(os, os.as_str());
    }

    assert_wire(
        ResearchWorkerArchitecture::X86_64,
        ResearchWorkerArchitecture::X86_64.as_str(),
    );
    assert_wire(
        ResearchWorkerCompute::Cpu,
        ResearchWorkerCompute::Cpu.as_str(),
    );
    assert_wire(
        ResearchWorkerCapability::CpuMineDataCacheV1,
        ResearchWorkerCapability::CpuMineDataCacheV1.as_str(),
    );
}

#[test]
fn coordination_audit_replay_enforces_monotonicity_authority_and_uniqueness() {
    fn encode(payload: &ResearchCoordinationAudit) -> AuditPayload {
        let bytes = canonical_json_to_vec_bounded(payload, 1024 * 1024).expect("encode");
        AuditPayload::Structured {
            schema: RESEARCH_COORDINATION_AUDIT_SCHEMA.to_string(),
            payload_json: String::from_utf8(bytes).expect("utf8"),
        }
    }

    let auth_a = ResearchCoordinatorAuthorityId::parse("1".repeat(64)).expect("auth_a");
    let auth_b = ResearchCoordinatorAuthorityId::parse("2".repeat(64)).expect("auth_b");
    let wave = MiningWaveId::parse("3".repeat(64)).expect("wave");
    let session = ResearchWorkerSessionId::parse("4".repeat(64)).expect("session");
    let task = ResearchTaskId::parse("5".repeat(64)).expect("task");

    let build_chain = |records: &[ResearchCoordinationAudit]| {
        let mut engine = AuditEngine::new(
            &FrozenClock::new(Timestamp(10)),
            SignerHandle::new(),
            StorageHandle(1),
        );
        for rec in records {
            engine
                .append(
                    &AuditEventKind::ResearchCoordination,
                    "distributed-coordinator",
                    &encode(rec),
                )
                .expect("append");
        }
        engine.query(&AuditQuery::default()).events
    };

    let lease_grant = ResearchCoordinationAudit {
        format_version: 1,
        kind: ResearchCoordinationAuditKind::LeaseGranted,
        authority_id: auth_a.clone(),
        coordinator_generation: 2,
        wave_id: Some(wave.clone()),
        worker_id: None,
        session_id: Some(session.clone()),
        task_id: Some(task.clone()),
        fencing_epoch: Some(1),
        owner_ids: vec!["alpha".into(), "beta".into()],
        error: None,
    };
    let renew = ResearchCoordinationAudit {
        kind: ResearchCoordinationAuditKind::LeaseRenewed,
        ..lease_grant.clone()
    };

    // Valid chain: repeatable LeaseRenewed succeeds twice.
    let valid_events = build_chain(&[lease_grant.clone(), renew.clone(), renew]);
    assert_eq!(
        replay_research_coordination(&valid_events)
            .expect("valid replay")
            .len(),
        3
    );

    // Duplicate unique LeaseGranted rejected.
    let dup_grant = build_chain(&[lease_grant.clone(), lease_grant.clone()]);
    assert_eq!(
        replay_research_coordination(&dup_grant),
        Err(AuditError::ValidationFailed)
    );

    // Generation regression (2 -> 1) rejected.
    let regressed = ResearchCoordinationAudit {
        kind: ResearchCoordinationAuditKind::WaveTransition,
        coordinator_generation: 1,
        wave_id: Some(wave),
        worker_id: None,
        session_id: None,
        task_id: None,
        fencing_epoch: None,
        ..lease_grant.clone()
    };
    assert_eq!(
        replay_research_coordination(&build_chain(&[lease_grant.clone(), regressed])),
        Err(AuditError::ValidationFailed)
    );

    // Multi-authority switch rejected.
    let other_auth = ResearchCoordinationAudit {
        authority_id: auth_b,
        kind: ResearchCoordinationAuditKind::LeaseRenewed,
        ..lease_grant.clone()
    };
    assert_eq!(
        replay_research_coordination(&build_chain(&[lease_grant.clone(), other_auth])),
        Err(AuditError::ValidationFailed)
    );

    // Unsorted owner_ids rejected.
    let unsorted = ResearchCoordinationAudit {
        owner_ids: vec!["zeta".into(), "alpha".into()],
        ..lease_grant
    };
    assert_eq!(
        replay_research_coordination(&build_chain(&[unsorted])),
        Err(AuditError::ValidationFailed)
    );
}

#[test]
fn coordinator_server_handle_security_stop_and_drop_teardown_contract() {
    fn dummy_lab() -> AlfarsLab {
        let clock = FrozenClock::new(Timestamp::from_micros(1));
        let audit = AuditEngine::new(&clock, SignerHandle::new(), StorageHandle::new(1));
        AlfarsLab::new(
            Box::new(clock),
            PersistenceStore::new(StorageHandle::new(1), "contract-http".into()),
            audit,
        )
    }

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local_addr");
    let stop = Arc::new(AtomicBool::new(false));
    let handle = CoordinatorServerHandle::spawn(
        Arc::new(Mutex::new(dummy_lab())),
        Arc::new(Mutex::new(None)),
        listener,
        Arc::clone(&stop),
    )
    .expect("spawn coordinator server handle");
    assert_eq!(handle.endpoint(), addr.to_string());

    // Unknown POST route rejected 404 before reading 16 MiB body.
    let token = "A".repeat(43);
    {
        let mut client = TcpStream::connect(addr).expect("connect");
        client
            .set_read_timeout(Some(StdDuration::from_secs(2)))
            .expect("timeout");
        let req = format!(
            "POST /v1/nonexistent HTTP/1.1\r\nAuthorization: Bearer {token}\r\nContent-Length: 16777216\r\nContent-Type: application/json\r\nHost: {addr}\r\n\r\n"
        );
        client.write_all(req.as_bytes()).expect("write");
        let mut resp = String::new();
        client.read_to_string(&mut resp).expect("read");
        assert!(resp.starts_with("HTTP/1.1 404 Not Found\r\n"), "{resp}");
        assert!(resp.contains("Connection: close\r\n"), "{resp}");
    }

    // Control byte in Bearer rejected 401.
    {
        let mut client = TcpStream::connect(addr).expect("connect");
        client
            .set_read_timeout(Some(StdDuration::from_secs(2)))
            .expect("timeout");
        let mut req = format!(
            "POST /v1/tasks/lease HTTP/1.1\r\nAuthorization: Bearer {}",
            "A".repeat(42)
        )
        .into_bytes();
        req.push(0x7f);
        req.extend_from_slice(
            format!("\r\nContent-Length: 2\r\nContent-Type: application/json\r\nHost: {addr}\r\n\r\n{{}}")
                .as_bytes(),
        );
        client.write_all(&req).expect("write");
        let mut resp = String::new();
        client.read_to_string(&mut resp).expect("read");
        assert!(resp.starts_with("HTTP/1.1 401 Unauthorized\r\n"), "{resp}");
        assert!(resp.contains("Connection: close\r\n"), "{resp}");
    }

    // stop_and_join cleanly signals stop, terminates accept loop, and joins handler pool.
    let t0 = Instant::now();
    handle.stop_and_join().expect("clean stop_and_join");
    assert!(stop.load(Ordering::Acquire));
    assert!(t0.elapsed() < StdDuration::from_secs(2));
    assert!(TcpStream::connect(addr).is_err());

    // Dropping CoordinatorServerHandle without calling stop_and_join must also stop & join cleanly.
    let listener2 = TcpListener::bind("127.0.0.1:0").expect("bind loopback 2");
    let addr2 = listener2.local_addr().expect("local_addr 2");
    let stop2 = Arc::new(AtomicBool::new(false));
    {
        let handle2 = CoordinatorServerHandle::spawn(
            Arc::new(Mutex::new(dummy_lab())),
            Arc::new(Mutex::new(None)),
            listener2,
            Arc::clone(&stop2),
        )
        .expect("spawn coordinator server handle 2");
        assert_eq!(handle2.endpoint(), addr2.to_string());
        let mut client = TcpStream::connect(addr2).expect("connect 2");
        client
            .set_read_timeout(Some(StdDuration::from_secs(2)))
            .expect("timeout 2");
        let req = format!(
            "POST /v1/nonexistent HTTP/1.1\r\nAuthorization: Bearer {token}\r\nContent-Length: 0\r\nContent-Type: application/json\r\nHost: {addr2}\r\n\r\n"
        );
        client.write_all(req.as_bytes()).expect("write 2");
        let mut resp = String::new();
        client.read_to_string(&mut resp).expect("read 2");
        assert!(resp.starts_with("HTTP/1.1 404 Not Found\r\n"), "{resp}");
        assert!(!stop2.load(Ordering::Acquire));
        // Drop handle2 at end of scope without calling stop_and_join().
    }
    assert!(stop2.load(Ordering::Acquire));
    assert!(TcpStream::connect(addr2).is_err());

    // run_research_coordinator_until rejects missing config cleanly.
    let dir = tempfile::tempdir().expect("tempdir");
    let missing = dir.path().join("missing.toml");
    let err = run_research_coordinator_until(&missing, Arc::new(AtomicBool::new(false)))
        .expect_err("missing config rejected");
    #[cfg(target_os = "linux")]
    assert_code(err, DistributedResearchErrorCode::InvalidRequest);
    #[cfg(not(target_os = "linux"))]
    assert_code(err, DistributedResearchErrorCode::UnsupportedCapability);
}
