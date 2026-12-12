//! Authentic Linux-authority/Windows-worker Golden-4 evidence verifier.
//!
//! The checked-in JSON contains control/timing evidence and immutable owner
//! fingerprints only. It never contains or substitutes market observations.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read, Seek, Write};
use std::path::PathBuf;
#[cfg(target_os = "linux")]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(target_os = "linux")]
use std::sync::{Arc, Mutex};

#[cfg(all(test, target_os = "linux"))]
use rand::{RngCore, rngs::OsRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::golden4_worker::{Golden4HostAttestation, probe_host_attestation};
use super::research::execute_cached_research_task;
#[cfg(target_os = "linux")]
use super::{
    DistributedLab, DistributedResearchCoordinator, load_distributed_research_config,
    serve_research_listener,
};
use super::{
    DistributedTaskLimits, MiningWave, MiningWaveSpec, ResearchTaskInputKind,
    ResearchTaskInputOwner, ResearchTaskKind, ResearchTaskLease, ResearchTaskState,
    ResearchWorkerBuild, ResearchWorkerCapability, ResearchWorkerId, ResearchWorkerOperatingSystem,
    ResearchWorkerPlatform, ResearchWorkerState,
};
#[cfg(target_os = "linux")]
use alfars_audit::{AuditEngine, SignerHandle};
#[cfg(target_os = "linux")]
use alfars_core::ids::StorageHandle;
#[cfg(target_os = "linux")]
use alfars_core::time::{Clock, SystemClock, Timestamp};
#[cfg(target_os = "linux")]
use alfars_lab::AlfarsLab;
use alfars_lab::legacy::factor_warehouse::FactorResearchProfile;
#[cfg(target_os = "linux")]
use alfars_lab::legacy::factor_warehouse::{LegacyLabWarehouseExt, load_factor_warehouse_config};
use alfars_persistence::legacy::research_transfer::{
    ResearchTransferBlobDescriptor, ResearchTransferMediaType, ResearchTransferStore,
};

const FORMAT_VERSION: u16 = 1;
const REPLICATION_COUNT: usize = 32;
const TRIAL_COUNT: usize = 7;
const MAX_OVERHEAD_RATIO: f64 = 0.05;
const MAX_CONTROL_BYTES: u64 = 67_108_864;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4ParityEvidence {
    task_fingerprint: String,
    serial_owner_id: String,
    serial_owner_sha256: String,
    linux_owner_id: String,
    linux_owner_sha256: String,
    windows_owner_id: String,
    windows_owner_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4NodeEvidence {
    worker_id: String,
    node_name: String,
    operating_system: String,
    architecture: String,
    pointer_width: u8,
    compute: String,
    code_git_hash: String,
    cargo_lock_sha256: String,
    rustc_semver: String,
    feature_fingerprint: String,
    binary_sha256: String,
    concurrency: usize,
    host: Golden4HostAttestation,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4WorkloadEvidence {
    ordinal: u32,
    workload_fingerprint: String,
    owner: Golden4WorkloadOwner,
    deterministic_seed: u64,
    assigned_worker_id: String,
    semantic_owner_id: String,
    semantic_owner_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4WorkloadOwner {
    kind: ResearchTaskKind,
    data_snapshot_id: alfars_data::legacy::research::MiningDataSnapshotId,
    data_manifest: ResearchTransferBlobDescriptor,
    permitted_date_images: Vec<alfars_data::legacy::research::MiningDateImage>,
    input_owners: Vec<ResearchTaskInputOwner>,
    payload: ResearchTransferBlobDescriptor,
    required_capability: ResearchWorkerCapability,
    deterministic_seed: u64,
    limits: DistributedTaskLimits,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4NodeTiming {
    worker_id: String,
    duration_micros: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4ResultReceiptEvidence {
    ordinal: u32,
    wave_id: String,
    wave_sequence: u64,
    task_id: String,
    task_fingerprint: String,
    worker_id: String,
    worker_session_id: String,
    coordinator_generation: u64,
    fencing_epoch: u64,
    checkpoint_id: String,
    checkpoint_sequence: u64,
    checkpoint_payload: ResearchTransferBlobDescriptor,
    checkpoint_committed_at_micros: u64,
    receipt_id: String,
    receipt_committed_at_micros: u64,
    semantic_owner_id: String,
    semantic_owner_sha256: String,
    result_payload: ResearchTransferBlobDescriptor,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4PairEvidence {
    ordinal: u32,
    execution_order: String,
    pre_lease_graph_fingerprint: String,
    request: Golden4BatchRequest,
    request_sha256: String,
    preflight: Golden4BatchPreflight,
    preflight_sha256: String,
    offline_node_timings: Vec<Golden4NodeTiming>,
    offline_makespan_micros: u64,
    first_lease_tick_micros: u64,
    final_receipt_tick_micros: u64,
    distributed_makespan_micros: u64,
    overhead_ratio: f64,
    receipts: Vec<Golden4ResultReceiptEvidence>,
    retries: u32,
    timeouts: u32,
    cache_misses: u32,
    mismatches: u32,
    phases: Vec<Golden4PhaseEvidence>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4PhaseEvidence {
    worker_id: String,
    ready: Golden4NodeReady,
    ready_sha256: String,
    preflight_ready: Golden4PreflightReady,
    preflight_ready_sha256: String,
    distributed_release: Option<Golden4DistributedRelease>,
    distributed_release_sha256: Option<String>,
    distributed_ready: Option<Golden4DistributedReady>,
    distributed_ready_sha256: Option<String>,
    release: Golden4NodeRelease,
    release_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4ColdTransferEvidence {
    worker_id: String,
    bytes: u64,
    duration_micros: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4DrainEvidence {
    worker_id: String,
    session_id: String,
    state: String,
    active_task_count: usize,
    released_task_count: usize,
    process_exit_code: i32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4PilotEvidence {
    format_version: u16,
    captured_at_utc: String,
    capture_commit: String,
    run_challenge: String,
    snapshot_id: String,
    snapshot_manifest_sha256: String,
    snapshot_member_sha256: Vec<String>,
    mine_request_fingerprint: String,
    mine_request_bytes: Vec<u8>,
    profile_fingerprint: String,
    profile_bytes: Vec<u8>,
    wave_spec_fingerprint: String,
    wave_spec_bytes: Vec<u8>,
    replication_count: usize,
    parity: Golden4ParityEvidence,
    authority_placement: Golden4AuthorityPlacementEvidence,
    nodes: Vec<Golden4NodeEvidence>,
    workloads: Vec<Golden4WorkloadEvidence>,
    untimed_warmup: Golden4PairEvidence,
    trials: Vec<Golden4PairEvidence>,
    cold_transfer: Vec<Golden4ColdTransferEvidence>,
    cold_operational_graph_fingerprint: String,
    cold_receipts: Vec<Golden4ResultReceiptEvidence>,
    median_overhead_ratio: f64,
    factor_attempt_count_before: u64,
    factor_attempt_count_after: u64,
    drain: Vec<Golden4DrainEvidence>,
    corpus_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4NodeBatchPlan {
    ordinal: u32,
    leases: Vec<Golden4OfflineLeasePlan>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4OfflineLeasePlan {
    benchmark_ordinal: u32,
    lease: ResearchTaskLease,
    payload_bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4NodePlan {
    format_version: u16,
    capture_commit: String,
    run_challenge: String,
    worker_id: String,
    session_id: String,
    coordinator_generation: u64,
    node_name: String,
    build: ResearchWorkerBuild,
    platform: ResearchWorkerPlatform,
    concurrency: usize,
    parity_lease: ResearchTaskLease,
    parity_payload_bytes: Vec<u8>,
    batches: Vec<Golden4NodeBatchPlan>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4OfflineResult {
    ordinal: u32,
    semantic_owner_id: String,
    semantic_owner_sha256: String,
    result_payload: ResearchTransferBlobDescriptor,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4OfflineBatchEvidence {
    ordinal: u32,
    duration_micros: u64,
    results: Vec<Golden4OfflineResult>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4NodeCapture {
    format_version: u16,
    capture_commit: String,
    ready_sha256: String,
    release_sha256: String,
    ready: Golden4NodeReady,
    preflight_ready_sha256: String,
    preflight_ready: Golden4PreflightReady,
    distributed_release_sha256: Option<String>,
    distributed_release: Option<Golden4DistributedRelease>,
    distributed_ready_sha256: Option<String>,
    distributed_ready: Option<Golden4DistributedReady>,
    release: Golden4NodeRelease,
    offline_result_sha256: String,
    offline_result: Golden4OfflineNodeResult,
    finalize_sha256: String,
    finalize: Golden4BatchFinalize,
    final_attestation: Golden4HostAttestation,
    node: Golden4NodeEvidence,
    parity_owner_id: Option<String>,
    parity_owner_sha256: Option<String>,
    batches: Vec<Golden4OfflineBatchEvidence>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4NodeReady {
    format_version: u16,
    capture_commit: String,
    run_challenge: String,
    worker_id: String,
    session_id: String,
    plan_sha256: String,
    binary_sha256: String,
    ordinal: u32,
    execution_order: String,
    request_sha256: String,
    verified_cache_descriptors: usize,
    host_attestation: Golden4HostAttestation,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4NodeRelease {
    format_version: u16,
    capture_commit: String,
    run_challenge: String,
    worker_id: String,
    session_id: String,
    plan_sha256: String,
    ordinal: u32,
    execution_order: String,
    phase: String,
    preflight_sha256: String,
    frozen_timeout_micros: Option<u64>,
    distributed_receipt_roster_sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4BatchRequest {
    format_version: u16,
    capture_commit: String,
    run_challenge: String,
    ordinal: u32,
    execution_order: String,
    pre_lease_graph_fingerprint: String,
    operational_graph_fingerprint: String,
    cold_receipt_roster_sha256: String,
    predecessor_request_sha256: Option<String>,
    frozen_timeout_micros: Option<u64>,
    node_bindings: Vec<Golden4NodeBinding>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4NodeBinding {
    worker_id: String,
    session_id: String,
    coordinator_generation: u64,
    plan_sha256: String,
    binary_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4ReadyDigest {
    worker_id: String,
    ready_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4BatchPreflight {
    format_version: u16,
    capture_commit: String,
    run_challenge: String,
    ordinal: u32,
    execution_order: String,
    first_phase: String,
    request_sha256: String,
    ready_roster: Vec<Golden4ReadyDigest>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4PreflightReady {
    format_version: u16,
    capture_commit: String,
    run_challenge: String,
    worker_id: String,
    session_id: String,
    plan_sha256: String,
    ordinal: u32,
    request_sha256: String,
    preflight_sha256: String,
    host_attestation: Golden4HostAttestation,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4DistributedRelease {
    format_version: u16,
    capture_commit: String,
    run_challenge: String,
    worker_id: String,
    session_id: String,
    plan_sha256: String,
    ordinal: u32,
    phase: String,
    request_sha256: String,
    preflight_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4DistributedReady {
    format_version: u16,
    capture_commit: String,
    run_challenge: String,
    worker_id: String,
    session_id: String,
    plan_sha256: String,
    ordinal: u32,
    phase: String,
    request_sha256: String,
    preflight_sha256: String,
    distributed_release_sha256: String,
    host_attestation: Golden4HostAttestation,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4OfflineNodeResult {
    format_version: u16,
    capture_commit: String,
    run_challenge: String,
    worker_id: String,
    session_id: String,
    plan_sha256: String,
    ordinal: u32,
    request_sha256: String,
    preflight_sha256: String,
    release_sha256: String,
    duration_micros: u64,
    results: Vec<Golden4OfflineResult>,
    parity_owner_id: Option<String>,
    parity_owner_sha256: Option<String>,
    attestation_before_offline: Golden4HostAttestation,
    attestation_after_offline: Golden4HostAttestation,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4BatchFinalize {
    format_version: u16,
    capture_commit: String,
    run_challenge: String,
    worker_id: String,
    session_id: String,
    plan_sha256: String,
    ordinal: u32,
    request_sha256: String,
    preflight_sha256: String,
    release_sha256: String,
    offline_result_sha256: String,
    distributed_receipt_roster_sha256: String,
}

type Golden4AuthorityPlacementEvidence = Golden4HostAttestation;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4AuthorityBatchCapture {
    ordinal: u32,
    execution_order: String,
    pre_lease_graph_fingerprint: String,
    request: Golden4BatchRequest,
    request_sha256: String,
    preflight: Golden4BatchPreflight,
    preflight_sha256: String,
    first_lease_tick_micros: u64,
    final_receipt_tick_micros: u64,
    receipts: Vec<Golden4ResultReceiptEvidence>,
    retries: u32,
    timeouts: u32,
    cache_misses: u32,
    mismatches: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4ColdAuthorityCapture {
    format_version: u16,
    run_challenge: String,
    operational_graph_fingerprint: String,
    first_lease_tick_micros: u64,
    final_receipt_tick_micros: u64,
    receipts: Vec<Golden4ResultReceiptEvidence>,
    transfer: Vec<Golden4ColdTransferEvidence>,
    retries: u32,
    mismatches: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4AuthorityCapture {
    format_version: u16,
    captured_at_utc: String,
    capture_commit: String,
    run_challenge: String,
    snapshot_id: String,
    snapshot_manifest_sha256: String,
    snapshot_member_sha256: Vec<String>,
    mine_request_fingerprint: String,
    mine_request_bytes: Vec<u8>,
    profile_fingerprint: String,
    profile_bytes: Vec<u8>,
    wave_spec_fingerprint: String,
    wave_spec_bytes: Vec<u8>,
    replication_count: usize,
    parity_task_fingerprint: String,
    serial_owner_id: String,
    serial_owner_sha256: String,
    authority_placement: Golden4AuthorityPlacementEvidence,
    workloads: Vec<Golden4WorkloadEvidence>,
    untimed_warmup: Golden4AuthorityBatchCapture,
    trials: Vec<Golden4AuthorityBatchCapture>,
    cold_transfer: Vec<Golden4ColdTransferEvidence>,
    cold_operational_graph_fingerprint: String,
    cold_receipts: Vec<Golden4ResultReceiptEvidence>,
    factor_attempt_count_before: u64,
    factor_attempt_count_after: u64,
    drain: Vec<Golden4DrainEvidence>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4UniverseDeclaration {
    name: String,
    base_alias: String,
    excludes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4AuthorityEndpoint {
    format_version: u16,
    capture_commit: String,
    endpoint: String,
    compatibility_policy_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4ProcessExitEvidence {
    format_version: u16,
    capture_commit: String,
    worker_id: String,
    session_id: String,
    process_exit_code: i32,
}

#[cfg(target_os = "linux")]
struct Golden4PreparedBatch {
    waves: Vec<MiningWave>,
    envelopes: Vec<(u32, super::ResearchTaskEnvelope, ResearchWorkerId)>,
}

#[cfg(target_os = "linux")]
struct Golden4CompletedBatch {
    final_tick_micros: u64,
    receipts: Vec<Golden4ResultReceiptEvidence>,
    leases: Vec<(u32, ResearchTaskLease, ResearchWorkerId)>,
    retries: u32,
    mismatches: u32,
}

#[cfg(target_os = "linux")]
struct Golden4BatchHandshake {
    request: Golden4BatchRequest,
    request_sha256: String,
    preflight: Golden4BatchPreflight,
    preflight_sha256: String,
    ready_by_worker: BTreeMap<String, Golden4NodeReady>,
    preflight_ready_by_worker: BTreeMap<String, Golden4PreflightReady>,
}

#[cfg(target_os = "linux")]
struct Golden4DistributedHandshake {
    release_by_worker: BTreeMap<String, Golden4DistributedRelease>,
    ready_by_worker: BTreeMap<String, Golden4DistributedReady>,
}

#[cfg(target_os = "linux")]
struct Golden4OfflineHandshake {
    release_by_worker: BTreeMap<String, Golden4NodeRelease>,
    offline_by_worker: BTreeMap<String, Golden4OfflineNodeResult>,
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn valid_git_hash(value: &str) -> bool {
    value.len() == 40
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn valid_guid(value: &str) -> bool {
    value.len() == 36
        && value.bytes().enumerate().all(|(index, byte)| {
            if matches!(index, 8 | 13 | 18 | 23) {
                byte == b'-'
            } else {
                byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)
            }
        })
}

#[cfg(all(test, target_os = "linux"))]
fn random_run_challenge() -> String {
    let mut bytes = [0_u8; 32];
    OsRng.fill_bytes(&mut bytes);
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn golden_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/distributed-mining-pilot-v1.json")
}

fn required_env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("{name} is required for Golden-4 capture"))
}

fn golden_hash<T: Serialize>(domain: &[u8], value: &T) -> String {
    let bytes = serde_json::to_vec(value).expect("Golden-4 hash preimage is encodable");
    let mut digest = Sha256::new();
    digest.update(domain);
    digest.update((bytes.len() as u64).to_be_bytes());
    digest.update(bytes);
    format!("{:x}", digest.finalize())
}

fn workload_owner(envelope: &super::ResearchTaskEnvelope) -> Golden4WorkloadOwner {
    Golden4WorkloadOwner {
        kind: envelope.kind,
        data_snapshot_id: envelope.data_snapshot_id.clone(),
        data_manifest: envelope.data_manifest.clone(),
        permitted_date_images: envelope.permitted_date_images.clone(),
        input_owners: envelope.input_owners.clone(),
        payload: envelope.payload.clone(),
        required_capability: envelope.required_capability,
        deterministic_seed: envelope.deterministic_seed,
        limits: envelope.limits.clone(),
    }
}

fn recompute_workload_fingerprint(ordinal: u32, owner: &Golden4WorkloadOwner) -> String {
    golden_hash(
        b"alfars.distributed-mining-pilot-workload.v1\0",
        &(FORMAT_VERSION, ordinal, owner),
    )
}

fn canonical_owner_bytes<T: Serialize>(value: &T, label: &str) -> Vec<u8> {
    serde_json::to_vec(value).unwrap_or_else(|error| panic!("{label} encode failed: {error}"))
}

fn wait_for_path(path: &std::path::Path, timeout: std::time::Duration, label: &str) {
    let started = std::time::Instant::now();
    while !path.is_file() {
        assert!(started.elapsed() < timeout, "timed out waiting for {label}");
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
}

#[cfg(target_os = "linux")]
fn exchange_path(root: &std::path::Path, name: &str) -> PathBuf {
    assert!(root.is_absolute() && root.is_dir());
    assert!(!name.is_empty() && !name.contains('/') && !name.contains('\\'));
    root.join(name)
}

#[cfg(target_os = "linux")]
fn wait_for_workers(
    distributed: &Arc<Mutex<Option<DistributedResearchCoordinator>>>,
    timeout: std::time::Duration,
) -> (super::ResearchWorkerSession, super::ResearchWorkerSession) {
    let started = std::time::Instant::now();
    loop {
        let sessions = {
            let distributed = distributed.lock().expect("Golden-4 coordinator mutex");
            distributed
                .as_ref()
                .expect("Golden-4 coordinator is bound")
                .journal
                .sessions
                .values()
                .cloned()
                .collect::<Vec<_>>()
        };
        assert!(sessions.len() <= 2, "Golden-4 admits exactly two workers");
        if sessions.len() == 2
            && sessions
                .iter()
                .all(|session| session.state == ResearchWorkerState::Active)
        {
            let linux = sessions
                .iter()
                .find(|session| {
                    session.platform.operating_system == ResearchWorkerOperatingSystem::Linux
                })
                .cloned()
                .expect("Golden-4 has one Linux worker");
            let windows = sessions
                .iter()
                .find(|session| {
                    session.platform.operating_system == ResearchWorkerOperatingSystem::Windows
                })
                .cloned()
                .expect("Golden-4 has one Windows worker");
            assert_ne!(linux.worker_id, windows.worker_id);
            return (linux, windows);
        }
        assert!(
            started.elapsed() < timeout,
            "Golden-4 worker registration timed out"
        );
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
}

#[cfg(target_os = "linux")]
fn prepare_authority_batch(
    lab: &mut AlfarsLab,
    coordinator: &mut DistributedResearchCoordinator,
    spec: &MiningWaveSpec,
    linux: &ResearchWorkerId,
    windows: &ResearchWorkerId,
    expected_workloads: Option<&[Golden4WorkloadEvidence]>,
) -> Golden4PreparedBatch {
    let waves = coordinator
        .create_performance_mining_batch(lab, spec)
        .expect("Golden-4 fresh 32-wave batch");
    assert_eq!(waves.len(), REPLICATION_COUNT);
    assert!(
        waves
            .windows(2)
            .all(|pair| pair[0].sequence < pair[1].sequence)
    );
    let mut assignments = Vec::with_capacity(REPLICATION_COUNT);
    let mut envelopes = Vec::with_capacity(REPLICATION_COUNT);
    for (ordinal, wave) in waves.iter().enumerate() {
        let started = coordinator
            .start_mining_discovery(lab, &wave.id)
            .expect("Golden-4 discovery task enters Ready");
        assert_eq!(started.state, super::MiningWaveState::Discovering);
        let mut matches = coordinator
            .journal
            .task_envelopes
            .values()
            .filter(|envelope| envelope.wave_id == wave.id);
        let envelope = matches
            .next()
            .cloned()
            .expect("Golden-4 one-task wave has one envelope");
        assert!(matches.next().is_none());
        assert_eq!(envelope.ordinal, 0);
        let benchmark_ordinal = u32::try_from(ordinal).unwrap();
        let worker_id = if ordinal % 2 == 0 {
            linux.clone()
        } else {
            windows.clone()
        };
        if let Some(expected) = expected_workloads {
            let expected = &expected[ordinal];
            let owner = workload_owner(&envelope);
            assert_eq!(expected.ordinal, benchmark_ordinal);
            assert_eq!(expected.owner, owner);
            assert_eq!(
                expected.workload_fingerprint,
                recompute_workload_fingerprint(benchmark_ordinal, &owner)
            );
            assert_eq!(expected.assigned_worker_id, worker_id.as_str());
            assert_eq!(expected.deterministic_seed, envelope.deterministic_seed);
        }
        assignments.push((envelope.task_id.clone(), wave.id.clone(), worker_id.clone()));
        envelopes.push((benchmark_ordinal, envelope, worker_id));
    }
    coordinator
        .configure_performance_mining_batch(&assignments)
        .expect("Golden-4 freezes Ready/zero-receipt assignment");
    Golden4PreparedBatch { waves, envelopes }
}

#[cfg(target_os = "linux")]
fn wait_completed_batch(
    distributed: &Arc<Mutex<Option<DistributedResearchCoordinator>>>,
    batch: &Golden4PreparedBatch,
    timeout: std::time::Duration,
) -> Golden4CompletedBatch {
    let started = std::time::Instant::now();
    loop {
        let states = {
            let distributed = distributed.lock().expect("Golden-4 coordinator mutex");
            let coordinator = distributed.as_ref().expect("Golden-4 coordinator is bound");
            batch
                .envelopes
                .iter()
                .map(|(_, envelope, _)| {
                    coordinator
                        .journal
                        .tasks
                        .get(&envelope.task_id)
                        .expect("Golden-4 task remains committed")
                        .state
                })
                .collect::<Vec<_>>()
        };
        if states
            .iter()
            .all(|state| *state == ResearchTaskState::ResultCommitted)
        {
            break;
        }
        assert!(
            states.iter().all(|state| matches!(
                state,
                ResearchTaskState::Ready
                    | ResearchTaskState::Leased
                    | ResearchTaskState::Checkpointed
            )),
            "Golden-4 batch entered a terminal error state"
        );
        assert!(
            started.elapsed() < timeout,
            "Golden-4 distributed batch timed out"
        );
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    let mut distributed = distributed.lock().expect("Golden-4 coordinator mutex");
    let coordinator = distributed.as_mut().expect("Golden-4 coordinator is bound");
    let final_tick_micros = coordinator
        .pause_completed_performance_mining_batch()
        .expect("Golden-4 pauses after all durable receipts");
    assert!(coordinator.benchmark_blob_transfers_inflight.is_empty());
    let generation = coordinator.journal.coordinator_generation;
    let (lease_ttl, renew_after) = ResearchTaskLease::fixed_timing();
    let mut receipts = Vec::with_capacity(REPLICATION_COUNT);
    let mut leases = Vec::with_capacity(REPLICATION_COUNT);
    let mut retries = 0_u32;
    let mut mismatches = 0_u32;
    let mut result_payload = None;
    let wave_sequences = batch
        .waves
        .iter()
        .map(|wave| {
            assert_eq!(wave.format_version, FORMAT_VERSION);
            assert_eq!(wave.coordinator_generation, generation);
            (wave.id.clone(), wave.sequence)
        })
        .collect::<BTreeMap<_, _>>();
    for (ordinal, envelope, assigned_worker) in &batch.envelopes {
        let status = coordinator
            .journal
            .tasks
            .get(&envelope.task_id)
            .expect("Golden-4 status is durable");
        let receipt = status
            .result
            .as_ref()
            .expect("Golden-4 result receipt is durable");
        let result = coordinator
            .journal
            .task_results
            .get(&envelope.task_id)
            .expect("Golden-4 result owner is durable");
        let session_id = status
            .worker_session_id
            .as_ref()
            .expect("Golden-4 committed task owns a session");
        let actual_worker = coordinator
            .journal
            .sessions
            .iter()
            .find_map(|(worker_id, session)| {
                (&session.session_id == session_id).then_some(worker_id)
            })
            .expect("Golden-4 result session belongs to a worker");
        if actual_worker != assigned_worker
            || receipt.worker_session_id != *session_id
            || result.semantic_owner_id != receipt.semantic_owner_id
            || result.semantic_owner_sha256 != receipt.semantic_owner_sha256
        {
            mismatches = mismatches.checked_add(1).unwrap();
        }
        retries = retries
            .checked_add(u32::try_from(status.fencing_epoch.saturating_sub(1)).unwrap())
            .unwrap();
        let checkpoint = status
            .checkpoint
            .as_ref()
            .expect("Golden-4 checkpoint receipt is durable");
        let checkpoint_owner = coordinator
            .journal
            .task_checkpoints
            .get(&envelope.task_id)
            .expect("Golden-4 checkpoint owner is durable");
        assert_eq!(envelope.format_version, FORMAT_VERSION);
        assert_eq!(status.format_version, FORMAT_VERSION);
        assert_eq!(checkpoint.format_version, FORMAT_VERSION);
        assert_eq!(receipt.format_version, FORMAT_VERSION);
        assert_eq!(result.format_version, FORMAT_VERSION);
        assert_eq!(checkpoint.task_id, envelope.task_id);
        assert_eq!(checkpoint.worker_session_id, *session_id);
        assert_eq!(checkpoint.fencing_epoch, status.fencing_epoch);
        assert_eq!(checkpoint_owner.format_version, FORMAT_VERSION);
        assert_eq!(checkpoint_owner.task_id, envelope.task_id);
        assert_eq!(checkpoint_owner.task_fingerprint, envelope.fingerprint);
        assert_eq!(checkpoint_owner.sequence, checkpoint.sequence);
        assert_eq!(checkpoint_owner.payload.sha256, checkpoint.payload_sha256);
        assert_eq!(
            checkpoint_owner.payload.media_type,
            ResearchTransferMediaType::MineDiscoveryCheckpoint
        );
        assert_eq!(result.task_id, envelope.task_id);
        assert_eq!(result.task_fingerprint, envelope.fingerprint);
        assert_eq!(receipt.fencing_epoch, status.fencing_epoch);
        coordinator
            .transfer_store
            .open_blob(&result.payload)
            .expect("Golden-4 retained result blob validates");
        if let Some(expected) = result_payload.as_ref() {
            assert_eq!(
                expected, &result.payload,
                "Golden-4 Mine owner bytes differ"
            );
        } else {
            result_payload = Some(result.payload.clone());
        }
        receipts.push(Golden4ResultReceiptEvidence {
            ordinal: *ordinal,
            wave_id: envelope.wave_id.as_str().into(),
            wave_sequence: *wave_sequences
                .get(&envelope.wave_id)
                .expect("Golden-4 receipt wave has an append-only sequence"),
            task_id: envelope.task_id.as_str().into(),
            task_fingerprint: envelope.fingerprint.clone(),
            worker_id: actual_worker.as_str().to_string(),
            worker_session_id: session_id.as_str().into(),
            coordinator_generation: generation,
            fencing_epoch: status.fencing_epoch,
            checkpoint_id: checkpoint.checkpoint_id.as_str().into(),
            checkpoint_sequence: checkpoint.sequence,
            checkpoint_payload: checkpoint_owner.payload.clone(),
            checkpoint_committed_at_micros: checkpoint.committed_at.micros(),
            receipt_id: receipt.receipt_id.as_str().to_string(),
            receipt_committed_at_micros: receipt.committed_at.micros(),
            semantic_owner_id: receipt.semantic_owner_id.clone(),
            semantic_owner_sha256: receipt.semantic_owner_sha256.clone(),
            result_payload: result.payload.clone(),
        });
        leases.push((
            *ordinal,
            ResearchTaskLease {
                format_version: FORMAT_VERSION,
                envelope: envelope.clone(),
                worker_session_id: session_id.clone(),
                fencing_epoch: status.fencing_epoch,
                coordinator_generation: generation,
                lease_ttl,
                renew_after,
            },
            assigned_worker.clone(),
        ));
    }
    receipts.sort_unstable_by_key(|receipt| receipt.ordinal);
    leases.sort_unstable_by_key(|(ordinal, _, _)| *ordinal);
    Golden4CompletedBatch {
        final_tick_micros,
        receipts,
        leases,
        retries,
        mismatches,
    }
}

#[cfg(target_os = "linux")]
fn abandon_completed_batch(
    lab: &AlfarsLab,
    coordinator: &mut DistributedResearchCoordinator,
    batch: &Golden4PreparedBatch,
) {
    let mut wave_ids = batch
        .waves
        .iter()
        .map(|wave| wave.id.clone())
        .collect::<Vec<_>>();
    wave_ids.sort_unstable();
    coordinator
        .abandon_mining_wave_for_performance(lab, &wave_ids)
        .expect("Golden-4 terminalizes the complete non-admitted batch");
    coordinator
        .clear_completed_performance_mining_batch()
        .expect("Golden-4 clears only ephemeral benchmark scheduling state");
}

#[cfg(target_os = "linux")]
fn read_transfer_bytes(
    store: &ResearchTransferStore,
    descriptor: &ResearchTransferBlobDescriptor,
    allocation_cap: usize,
) -> Vec<u8> {
    let length = usize::try_from(descriptor.byte_len).expect("Golden-4 blob fits host width");
    assert!(length <= allocation_cap);
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(length)
        .expect("Golden-4 bounded control-blob reservation");
    store
        .open_blob(descriptor)
        .expect("Golden-4 control blob validates")
        .read_to_end(&mut bytes)
        .expect("Golden-4 control blob is readable");
    assert_eq!(bytes.len(), length);
    bytes
}

#[cfg(target_os = "linux")]
fn make_node_plan(
    capture_commit: &str,
    run_challenge: &str,
    session: &super::ResearchWorkerSession,
    concurrency: usize,
    completed: &Golden4CompletedBatch,
    transfer_store: &ResearchTransferStore,
) -> Golden4NodePlan {
    assert!(concurrency > 0);
    let mut assigned = completed
        .leases
        .iter()
        .filter(|(_, _, worker_id)| worker_id == &session.worker_id)
        .map(|(ordinal, lease, _)| Golden4OfflineLeasePlan {
            benchmark_ordinal: *ordinal,
            payload_bytes: read_transfer_bytes(
                transfer_store,
                &lease.envelope.payload,
                lease.envelope.limits.max_task_allocation_bytes,
            ),
            lease: lease.clone(),
        })
        .collect::<Vec<_>>();
    assigned.sort_unstable_by_key(|planned| planned.benchmark_ordinal);
    assert!(!assigned.is_empty());
    let parity_lease = assigned[0].lease.clone();
    let parity_payload_bytes = assigned[0].payload_bytes.clone();
    let batches = (0..=TRIAL_COUNT)
        .map(|ordinal| Golden4NodeBatchPlan {
            ordinal: u32::try_from(ordinal).unwrap(),
            leases: assigned.clone(),
        })
        .collect();
    Golden4NodePlan {
        format_version: FORMAT_VERSION,
        capture_commit: capture_commit.into(),
        run_challenge: run_challenge.into(),
        worker_id: session.worker_id.as_str().into(),
        session_id: session.session_id.as_str().into(),
        coordinator_generation: session.coordinator_generation,
        node_name: session.node_name.clone(),
        build: session.build.clone(),
        platform: session.platform.clone(),
        concurrency,
        parity_lease,
        parity_payload_bytes,
        batches,
    }
}

#[cfg(target_os = "linux")]
fn cold_transfer_evidence(
    transfers: &[super::research::BenchmarkBlobTransfer],
    batch: &Golden4PreparedBatch,
    manifest: &alfars_data::legacy::research::MiningDataSnapshotManifest,
) -> Vec<Golden4ColdTransferEvidence> {
    let assigned_tasks = batch
        .envelopes
        .iter()
        .map(|(_, envelope, worker_id)| (envelope.task_id.clone(), worker_id.clone()))
        .collect::<BTreeMap<_, _>>();
    let mut expected = BTreeMap::<ResearchWorkerId, BTreeSet<String>>::new();
    for (_, envelope, worker_id) in &batch.envelopes {
        let roster = expected.entry(worker_id.clone()).or_default();
        roster.insert(envelope.data_manifest.sha256.clone());
        roster.insert(envelope.payload.sha256.clone());
        for member in &manifest.members {
            let image = manifest
                .date_images
                .get(usize::try_from(member.date_image_ordinal).unwrap())
                .expect("Golden-4 manifest image ordinal");
            if envelope.permitted_date_images.contains(image) {
                roster.insert(member.sha256.clone());
            }
        }
    }
    let mut actual = BTreeMap::<ResearchWorkerId, BTreeSet<String>>::new();
    let mut grouped = BTreeMap::<ResearchWorkerId, Vec<_>>::new();
    for transfer in transfers {
        assert_eq!(
            assigned_tasks.get(&transfer.task_id),
            Some(&transfer.worker_id),
            "cold GET belongs to the fixed assigned task"
        );
        assert!(transfer.completed_tick_micros > transfer.started_tick_micros);
        actual
            .entry(transfer.worker_id.clone())
            .or_default()
            .insert(transfer.sha256.clone());
        grouped
            .entry(transfer.worker_id.clone())
            .or_default()
            .push(transfer);
    }
    assert_eq!(
        actual, expected,
        "cold GET roster must cover the exact input closure"
    );
    let mut evidence = Vec::with_capacity(expected.len());
    for (worker_id, expected_roster) in expected {
        assert!(!expected_roster.is_empty());
        let events = grouped
            .get(&worker_id)
            .expect("cold worker has exact GET evidence");
        let started = events
            .iter()
            .map(|event| event.started_tick_micros)
            .min()
            .unwrap();
        let completed = events
            .iter()
            .map(|event| event.completed_tick_micros)
            .max()
            .unwrap();
        let bytes = events
            .iter()
            .try_fold(0_u64, |total, event| total.checked_add(event.byte_len))
            .expect("cold transfer byte count fits u64");
        evidence.push(Golden4ColdTransferEvidence {
            worker_id: worker_id.as_str().into(),
            bytes,
            duration_micros: completed.checked_sub(started).unwrap(),
        });
    }
    evidence.sort_unstable_by(|left, right| left.worker_id.cmp(&right.worker_id));
    evidence
}

#[cfg(target_os = "linux")]
fn factor_attempt_count(store: &alfars_warehouse::FactorWarehouseStore) -> u64 {
    match store.committed_view() {
        Ok(_) => {}
        Err(alfars_persistence::PersistenceError::NotFound) => return 0,
        Err(error) => panic!("Golden-4 FactorWarehouse view failed: {error:?}"),
    }
    let mut after = None;
    let mut count = 0_u64;
    loop {
        let page = store
            .rows(&alfars_warehouse::WarehouseQuery {
                entity_kind: Some(alfars_warehouse::WarehouseEntityKind::HypothesisAttempt),
                entity_id: None,
                subject_id: None,
                family_id: None,
                cohort_id: None,
                after: after.clone(),
                limit: store.config().max_query_rows,
            })
            .expect("Golden-4 FactorWarehouse attempt query");
        count = count
            .checked_add(u64::try_from(page.rows.len()).unwrap())
            .unwrap();
        match page.next {
            Some(next) => after = Some(next),
            None => return count,
        }
    }
}

fn file_sha256<T: Serialize>(value: &T) -> String {
    format!(
        "{:x}",
        Sha256::digest(canonical_owner_bytes(value, "Golden-4 evidence"))
    )
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn preflight_batch(
    request: Golden4BatchRequest,
    capture_commit: &str,
    sessions: [&super::ResearchWorkerSession; 2],
    expected_cache_descriptors: [&usize; 2],
    node_roots: [&std::path::Path; 2],
    timeout: std::time::Duration,
) -> Golden4BatchHandshake {
    assert_eq!(request.format_version, FORMAT_VERSION);
    assert_eq!(request.capture_commit, capture_commit);
    assert!(valid_sha256(&request.pre_lease_graph_fingerprint));
    assert!(valid_sha256(&request.run_challenge));
    assert!(valid_sha256(&request.operational_graph_fingerprint));
    assert!(valid_sha256(&request.cold_receipt_roster_sha256));
    assert_eq!(request.node_bindings.len(), 2);
    assert!(
        request
            .node_bindings
            .windows(2)
            .all(|pair| pair[0].worker_id < pair[1].worker_id)
    );
    let request_sha256 = file_sha256(&request);
    for root in node_roots {
        write_immutable_json(
            &exchange_path(
                &root.join("requests"),
                &format!("authority-request-{}.json", request.ordinal),
            ),
            &request,
            "Golden-4 batch request",
        );
    }
    let mut ready_by_worker: BTreeMap<String, Golden4NodeReady> = BTreeMap::new();
    for ((session, expected_count), root) in sessions
        .into_iter()
        .zip(expected_cache_descriptors)
        .zip(node_roots)
    {
        let path = exchange_path(
            &root.join("ready"),
            &format!("{}-{}.json", session.worker_id, request.ordinal),
        );
        wait_for_path(&path, timeout, "Golden-4 node-ready evidence");
        let ready: Golden4NodeReady = read_canonical_json(&path, "Golden-4 node-ready evidence");
        assert_eq!(ready.format_version, FORMAT_VERSION);
        assert_eq!(ready.capture_commit, capture_commit);
        assert_eq!(ready.run_challenge, request.run_challenge);
        assert_eq!(ready.worker_id, session.worker_id.as_str());
        assert_eq!(ready.session_id, session.session_id.as_str());
        assert_eq!(ready.ordinal, request.ordinal);
        assert_eq!(ready.execution_order, request.execution_order);
        assert_eq!(ready.request_sha256, request_sha256);
        let binding = request
            .node_bindings
            .iter()
            .find(|binding| binding.worker_id == ready.worker_id)
            .expect("Golden-4 Ready worker has one request binding");
        assert_eq!(ready.session_id, binding.session_id);
        assert_eq!(ready.plan_sha256, binding.plan_sha256);
        assert_eq!(ready.binary_sha256, binding.binary_sha256);
        assert_eq!(
            session.coordinator_generation,
            binding.coordinator_generation
        );
        assert_eq!(ready.verified_cache_descriptors, *expected_count);
        assert_eq!(ready.host_attestation.format_version, FORMAT_VERSION);
        assert_eq!(
            ready.host_attestation.operating_system,
            match session.platform.operating_system {
                ResearchWorkerOperatingSystem::Linux => "linux",
                ResearchWorkerOperatingSystem::Windows => "windows",
            }
        );
        assert!(
            ready_by_worker
                .insert(session.worker_id.as_str().into(), ready)
                .is_none()
        );
    }
    let ready_roster = ready_by_worker
        .iter()
        .map(|(worker_id, ready)| Golden4ReadyDigest {
            worker_id: worker_id.clone(),
            ready_sha256: file_sha256(ready),
        })
        .collect::<Vec<_>>();
    assert_eq!(ready_roster.len(), 2);
    let first_phase = match request.execution_order.as_str() {
        "offline_then_distributed" => "offline",
        "distributed_then_offline" => "distributed",
        _ => panic!("invalid Golden-4 execution order"),
    };
    let preflight = Golden4BatchPreflight {
        format_version: FORMAT_VERSION,
        capture_commit: capture_commit.into(),
        run_challenge: request.run_challenge.clone(),
        ordinal: request.ordinal,
        execution_order: request.execution_order.clone(),
        first_phase: first_phase.into(),
        request_sha256: request_sha256.clone(),
        ready_roster,
    };
    let preflight_sha256 = file_sha256(&preflight);
    for root in node_roots {
        write_immutable_json(
            &exchange_path(
                &root.join("preflight"),
                &format!("authority-preflight-{}.json", request.ordinal),
            ),
            &preflight,
            "Golden-4 batch preflight acknowledgement",
        );
    }
    let mut preflight_ready_by_worker = BTreeMap::new();
    for (session, root) in sessions.into_iter().zip(node_roots) {
        let path = exchange_path(
            &root.join("preflight_ready"),
            &format!("{}-{}.json", session.worker_id, request.ordinal),
        );
        wait_for_path(&path, timeout, "Golden-4 node preflight Ready");
        let ready: Golden4PreflightReady =
            read_canonical_json(&path, "Golden-4 node preflight Ready");
        let initial_ready = ready_by_worker.get(session.worker_id.as_str()).unwrap();
        let binding = request
            .node_bindings
            .iter()
            .find(|binding| binding.worker_id == session.worker_id.as_str())
            .unwrap();
        assert_eq!(ready.format_version, FORMAT_VERSION);
        assert_eq!(ready.capture_commit, capture_commit);
        assert_eq!(ready.run_challenge, request.run_challenge);
        assert_eq!(ready.worker_id, session.worker_id.as_str());
        assert_eq!(ready.session_id, session.session_id.as_str());
        assert_eq!(ready.plan_sha256, binding.plan_sha256);
        assert_eq!(ready.ordinal, request.ordinal);
        assert_eq!(ready.request_sha256, request_sha256);
        assert_eq!(ready.preflight_sha256, preflight_sha256);
        assert_eq!(ready.host_attestation, initial_ready.host_attestation);
        assert!(
            preflight_ready_by_worker
                .insert(session.worker_id.as_str().into(), ready)
                .is_none()
        );
    }
    Golden4BatchHandshake {
        request,
        request_sha256,
        preflight,
        preflight_sha256,
        ready_by_worker,
        preflight_ready_by_worker,
    }
}

#[cfg(target_os = "linux")]
fn release_distributed_phase(
    handshake: &Golden4BatchHandshake,
    capture_commit: &str,
    sessions: [&super::ResearchWorkerSession; 2],
    node_roots: [&std::path::Path; 2],
    timeout: std::time::Duration,
) -> Golden4DistributedHandshake {
    assert_eq!(
        handshake.request.execution_order,
        "distributed_then_offline"
    );
    let ordinal = handshake.request.ordinal;
    let mut release_by_worker = BTreeMap::new();
    for (session, root) in sessions.into_iter().zip(node_roots) {
        let binding = handshake
            .request
            .node_bindings
            .iter()
            .find(|binding| binding.worker_id == session.worker_id.as_str())
            .unwrap();
        let release = Golden4DistributedRelease {
            format_version: FORMAT_VERSION,
            capture_commit: capture_commit.into(),
            run_challenge: handshake.request.run_challenge.clone(),
            worker_id: session.worker_id.as_str().into(),
            session_id: session.session_id.as_str().into(),
            plan_sha256: binding.plan_sha256.clone(),
            ordinal,
            phase: "distributed".into(),
            request_sha256: handshake.request_sha256.clone(),
            preflight_sha256: handshake.preflight_sha256.clone(),
        };
        write_immutable_json(
            &exchange_path(
                &root.join("distributed_release"),
                &format!("{}-{ordinal}.json", session.worker_id),
            ),
            &release,
            "Golden-4 distributed release",
        );
        release_by_worker.insert(session.worker_id.as_str().to_string(), release);
    }
    let mut ready_by_worker = BTreeMap::new();
    for (session, root) in sessions.into_iter().zip(node_roots) {
        let path = exchange_path(
            &root.join("distributed_ready"),
            &format!("{}-{ordinal}.json", session.worker_id),
        );
        wait_for_path(&path, timeout, "Golden-4 node distributed Ready");
        let ready: Golden4DistributedReady =
            read_canonical_json(&path, "Golden-4 node distributed Ready");
        let release = release_by_worker.get(session.worker_id.as_str()).unwrap();
        let initial_ready = handshake
            .ready_by_worker
            .get(session.worker_id.as_str())
            .unwrap();
        assert_eq!(ready.format_version, FORMAT_VERSION);
        assert_eq!(ready.capture_commit, capture_commit);
        assert_eq!(ready.run_challenge, handshake.request.run_challenge);
        assert_eq!(ready.worker_id, session.worker_id.as_str());
        assert_eq!(ready.session_id, session.session_id.as_str());
        assert_eq!(ready.plan_sha256, release.plan_sha256);
        assert_eq!(ready.ordinal, ordinal);
        assert_eq!(ready.phase, "distributed");
        assert_eq!(ready.request_sha256, handshake.request_sha256);
        assert_eq!(ready.preflight_sha256, handshake.preflight_sha256);
        assert_eq!(ready.distributed_release_sha256, file_sha256(release));
        assert_eq!(ready.host_attestation, initial_ready.host_attestation);
        ready_by_worker.insert(session.worker_id.as_str().to_string(), ready);
    }
    Golden4DistributedHandshake {
        release_by_worker,
        ready_by_worker,
    }
}

#[cfg(target_os = "linux")]
fn release_offline_phase(
    handshake: &Golden4BatchHandshake,
    receipt_roster_sha256: Option<String>,
    capture_commit: &str,
    sessions: [&super::ResearchWorkerSession; 2],
    node_roots: [&std::path::Path; 2],
    timeout: std::time::Duration,
) -> Golden4OfflineHandshake {
    let ordinal = handshake.request.ordinal;
    let execution_order = handshake.request.execution_order.as_str();
    let mut release_by_worker = BTreeMap::new();
    for (session, root) in sessions.into_iter().zip(node_roots) {
        let binding = handshake
            .request
            .node_bindings
            .iter()
            .find(|binding| binding.worker_id == session.worker_id.as_str())
            .expect("Golden-4 release worker has one request binding");
        let release = Golden4NodeRelease {
            format_version: FORMAT_VERSION,
            capture_commit: capture_commit.into(),
            run_challenge: handshake.request.run_challenge.clone(),
            worker_id: session.worker_id.as_str().into(),
            session_id: session.session_id.as_str().into(),
            plan_sha256: binding.plan_sha256.clone(),
            ordinal,
            execution_order: execution_order.into(),
            phase: "offline".into(),
            preflight_sha256: handshake.preflight_sha256.clone(),
            frozen_timeout_micros: handshake.request.frozen_timeout_micros,
            distributed_receipt_roster_sha256: receipt_roster_sha256.clone(),
        };
        let path = exchange_path(
            &root.join("releases"),
            &format!("{}-{ordinal}.json", session.worker_id),
        );
        write_immutable_json(&path, &release, "Golden-4 offline release");
        assert!(
            release_by_worker
                .insert(session.worker_id.as_str().into(), release)
                .is_none()
        );
    }
    let mut offline_by_worker = BTreeMap::new();
    for (session, root) in sessions.into_iter().zip(node_roots) {
        let path = exchange_path(
            &root.join("offline"),
            &format!("{}-{ordinal}.json", session.worker_id),
        );
        wait_for_path(&path, timeout, "Golden-4 offline node result");
        let offline: Golden4OfflineNodeResult =
            read_canonical_json(&path, "Golden-4 offline node result");
        let release = release_by_worker
            .get(session.worker_id.as_str())
            .expect("Golden-4 release exists for each node");
        let ready = handshake
            .ready_by_worker
            .get(session.worker_id.as_str())
            .expect("Golden-4 Ready exists for each node");
        assert_eq!(offline.format_version, FORMAT_VERSION);
        assert_eq!(offline.capture_commit, capture_commit);
        assert_eq!(offline.run_challenge, handshake.request.run_challenge);
        assert_eq!(offline.worker_id, session.worker_id.as_str());
        assert_eq!(offline.session_id, session.session_id.as_str());
        assert_eq!(offline.plan_sha256, release.plan_sha256);
        assert_eq!(offline.ordinal, ordinal);
        assert_eq!(offline.request_sha256, handshake.request_sha256);
        assert_eq!(offline.preflight_sha256, handshake.preflight_sha256);
        assert_eq!(offline.release_sha256, file_sha256(release));
        assert_eq!(offline.attestation_before_offline, ready.host_attestation);
        assert_eq!(offline.attestation_after_offline, ready.host_attestation);
        assert_eq!(offline.results.len(), REPLICATION_COUNT / 2);
        assert!(
            offline
                .results
                .windows(2)
                .all(|pair| pair[0].ordinal < pair[1].ordinal)
        );
        assert!(offline.results.iter().all(|result| {
            result.result_payload.format_version == FORMAT_VERSION
                && valid_sha256(&result.semantic_owner_id)
                && valid_sha256(&result.semantic_owner_sha256)
                && valid_sha256(&result.result_payload.sha256)
        }));
        match handshake.request.frozen_timeout_micros {
            None => assert_eq!(ordinal, 0),
            Some(limit) => assert!(limit > 0 && offline.duration_micros <= limit),
        }
        assert!(
            offline_by_worker
                .insert(session.worker_id.as_str().into(), offline)
                .is_none()
        );
    }
    Golden4OfflineHandshake {
        release_by_worker,
        offline_by_worker,
    }
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn finalize_batch(
    handshake: &Golden4BatchHandshake,
    distributed: Option<&Golden4DistributedHandshake>,
    offline: &Golden4OfflineHandshake,
    receipt_roster_sha256: &str,
    capture_commit: &str,
    sessions: [&super::ResearchWorkerSession; 2],
    expected_concurrency: [usize; 2],
    node_roots: [&std::path::Path; 2],
    timeout: std::time::Duration,
) -> [Golden4NodeCapture; 2] {
    assert!(valid_sha256(receipt_roster_sha256));
    let ordinal = handshake.request.ordinal;
    let mut finalize_by_worker = BTreeMap::new();
    for (session, root) in sessions.into_iter().zip(node_roots) {
        let release = offline
            .release_by_worker
            .get(session.worker_id.as_str())
            .expect("Golden-4 finalize has a release");
        let offline_result = offline
            .offline_by_worker
            .get(session.worker_id.as_str())
            .expect("Golden-4 finalize has an offline result");
        let finalize = Golden4BatchFinalize {
            format_version: FORMAT_VERSION,
            capture_commit: capture_commit.into(),
            run_challenge: handshake.request.run_challenge.clone(),
            worker_id: session.worker_id.as_str().into(),
            session_id: session.session_id.as_str().into(),
            plan_sha256: release.plan_sha256.clone(),
            ordinal,
            request_sha256: handshake.request_sha256.clone(),
            preflight_sha256: handshake.preflight_sha256.clone(),
            release_sha256: file_sha256(release),
            offline_result_sha256: file_sha256(offline_result),
            distributed_receipt_roster_sha256: receipt_roster_sha256.into(),
        };
        write_immutable_json(
            &exchange_path(
                &root.join("finalize"),
                &format!("{}-{ordinal}.json", session.worker_id),
            ),
            &finalize,
            "Golden-4 pair finalize",
        );
        finalize_by_worker.insert(session.worker_id.as_str().to_string(), finalize);
    }
    let mut captures = Vec::with_capacity(2);
    for ((session, concurrency), root) in sessions
        .into_iter()
        .zip(expected_concurrency)
        .zip(node_roots)
    {
        let path = root.join("captures").join(format!("batch-{ordinal}.json"));
        wait_for_path(&path, timeout, "Golden-4 node capture");
        let capture: Golden4NodeCapture = read_canonical_json(&path, "Golden-4 node capture");
        let ready = handshake
            .ready_by_worker
            .get(session.worker_id.as_str())
            .unwrap();
        let release = offline
            .release_by_worker
            .get(session.worker_id.as_str())
            .unwrap();
        let offline_result = offline
            .offline_by_worker
            .get(session.worker_id.as_str())
            .unwrap();
        let finalize = finalize_by_worker.get(session.worker_id.as_str()).unwrap();
        assert_eq!(capture.format_version, FORMAT_VERSION);
        assert_eq!(capture.capture_commit, capture_commit);
        assert_eq!(capture.ready_sha256, file_sha256(ready));
        let preflight_ready = handshake
            .preflight_ready_by_worker
            .get(session.worker_id.as_str())
            .unwrap();
        assert_eq!(capture.preflight_ready_sha256, file_sha256(preflight_ready));
        assert_eq!(&capture.preflight_ready, preflight_ready);
        match distributed {
            Some(distributed) => {
                let distributed_release = distributed
                    .release_by_worker
                    .get(session.worker_id.as_str())
                    .unwrap();
                let distributed_ready = distributed
                    .ready_by_worker
                    .get(session.worker_id.as_str())
                    .unwrap();
                assert_eq!(
                    capture.distributed_release_sha256.as_deref(),
                    Some(file_sha256(distributed_release).as_str())
                );
                assert_eq!(
                    capture.distributed_ready_sha256.as_deref(),
                    Some(file_sha256(distributed_ready).as_str())
                );
                assert_eq!(
                    capture.distributed_release.as_ref(),
                    Some(distributed_release)
                );
                assert_eq!(capture.distributed_ready.as_ref(), Some(distributed_ready));
            }
            None => {
                assert!(capture.distributed_release_sha256.is_none());
                assert!(capture.distributed_release.is_none());
                assert!(capture.distributed_ready_sha256.is_none());
                assert!(capture.distributed_ready.is_none());
            }
        }
        assert_eq!(capture.release_sha256, file_sha256(release));
        assert_eq!(capture.offline_result_sha256, file_sha256(offline_result));
        assert_eq!(capture.finalize_sha256, file_sha256(finalize));
        assert_eq!(&capture.ready, ready);
        assert_eq!(&capture.release, release);
        assert_eq!(&capture.offline_result, offline_result);
        assert_eq!(&capture.finalize, finalize);
        assert_eq!(capture.final_attestation, ready.host_attestation);
        assert_eq!(capture.node.host, ready.host_attestation);
        assert_eq!(capture.node.worker_id, session.worker_id.as_str());
        assert_eq!(capture.node.node_name, session.node_name);
        assert_eq!(capture.node.code_git_hash, session.build.code_git_hash);
        assert_eq!(
            capture.node.cargo_lock_sha256,
            session.build.cargo_lock_sha256
        );
        assert_eq!(capture.node.rustc_semver, session.build.rustc_semver);
        assert_eq!(
            capture.node.feature_fingerprint,
            session.build.feature_fingerprint
        );
        assert_eq!(capture.node.binary_sha256, session.build.binary_sha256);
        assert_eq!(capture.node.pointer_width, session.platform.pointer_width);
        assert_eq!(capture.node.concurrency, concurrency);
        assert_eq!(capture.batches.len(), 1);
        assert_eq!(capture.batches[0].ordinal, ordinal);
        assert_eq!(
            capture.batches[0].duration_micros,
            offline_result.duration_micros
        );
        assert_eq!(capture.batches[0].results, offline_result.results);
        captures.push(capture);
    }
    captures.try_into().ok().expect("exactly two node captures")
}

#[cfg(target_os = "linux")]
fn benchmark_transfer_len(
    distributed: &Arc<Mutex<Option<DistributedResearchCoordinator>>>,
) -> usize {
    distributed
        .lock()
        .expect("Golden-4 coordinator mutex")
        .as_ref()
        .expect("Golden-4 coordinator is bound")
        .benchmark_blob_transfers
        .len()
}

#[cfg(target_os = "linux")]
fn run_distributed_half(
    distributed: &Arc<Mutex<Option<DistributedResearchCoordinator>>>,
    batch: &Golden4PreparedBatch,
    timeout: std::time::Duration,
) -> (u64, Golden4CompletedBatch, u32) {
    let transfer_start = benchmark_transfer_len(distributed);
    let first_lease_tick_micros = distributed
        .lock()
        .expect("Golden-4 coordinator mutex")
        .as_mut()
        .expect("Golden-4 coordinator is bound")
        .release_performance_mining_batch()
        .expect("Golden-4 publishes the first lease boundary");
    let completed = wait_completed_batch(distributed, batch, timeout);
    let transfer_end = benchmark_transfer_len(distributed);
    let cache_misses = u32::try_from(transfer_end.checked_sub(transfer_start).unwrap()).unwrap();
    (first_lease_tick_micros, completed, cache_misses)
}

#[cfg(target_os = "linux")]
fn probe_authority_placement() -> Golden4AuthorityPlacementEvidence {
    probe_host_attestation().expect("Golden-4 authority host/process facts are probeable")
}

fn planned_descriptor_roster(
    plan: &Golden4NodePlan,
    cache: &ResearchTransferStore,
) -> BTreeMap<String, ResearchTransferBlobDescriptor> {
    let mut descriptors = BTreeMap::new();
    for lease in std::iter::once(&plan.parity_lease).chain(
        plan.batches
            .iter()
            .flat_map(|batch| batch.leases.iter().map(|planned| &planned.lease)),
    ) {
        for descriptor in [&lease.envelope.data_manifest, &lease.envelope.payload] {
            descriptors.insert(descriptor.sha256.clone(), descriptor.clone());
        }
        let mut reader = cache
            .open_blob(&lease.envelope.data_manifest)
            .expect("Golden-4 manifest must already be in the verified cache");
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).unwrap();
        let manifest = alfars_data::legacy::research::MiningDataSnapshotManifest::decode_canonical(
            &bytes,
            lease.envelope.limits.max_manifest_bytes,
            lease.envelope.limits.max_task_allocation_bytes,
        )
        .expect("Golden-4 cached manifest is canonical");
        assert_eq!(manifest.id, lease.envelope.data_snapshot_id);
        for member in manifest.members {
            let image = manifest
                .date_images
                .get(usize::try_from(member.date_image_ordinal).unwrap())
                .expect("Golden-4 manifest member image ordinal is valid");
            if !lease.envelope.permitted_date_images.contains(image) {
                continue;
            }
            let descriptor = ResearchTransferBlobDescriptor {
                format_version: FORMAT_VERSION,
                sha256: member.sha256,
                byte_len: member.byte_len,
                media_type: ResearchTransferMediaType::DataSnapshotMember,
            };
            descriptors.insert(descriptor.sha256.clone(), descriptor);
        }
    }
    descriptors
}

fn recompute_corpus_fingerprint(value: &Golden4PilotEvidence) -> String {
    static_corpus_fingerprint(
        &value.snapshot_id,
        &value.snapshot_manifest_sha256,
        &value.snapshot_member_sha256,
        &value.mine_request_fingerprint,
        &value.mine_request_bytes,
        &value.profile_fingerprint,
        &value.profile_bytes,
        &value.wave_spec_fingerprint,
        &value.wave_spec_bytes,
        value.replication_count,
        &value.workloads,
    )
}

#[allow(clippy::too_many_arguments)]
fn static_corpus_fingerprint(
    snapshot_id: &str,
    snapshot_manifest_sha256: &str,
    snapshot_member_sha256: &[String],
    mine_request_fingerprint: &str,
    mine_request_bytes: &[u8],
    profile_fingerprint: &str,
    profile_bytes: &[u8],
    wave_spec_fingerprint: &str,
    wave_spec_bytes: &[u8],
    replication_count: usize,
    workloads: &[Golden4WorkloadEvidence],
) -> String {
    golden_hash(
        b"alfars.distributed-mining-pilot-static-corpus.v1\0",
        &(
            FORMAT_VERSION,
            snapshot_id,
            snapshot_manifest_sha256,
            snapshot_member_sha256,
            mine_request_fingerprint,
            mine_request_bytes,
            profile_fingerprint,
            profile_bytes,
            wave_spec_fingerprint,
            wave_spec_bytes,
            replication_count,
            workloads,
        ),
    )
}

fn recompute_pre_lease_graph_fingerprint(
    corpus_fingerprint: &str,
    workloads: &[Golden4WorkloadEvidence],
) -> String {
    let graph = workloads
        .iter()
        .map(|workload| {
            (
                workload.ordinal,
                workload.workload_fingerprint.as_str(),
                workload.assigned_worker_id.as_str(),
                "ready",
                0_u32,
                0_u32,
                0_u32,
            )
        })
        .collect::<Vec<_>>();
    golden_hash(
        b"alfars.distributed-mining-pilot-pre-lease-graph.v1\0",
        &(FORMAT_VERSION, corpus_fingerprint, graph),
    )
}

#[cfg(target_os = "linux")]
fn operational_graph_fingerprint(batch: &Golden4PreparedBatch) -> String {
    let sequences = batch
        .waves
        .iter()
        .map(|wave| (wave.id.clone(), wave.sequence))
        .collect::<BTreeMap<_, _>>();
    let rows = batch
        .envelopes
        .iter()
        .map(|(ordinal, envelope, worker_id)| {
            (
                *ordinal,
                envelope.wave_id.as_str(),
                *sequences
                    .get(&envelope.wave_id)
                    .expect("Golden-4 envelope wave has an append-only sequence"),
                envelope.task_id.as_str(),
                envelope.fingerprint.as_str(),
                envelope.ordinal,
                worker_id.as_str(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(rows.len(), REPLICATION_COUNT);
    golden_hash(
        b"alfars.distributed-mining-pilot-operational-graph.v1\0",
        &(FORMAT_VERSION, rows),
    )
}

fn receipt_roster_sha256(receipts: &[Golden4ResultReceiptEvidence]) -> String {
    golden_hash(
        b"alfars.distributed-mining-pilot-receipt-roster.v1\0",
        &(FORMAT_VERSION, receipts),
    )
}

fn operational_receipt_graph_fingerprint(receipts: &[Golden4ResultReceiptEvidence]) -> String {
    let rows = receipts
        .iter()
        .map(|receipt| {
            (
                receipt.ordinal,
                receipt.wave_id.as_str(),
                receipt.wave_sequence,
                receipt.task_id.as_str(),
                receipt.task_fingerprint.as_str(),
                0_u32,
                receipt.worker_id.as_str(),
            )
        })
        .collect::<Vec<_>>();
    golden_hash(
        b"alfars.distributed-mining-pilot-operational-graph.v1\0",
        &(FORMAT_VERSION, rows),
    )
}

fn read_canonical_json<T>(path: &std::path::Path, label: &str) -> T
where
    T: serde::de::DeserializeOwned + Serialize,
{
    assert!(path.is_absolute(), "{label} path must be absolute");
    let path_before = fs::symlink_metadata(path)
        .unwrap_or_else(|error| panic!("{label} metadata is unreadable: {error}"));
    assert!(
        path_before.is_file()
            && !path_before.file_type().is_symlink()
            && path_before.len() > 0
            && path_before.len() <= MAX_CONTROL_BYTES,
        "{label} must be a bounded real regular file"
    );
    let mut file =
        fs::File::open(path).unwrap_or_else(|error| panic!("{label} is unreadable: {error}"));
    let opened = file
        .metadata()
        .unwrap_or_else(|error| panic!("{label} opened metadata is unreadable: {error}"));
    assert!(
        opened.is_file()
            && opened.len() == path_before.len()
            && opened.len() > 0
            && opened.len() <= MAX_CONTROL_BYTES,
        "{label} changed size/type while it was opened"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        assert_eq!(
            (path_before.dev(), path_before.ino()),
            (opened.dev(), opened.ino()),
            "{label} path changed while it was opened"
        );
        assert_eq!(opened.nlink(), 1, "{label} must have exactly one link");
    }
    let length = usize::try_from(opened.len()).expect("Golden-4 control length fits host width");
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(length)
        .expect("Golden-4 bounded control allocation");
    file.read_to_end(&mut bytes)
        .unwrap_or_else(|error| panic!("{label} read failed: {error}"));
    assert_eq!(bytes.len(), length, "{label} changed during its first read");
    file.rewind()
        .unwrap_or_else(|error| panic!("{label} rewind failed: {error}"));
    let mut verified = Vec::new();
    verified
        .try_reserve_exact(length)
        .expect("Golden-4 bounded verification allocation");
    file.read_to_end(&mut verified)
        .unwrap_or_else(|error| panic!("{label} verification read failed: {error}"));
    assert_eq!(
        verified, bytes,
        "{label} changed between verification reads"
    );
    let path_after = fs::symlink_metadata(path)
        .unwrap_or_else(|error| panic!("{label} final metadata is unreadable: {error}"));
    assert!(
        path_after.is_file()
            && !path_after.file_type().is_symlink()
            && path_after.len() == opened.len(),
        "{label} path changed after its verified read"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        assert_eq!(
            (path_after.dev(), path_after.ino()),
            (opened.dev(), opened.ino()),
            "{label} path identity changed after its verified read"
        );
    }
    let value: T = serde_json::from_slice(&bytes)
        .unwrap_or_else(|error| panic!("{label} JSON is invalid: {error}"));
    assert_eq!(
        serde_json::to_vec(&value).unwrap(),
        bytes,
        "{label} must be canonical compact JSON"
    );
    value
}

fn publish_immutable_json<T: Serialize>(path: &std::path::Path, value: &T) -> std::io::Result<()> {
    use std::io::ErrorKind;

    let parent = path.parent().ok_or_else(|| {
        std::io::Error::new(ErrorKind::InvalidInput, "immutable output has no parent")
    })?;
    let bytes = serde_json::to_vec(value)
        .map_err(|error| std::io::Error::new(ErrorKind::InvalidData, error))?;
    if bytes.is_empty() || bytes.len() as u64 > MAX_CONTROL_BYTES {
        return Err(std::io::Error::new(
            ErrorKind::InvalidData,
            "immutable output exceeds the Golden-4 control cap",
        ));
    }
    let mut temp = tempfile::Builder::new()
        .prefix(".golden4-")
        .suffix(".part")
        .tempfile_in(parent)?;
    temp.write_all(&bytes)?;
    temp.as_file().sync_all()?;
    #[cfg(unix)]
    {
        let parent_handle = fs::File::open(parent)?;
        let temp_name = temp
            .path()
            .file_name()
            .ok_or_else(|| std::io::Error::new(ErrorKind::InvalidInput, "temp has no name"))?;
        let final_name = path.file_name().ok_or_else(|| {
            std::io::Error::new(ErrorKind::InvalidInput, "immutable output has no name")
        })?;
        alfars_persistence::fs::unix::renameat_noreplace_fd(
            &parent_handle,
            std::path::Path::new(temp_name),
            &parent_handle,
            std::path::Path::new(final_name),
        )?;
        alfars_persistence::fs::unix::fsync_fd(&parent_handle)?;
    }
    #[cfg(not(unix))]
    {
        fs::hard_link(temp.path(), path)?;
        fs::remove_file(temp.path())?;
    }
    Ok(())
}

fn write_immutable_json<T: Serialize>(path: &std::path::Path, value: &T, label: &str) {
    assert!(path.is_absolute(), "{label} path must be absolute");
    assert!(!path.exists(), "{label} output is immutable");
    let parent = path.parent().expect("immutable output has a parent");
    assert!(parent.is_dir(), "{label} parent must be caller-created");
    publish_immutable_json(path, value)
        .unwrap_or_else(|error| panic!("{label} atomic publication failed: {error}"));
}

fn load_node_capture_directory(
    path: &std::path::Path,
    expected_os: &str,
) -> BTreeMap<u32, Golden4NodeCapture> {
    assert!(path.is_absolute());
    let mut paths = fs::read_dir(path)
        .expect("Golden-4 node capture directory is readable")
        .map(|entry| {
            entry
                .expect("Golden-4 node capture entry is readable")
                .path()
        })
        .filter(|entry| entry.extension().and_then(|value| value.to_str()) == Some("json"))
        .collect::<Vec<_>>();
    paths.sort_unstable();
    assert_eq!(paths.len(), TRIAL_COUNT + 1);
    let mut captures = BTreeMap::new();
    let mut stable_node = None;
    for path in paths {
        let capture: Golden4NodeCapture = read_canonical_json(&path, "Golden-4 node capture");
        assert_eq!(capture.format_version, FORMAT_VERSION);
        assert_eq!(capture.node.operating_system, expected_os);
        assert_eq!(capture.batches.len(), 1);
        if let Some(expected) = stable_node.as_ref() {
            assert_eq!(
                &capture.node, expected,
                "node identity changed between trials"
            );
        } else {
            stable_node = Some(capture.node.clone());
        }
        let ordinal = capture.batches[0].ordinal;
        assert!(captures.insert(ordinal, capture).is_none());
    }
    assert_eq!(
        captures.keys().copied().collect::<Vec<_>>(),
        (0..=TRIAL_COUNT as u32).collect::<Vec<_>>()
    );
    captures
}

fn assemble_pair(
    authority: &Golden4AuthorityBatchCapture,
    linux: &Golden4NodeCapture,
    windows: &Golden4NodeCapture,
    workloads: &BTreeMap<u32, &Golden4WorkloadEvidence>,
) -> Golden4PairEvidence {
    assert_eq!(linux.batches.len(), 1);
    assert_eq!(windows.batches.len(), 1);
    let linux_batch = &linux.batches[0];
    let windows_batch = &windows.batches[0];
    assert_eq!(authority.ordinal, linux_batch.ordinal);
    assert_eq!(authority.ordinal, windows_batch.ordinal);
    assert_eq!(authority.request.format_version, FORMAT_VERSION);
    assert_eq!(authority.request.ordinal, authority.ordinal);
    assert_eq!(authority.request.execution_order, authority.execution_order);
    assert_eq!(
        authority.request.pre_lease_graph_fingerprint,
        authority.pre_lease_graph_fingerprint
    );
    assert_eq!(authority.request_sha256, file_sha256(&authority.request));
    assert_eq!(authority.preflight.format_version, FORMAT_VERSION);
    assert_eq!(authority.preflight.ordinal, authority.ordinal);
    assert_eq!(
        authority.preflight.execution_order,
        authority.execution_order
    );
    assert_eq!(authority.preflight.request_sha256, authority.request_sha256);
    assert_eq!(
        authority.preflight.first_phase,
        if authority.execution_order == "offline_then_distributed" {
            "offline"
        } else {
            assert_eq!(authority.execution_order, "distributed_then_offline");
            "distributed"
        }
    );
    assert_eq!(
        authority.preflight_sha256,
        file_sha256(&authority.preflight)
    );
    let authority_receipt_roster_sha256 = receipt_roster_sha256(&authority.receipts);
    for capture in [linux, windows] {
        assert_eq!(capture.ready.format_version, FORMAT_VERSION);
        assert_eq!(capture.release.format_version, FORMAT_VERSION);
        assert_eq!(capture.offline_result.format_version, FORMAT_VERSION);
        assert_eq!(capture.finalize.format_version, FORMAT_VERSION);
        assert_eq!(capture.ready.run_challenge, authority.request.run_challenge);
        assert_eq!(
            capture.release.run_challenge,
            authority.request.run_challenge
        );
        assert_eq!(
            capture.offline_result.run_challenge,
            authority.request.run_challenge
        );
        assert_eq!(
            capture.finalize.run_challenge,
            authority.request.run_challenge
        );
        assert_eq!(capture.ready_sha256, file_sha256(&capture.ready));
        assert_eq!(capture.release_sha256, file_sha256(&capture.release));
        assert_eq!(
            capture.offline_result_sha256,
            file_sha256(&capture.offline_result)
        );
        assert_eq!(capture.finalize_sha256, file_sha256(&capture.finalize));
        assert_eq!(capture.offline_result.worker_id, capture.node.worker_id);
        assert_eq!(capture.finalize.worker_id, capture.node.worker_id);
        assert_eq!(capture.offline_result.ordinal, authority.ordinal);
        assert_eq!(capture.finalize.ordinal, authority.ordinal);
        assert_eq!(
            capture.offline_result.request_sha256,
            authority.request_sha256
        );
        assert_eq!(capture.finalize.request_sha256, authority.request_sha256);
        assert_eq!(
            capture.offline_result.preflight_sha256,
            authority.preflight_sha256
        );
        assert_eq!(
            capture.finalize.preflight_sha256,
            authority.preflight_sha256
        );
        assert_eq!(capture.finalize.release_sha256, capture.release_sha256);
        assert_eq!(
            capture.finalize.offline_result_sha256,
            capture.offline_result_sha256
        );
        assert_eq!(
            capture.finalize.distributed_receipt_roster_sha256,
            authority_receipt_roster_sha256
        );
        assert_eq!(
            capture.offline_result.duration_micros,
            capture.batches[0].duration_micros
        );
        assert_eq!(capture.offline_result.results, capture.batches[0].results);
        assert_eq!(
            capture.offline_result.attestation_before_offline,
            capture.ready.host_attestation
        );
        assert_eq!(
            capture.offline_result.attestation_after_offline,
            capture.ready.host_attestation
        );
        assert_eq!(capture.final_attestation, capture.ready.host_attestation);
        assert_eq!(capture.node.host, capture.ready.host_attestation);
    }
    let mut ready_roster = [linux, windows]
        .into_iter()
        .map(|capture| Golden4ReadyDigest {
            worker_id: capture.node.worker_id.clone(),
            ready_sha256: file_sha256(&capture.ready),
        })
        .collect::<Vec<_>>();
    ready_roster.sort_unstable_by(|left, right| left.worker_id.cmp(&right.worker_id));
    assert_eq!(authority.preflight.ready_roster, ready_roster);
    let authority_receipts = authority
        .receipts
        .iter()
        .map(|receipt| (receipt.ordinal, receipt))
        .collect::<BTreeMap<_, _>>();
    assert_eq!(authority_receipts.len(), REPLICATION_COUNT);
    for (worker_id, batch) in [
        (&linux.node.worker_id, linux_batch),
        (&windows.node.worker_id, windows_batch),
    ] {
        for result in &batch.results {
            let workload = workloads
                .get(&result.ordinal)
                .expect("offline result belongs to a fixed workload");
            assert_eq!(&workload.assigned_worker_id, worker_id);
        }
    }
    let mut offline_results = linux_batch
        .results
        .iter()
        .chain(&windows_batch.results)
        .cloned()
        .collect::<Vec<_>>();
    offline_results.sort_unstable_by_key(|result| result.ordinal);
    assert_eq!(offline_results.len(), REPLICATION_COUNT);
    assert!(
        offline_results
            .windows(2)
            .all(|pair| pair[0].ordinal < pair[1].ordinal)
    );
    for result in &offline_results {
        let workload = workloads
            .get(&result.ordinal)
            .expect("offline result belongs to a fixed workload");
        assert_eq!(result.semantic_owner_id, workload.semantic_owner_id);
        assert_eq!(result.semantic_owner_sha256, workload.semantic_owner_sha256);
        let receipt = authority_receipts
            .get(&result.ordinal)
            .expect("offline result has one durable distributed receipt");
        assert_eq!(result.result_payload, receipt.result_payload);
        assert_eq!(result.result_payload.sha256, result.semantic_owner_sha256);
        assert_eq!(
            result.result_payload.media_type,
            ResearchTransferMediaType::MineDiscoveryResult
        );
    }
    let mut offline_node_timings = vec![
        Golden4NodeTiming {
            worker_id: linux.node.worker_id.clone(),
            duration_micros: linux_batch.duration_micros,
        },
        Golden4NodeTiming {
            worker_id: windows.node.worker_id.clone(),
            duration_micros: windows_batch.duration_micros,
        },
    ];
    offline_node_timings.sort_unstable_by(|left, right| left.worker_id.cmp(&right.worker_id));
    let offline_makespan_micros = offline_node_timings
        .iter()
        .map(|timing| timing.duration_micros)
        .max()
        .unwrap();
    let distributed_makespan_micros = authority
        .final_receipt_tick_micros
        .checked_sub(authority.first_lease_tick_micros)
        .expect("distributed receipt follows the first lease tick");
    let overhead_ratio = distributed_makespan_micros.saturating_sub(offline_makespan_micros) as f64
        / offline_makespan_micros as f64;
    let mut phases = [linux, windows]
        .into_iter()
        .map(|capture| {
            assert_eq!(capture.ready_sha256, file_sha256(&capture.ready));
            assert_eq!(capture.release_sha256, file_sha256(&capture.release));
            Golden4PhaseEvidence {
                worker_id: capture.node.worker_id.clone(),
                ready: capture.ready.clone(),
                ready_sha256: capture.ready_sha256.clone(),
                preflight_ready: capture.preflight_ready.clone(),
                preflight_ready_sha256: capture.preflight_ready_sha256.clone(),
                distributed_release: capture.distributed_release.clone(),
                distributed_release_sha256: capture.distributed_release_sha256.clone(),
                distributed_ready: capture.distributed_ready.clone(),
                distributed_ready_sha256: capture.distributed_ready_sha256.clone(),
                release: capture.release.clone(),
                release_sha256: capture.release_sha256.clone(),
            }
        })
        .collect::<Vec<_>>();
    phases.sort_unstable_by(|left, right| left.worker_id.cmp(&right.worker_id));
    Golden4PairEvidence {
        ordinal: authority.ordinal,
        execution_order: authority.execution_order.clone(),
        pre_lease_graph_fingerprint: authority.pre_lease_graph_fingerprint.clone(),
        request: authority.request.clone(),
        request_sha256: authority.request_sha256.clone(),
        preflight: authority.preflight.clone(),
        preflight_sha256: authority.preflight_sha256.clone(),
        offline_node_timings,
        offline_makespan_micros,
        first_lease_tick_micros: authority.first_lease_tick_micros,
        final_receipt_tick_micros: authority.final_receipt_tick_micros,
        distributed_makespan_micros,
        overhead_ratio,
        receipts: authority.receipts.clone(),
        retries: authority.retries,
        timeouts: authority.timeouts,
        cache_misses: authority.cache_misses,
        mismatches: authority.mismatches,
        phases,
    }
}

fn load_golden() -> Golden4PilotEvidence {
    let path = golden_path();
    let value: Golden4PilotEvidence = read_canonical_json(
        &path,
        "authentic Golden-4 capture (do not replace absent evidence with local or synthetic data)",
    );
    validate_golden(&value);
    value
}

fn validate_node_roster(value: &Golden4PilotEvidence) -> BTreeSet<String> {
    assert_eq!(value.authority_placement.format_version, FORMAT_VERSION);
    assert_eq!(value.authority_placement.operating_system, "linux");
    assert!(
        value
            .authority_placement
            .windows_power_scheme_guid
            .is_none()
    );
    assert!(value.authority_placement.probe_executable_sha256.is_empty());
    assert!(
        !value
            .authority_placement
            .process_logical_cpu_affinity
            .is_empty()
    );
    assert!(
        value
            .authority_placement
            .process_logical_cpu_affinity
            .windows(2)
            .all(|pair| pair[0] < pair[1])
    );
    let authority_physical_cpus = value
        .authority_placement
        .process_physical_core_logical_cpus
        .as_ref()
        .expect("Golden-4 Linux authority exposes physical-core siblings");
    assert!(!authority_physical_cpus.is_empty());
    assert!(
        authority_physical_cpus
            .windows(2)
            .all(|pair| pair[0] < pair[1])
    );
    assert!(
        value
            .authority_placement
            .process_logical_cpu_affinity
            .iter()
            .all(|cpu| authority_physical_cpus.contains(cpu))
    );
    assert!(
        value
            .authority_placement
            .scaling_governor
            .as_deref()
            .is_some_and(|value| !value.is_empty())
    );
    assert!(
        value
            .authority_placement
            .energy_performance_preference
            .as_deref()
            .is_none_or(|value| !value.is_empty())
    );
    assert!(
        value
            .authority_placement
            .platform_profile
            .as_deref()
            .is_none_or(|value| !value.is_empty())
    );
    assert_eq!(value.nodes.len(), 2);
    assert!(
        value
            .nodes
            .windows(2)
            .all(|pair| pair[0].worker_id < pair[1].worker_id)
    );
    let mut operating_systems = BTreeSet::new();
    let mut worker_ids = BTreeSet::new();
    for node in &value.nodes {
        assert!(valid_sha256(&node.worker_id));
        assert!(!node.node_name.is_empty());
        assert!(operating_systems.insert(node.operating_system.as_str()));
        assert!(worker_ids.insert(node.worker_id.clone()));
        assert_eq!(node.architecture, "x86_64");
        assert_eq!(node.pointer_width, 64);
        assert_eq!(node.compute, "cpu");
        assert!(valid_git_hash(&node.code_git_hash));
        assert_eq!(node.code_git_hash, value.capture_commit);
        assert!(valid_sha256(&node.cargo_lock_sha256));
        assert!(valid_sha256(&node.feature_fingerprint));
        assert!(valid_sha256(&node.binary_sha256));
        assert!(!node.rustc_semver.is_empty());
        assert_eq!(node.host.format_version, FORMAT_VERSION);
        assert_eq!(node.host.operating_system, node.operating_system);
        assert!(!node.host.os_release.is_empty());
        assert!(!node.host.kernel_release.is_empty());
        assert!(!node.host.cpu_model.is_empty());
        assert!(node.host.physical_core_count > 0);
        assert!(node.host.logical_processor_count > 0);
        assert!(!node.host.process_logical_cpu_affinity.is_empty());
        assert!(
            node.host
                .process_logical_cpu_affinity
                .windows(2)
                .all(|pair| pair[0] < pair[1])
        );
        assert!(node.host.memory_bytes > 0);
        assert!(
            node.host
                .probe_executable_sha256
                .windows(2)
                .all(|pair| pair[0] < pair[1])
        );
        assert!(
            node.host
                .probe_executable_sha256
                .iter()
                .all(|value| valid_sha256(value))
        );
        match node.operating_system.as_str() {
            "linux" => {
                assert!(node.host.windows_power_scheme_guid.is_none());
                assert!(node.host.probe_executable_sha256.is_empty());
                assert!(
                    node.host
                        .scaling_governor
                        .as_deref()
                        .is_some_and(|value| !value.is_empty())
                );
                let siblings = node
                    .host
                    .process_physical_core_logical_cpus
                    .as_ref()
                    .expect("Golden-4 Linux worker exposes physical-core siblings");
                assert!(!siblings.is_empty());
                assert!(siblings.windows(2).all(|pair| pair[0] < pair[1]));
                assert!(
                    node.host
                        .process_logical_cpu_affinity
                        .iter()
                        .all(|cpu| siblings.contains(cpu))
                );
            }
            "windows" => {
                assert!(node.host.scaling_governor.is_none());
                assert!(node.host.energy_performance_preference.is_none());
                assert!(node.host.platform_profile.is_none());
                assert!(node.host.process_physical_core_logical_cpus.is_none());
                assert!(
                    node.host
                        .windows_power_scheme_guid
                        .as_deref()
                        .is_some_and(valid_guid)
                );
                assert_eq!(node.host.probe_executable_sha256.len(), 2);
            }
            _ => panic!("Golden-4 node OS is outside Linux/Windows"),
        }
        assert!(node.concurrency > 0);
    }
    assert_eq!(operating_systems, BTreeSet::from(["linux", "windows"]));
    let linux_node = value
        .nodes
        .iter()
        .find(|node| node.operating_system == "linux")
        .expect("Golden-4 has one Linux node");
    assert_eq!(
        value.authority_placement.host_name, linux_node.host.host_name,
        "Golden-4 Linux authority and worker are placement-isolated processes on one host"
    );
    assert!(
        authority_physical_cpus
            .iter()
            .all(|cpu| !linux_node.host.process_logical_cpu_affinity.contains(cpu)),
        "Golden-4 authority and Linux worker affinities must be disjoint"
    );
    worker_ids
}

fn validate_pair(
    pair: &Golden4PairEvidence,
    expected_ordinal: u32,
    expected_order: &str,
    graph_fingerprint: &str,
    workers: &BTreeSet<String>,
    workloads: &BTreeMap<u32, &Golden4WorkloadEvidence>,
    capture_commit: &str,
) -> f64 {
    assert_eq!(pair.ordinal, expected_ordinal);
    assert_eq!(pair.execution_order, expected_order);
    assert_eq!(pair.pre_lease_graph_fingerprint, graph_fingerprint);
    assert!(valid_sha256(&pair.pre_lease_graph_fingerprint));
    assert_eq!(pair.request.format_version, FORMAT_VERSION);
    assert_eq!(pair.request.capture_commit, capture_commit);
    assert_eq!(pair.request.ordinal, expected_ordinal);
    assert_eq!(pair.request.execution_order, expected_order);
    assert_eq!(pair.request.pre_lease_graph_fingerprint, graph_fingerprint);
    assert_eq!(pair.request_sha256, file_sha256(&pair.request));
    assert_eq!(pair.preflight.format_version, FORMAT_VERSION);
    assert_eq!(pair.preflight.capture_commit, capture_commit);
    assert_eq!(pair.preflight.ordinal, expected_ordinal);
    assert_eq!(pair.preflight.execution_order, expected_order);
    assert_eq!(pair.preflight.request_sha256, pair.request_sha256);
    assert_eq!(
        pair.preflight.first_phase,
        if expected_order == "offline_then_distributed" {
            "offline"
        } else {
            assert_eq!(expected_order, "distributed_then_offline");
            "distributed"
        }
    );
    assert_eq!(pair.preflight_sha256, file_sha256(&pair.preflight));
    assert_eq!(pair.offline_node_timings.len(), 2);
    assert!(
        pair.offline_node_timings
            .windows(2)
            .all(|timings| { timings[0].worker_id < timings[1].worker_id })
    );
    assert_eq!(
        pair.offline_node_timings
            .iter()
            .map(|timing| timing.worker_id.clone())
            .collect::<BTreeSet<_>>(),
        *workers
    );
    assert!(
        pair.offline_node_timings
            .iter()
            .all(|timing| timing.duration_micros > 0)
    );
    assert_eq!(
        pair.offline_makespan_micros,
        pair.offline_node_timings
            .iter()
            .map(|timing| timing.duration_micros)
            .max()
            .unwrap()
    );
    assert!(pair.first_lease_tick_micros > 0);
    assert!(pair.final_receipt_tick_micros > pair.first_lease_tick_micros);
    assert_eq!(
        pair.distributed_makespan_micros,
        pair.final_receipt_tick_micros - pair.first_lease_tick_micros
    );
    let overhead = pair
        .distributed_makespan_micros
        .saturating_sub(pair.offline_makespan_micros) as f64
        / pair.offline_makespan_micros as f64;
    assert_eq!(pair.overhead_ratio.to_bits(), overhead.to_bits());
    assert_eq!(pair.retries, 0);
    assert_eq!(pair.timeouts, 0);
    assert_eq!(pair.cache_misses, 0);
    assert_eq!(pair.mismatches, 0);
    assert_eq!(pair.phases.len(), 2);
    assert!(
        pair.phases
            .windows(2)
            .all(|phases| phases[0].worker_id < phases[1].worker_id)
    );
    assert_eq!(
        pair.phases
            .iter()
            .map(|phase| phase.worker_id.clone())
            .collect::<BTreeSet<_>>(),
        *workers
    );
    let receipt_roster = receipt_roster_sha256(&pair.receipts);
    for phase in &pair.phases {
        let binding = pair
            .request
            .node_bindings
            .iter()
            .find(|binding| binding.worker_id == phase.worker_id)
            .expect("Golden-4 phase has one immutable node binding");
        assert_eq!(phase.ready_sha256, file_sha256(&phase.ready));
        assert_eq!(
            phase.preflight_ready_sha256,
            file_sha256(&phase.preflight_ready)
        );
        assert_eq!(phase.release_sha256, file_sha256(&phase.release));
        assert_eq!(phase.worker_id, phase.ready.worker_id);
        assert_eq!(phase.worker_id, phase.preflight_ready.worker_id);
        assert_eq!(phase.worker_id, phase.release.worker_id);
        assert_eq!(phase.ready.capture_commit, capture_commit);
        assert_eq!(phase.preflight_ready.format_version, FORMAT_VERSION);
        assert_eq!(phase.preflight_ready.capture_commit, capture_commit);
        assert_eq!(phase.release.capture_commit, capture_commit);
        assert_eq!(phase.ready.run_challenge, pair.request.run_challenge);
        assert_eq!(
            phase.preflight_ready.run_challenge,
            pair.request.run_challenge
        );
        assert_eq!(phase.release.run_challenge, pair.request.run_challenge);
        assert_eq!(phase.ready.session_id, binding.session_id);
        assert_eq!(phase.preflight_ready.session_id, binding.session_id);
        assert_eq!(phase.release.session_id, binding.session_id);
        assert_eq!(phase.ready.plan_sha256, binding.plan_sha256);
        assert_eq!(phase.preflight_ready.plan_sha256, binding.plan_sha256);
        assert_eq!(phase.release.plan_sha256, binding.plan_sha256);
        assert_eq!(phase.ready.binary_sha256, binding.binary_sha256);
        assert_eq!(phase.ready.ordinal, expected_ordinal);
        assert_eq!(phase.preflight_ready.ordinal, expected_ordinal);
        assert_eq!(phase.release.ordinal, expected_ordinal);
        assert_eq!(phase.ready.execution_order, expected_order);
        assert_eq!(phase.release.execution_order, expected_order);
        assert_eq!(phase.ready.request_sha256, pair.request_sha256);
        assert_eq!(phase.preflight_ready.request_sha256, pair.request_sha256);
        assert_eq!(
            phase.preflight_ready.preflight_sha256,
            pair.preflight_sha256
        );
        assert_eq!(
            phase.preflight_ready.host_attestation,
            phase.ready.host_attestation
        );
        assert!(phase.ready.verified_cache_descriptors > 0);
        assert_eq!(phase.release.phase, "offline");
        assert_eq!(phase.release.preflight_sha256, pair.preflight_sha256);
        if expected_order == "distributed_then_offline" {
            let distributed_release = phase
                .distributed_release
                .as_ref()
                .expect("distributed-first phase has an immutable release");
            let distributed_ready = phase
                .distributed_ready
                .as_ref()
                .expect("distributed-first phase has a node Ready acknowledgement");
            assert_eq!(
                phase.distributed_release_sha256.as_deref(),
                Some(file_sha256(distributed_release).as_str())
            );
            assert_eq!(
                phase.distributed_ready_sha256.as_deref(),
                Some(file_sha256(distributed_ready).as_str())
            );
            assert_eq!(distributed_release.format_version, FORMAT_VERSION);
            assert_eq!(distributed_ready.format_version, FORMAT_VERSION);
            assert_eq!(distributed_release.phase, "distributed");
            assert_eq!(distributed_ready.phase, "distributed");
            assert_eq!(distributed_release.worker_id, phase.worker_id);
            assert_eq!(distributed_ready.worker_id, phase.worker_id);
            assert_eq!(distributed_release.capture_commit, capture_commit);
            assert_eq!(distributed_ready.capture_commit, capture_commit);
            assert_eq!(
                distributed_release.run_challenge,
                pair.request.run_challenge
            );
            assert_eq!(distributed_ready.run_challenge, pair.request.run_challenge);
            assert_eq!(distributed_release.session_id, binding.session_id);
            assert_eq!(distributed_ready.session_id, binding.session_id);
            assert_eq!(distributed_release.plan_sha256, binding.plan_sha256);
            assert_eq!(distributed_ready.plan_sha256, binding.plan_sha256);
            assert_eq!(distributed_release.ordinal, expected_ordinal);
            assert_eq!(distributed_ready.ordinal, expected_ordinal);
            assert_eq!(distributed_release.request_sha256, pair.request_sha256);
            assert_eq!(distributed_ready.request_sha256, pair.request_sha256);
            assert_eq!(distributed_release.preflight_sha256, pair.preflight_sha256);
            assert_eq!(distributed_ready.preflight_sha256, pair.preflight_sha256);
            assert_eq!(
                distributed_ready.distributed_release_sha256,
                file_sha256(distributed_release)
            );
            assert_eq!(
                distributed_ready.host_attestation,
                phase.ready.host_attestation
            );
            assert_eq!(
                phase.release.distributed_receipt_roster_sha256.as_deref(),
                Some(receipt_roster.as_str())
            );
        } else {
            assert!(phase.distributed_release.is_none());
            assert!(phase.distributed_release_sha256.is_none());
            assert!(phase.distributed_ready.is_none());
            assert!(phase.distributed_ready_sha256.is_none());
            assert!(phase.release.distributed_receipt_roster_sha256.is_none());
        }
    }
    assert_eq!(
        pair.preflight.ready_roster,
        pair.phases
            .iter()
            .map(|phase| Golden4ReadyDigest {
                worker_id: phase.worker_id.clone(),
                ready_sha256: phase.ready_sha256.clone(),
            })
            .collect::<Vec<_>>()
    );
    assert_eq!(pair.receipts.len(), REPLICATION_COUNT);
    assert!(
        pair.receipts
            .windows(2)
            .all(|receipts| receipts[0].ordinal < receipts[1].ordinal)
    );
    let mut receipt_ids = BTreeSet::new();
    let mut result_payload = None;
    for receipt in &pair.receipts {
        let workload = workloads
            .get(&receipt.ordinal)
            .expect("receipt ordinal belongs to the golden workload");
        assert_eq!(receipt.worker_id, workload.assigned_worker_id);
        assert_eq!(receipt.semantic_owner_id, workload.semantic_owner_id);
        assert_eq!(
            receipt.semantic_owner_sha256,
            workload.semantic_owner_sha256
        );
        assert!(valid_sha256(&receipt.receipt_id));
        assert!(valid_sha256(&receipt.semantic_owner_id));
        assert!(valid_sha256(&receipt.semantic_owner_sha256));
        assert_eq!(receipt.result_payload.format_version, FORMAT_VERSION);
        assert_eq!(
            receipt.result_payload.media_type,
            ResearchTransferMediaType::MineDiscoveryResult
        );
        assert_eq!(receipt.result_payload.sha256, receipt.semantic_owner_sha256);
        assert!(receipt.result_payload.byte_len > 0);
        if let Some(expected) = result_payload.as_ref() {
            assert_eq!(expected, &receipt.result_payload);
        } else {
            result_payload = Some(receipt.result_payload.clone());
        }
        assert!(receipt_ids.insert(receipt.receipt_id.as_str()));
    }
    overhead
}

fn globally_disjoint_receipt_graph(batches: &[&[Golden4ResultReceiptEvidence]]) -> bool {
    let mut wave_ids = BTreeSet::new();
    let mut wave_sequences = BTreeSet::new();
    let mut task_ids = BTreeSet::new();
    let mut checkpoint_ids = BTreeSet::new();
    let mut receipt_ids = BTreeSet::new();
    let mut previous_wave_sequence = None;
    for batch in batches {
        if batch.len() != REPLICATION_COUNT
            || !batch
                .windows(2)
                .all(|pair| pair[0].ordinal < pair[1].ordinal)
        {
            return false;
        }
        for receipt in *batch {
            let expected_checkpoint_id = golden_hash(
                b"alfars.research-task-checkpoint\0",
                &(
                    receipt.task_id.as_str(),
                    receipt.checkpoint_sequence,
                    receipt.task_fingerprint.as_str(),
                    receipt.checkpoint_payload.sha256.as_str(),
                    receipt.worker_session_id.as_str(),
                    receipt.fencing_epoch,
                ),
            );
            let expected_receipt_id = golden_hash(
                b"alfars.research-task-result-receipt\0",
                &(
                    receipt.task_id.as_str(),
                    receipt.task_fingerprint.as_str(),
                    receipt.semantic_owner_id.as_str(),
                    receipt.semantic_owner_sha256.as_str(),
                    receipt.worker_session_id.as_str(),
                    receipt.fencing_epoch,
                ),
            );
            if !valid_sha256(&receipt.wave_id)
                || !valid_sha256(&receipt.task_id)
                || !valid_sha256(&receipt.task_fingerprint)
                || !valid_sha256(&receipt.worker_id)
                || !valid_sha256(&receipt.worker_session_id)
                || !valid_sha256(&receipt.checkpoint_id)
                || receipt.checkpoint_payload.format_version != FORMAT_VERSION
                || receipt.checkpoint_payload.media_type
                    != ResearchTransferMediaType::MineDiscoveryCheckpoint
                || receipt.checkpoint_payload.byte_len == 0
                || !valid_sha256(&receipt.checkpoint_payload.sha256)
                || !valid_sha256(&receipt.receipt_id)
                || receipt.checkpoint_id != expected_checkpoint_id
                || receipt.receipt_id != expected_receipt_id
                || receipt.coordinator_generation == 0
                || receipt.fencing_epoch != 1
                || receipt.checkpoint_sequence == 0
                || receipt.checkpoint_committed_at_micros == 0
                || receipt.receipt_committed_at_micros == 0
                || receipt.checkpoint_committed_at_micros > receipt.receipt_committed_at_micros
                || receipt.result_payload.format_version != FORMAT_VERSION
                || receipt.result_payload.media_type
                    != ResearchTransferMediaType::MineDiscoveryResult
                || receipt.result_payload.byte_len == 0
                || !valid_sha256(&receipt.result_payload.sha256)
                || previous_wave_sequence.is_some_and(|previous| receipt.wave_sequence <= previous)
                || !wave_ids.insert(receipt.wave_id.as_str())
                || !wave_sequences.insert(receipt.wave_sequence)
                || !task_ids.insert(receipt.task_id.as_str())
                || !checkpoint_ids.insert(receipt.checkpoint_id.as_str())
                || !receipt_ids.insert(receipt.receipt_id.as_str())
            {
                return false;
            }
            previous_wave_sequence = Some(receipt.wave_sequence);
        }
    }
    true
}

fn validate_golden(value: &Golden4PilotEvidence) {
    assert_eq!(value.format_version, FORMAT_VERSION);
    assert!(!value.captured_at_utc.is_empty());
    assert!(valid_git_hash(&value.capture_commit));
    assert!(valid_sha256(&value.run_challenge));
    for fingerprint in [
        value.snapshot_id.as_str(),
        value.snapshot_manifest_sha256.as_str(),
        value.mine_request_fingerprint.as_str(),
        value.profile_fingerprint.as_str(),
        value.wave_spec_fingerprint.as_str(),
        value.corpus_fingerprint.as_str(),
    ] {
        assert!(valid_sha256(fingerprint));
    }
    assert!(!value.snapshot_member_sha256.is_empty());
    assert!(
        value
            .snapshot_member_sha256
            .windows(2)
            .all(|pair| pair[0] < pair[1])
    );
    assert!(
        value
            .snapshot_member_sha256
            .iter()
            .all(|hash| valid_sha256(hash))
    );
    assert_eq!(value.replication_count, REPLICATION_COUNT);
    let request = alfars_mine::MineRunRequest::decode_canonical(&value.mine_request_bytes)
        .expect("Golden-4 Mine request owner decodes exactly");
    assert_eq!(
        request.encode_canonical().unwrap(),
        value.mine_request_bytes
    );
    assert_eq!(
        request.deterministic_fingerprint().unwrap(),
        value.mine_request_fingerprint
    );
    let profile: FactorResearchProfile = serde_json::from_slice(&value.profile_bytes)
        .expect("Golden-4 profile owner decodes exactly");
    profile
        .validate()
        .expect("Golden-4 profile owner validates");
    assert_eq!(
        canonical_owner_bytes(&profile, "Golden-4 profile"),
        value.profile_bytes
    );
    assert_eq!(profile.deterministic_fingerprint, value.profile_fingerprint);
    let spec: MiningWaveSpec = serde_json::from_slice(&value.wave_spec_bytes)
        .expect("Golden-4 wave spec owner decodes exactly");
    spec.validate().expect("Golden-4 wave spec owner validates");
    assert_eq!(
        canonical_owner_bytes(&spec, "Golden-4 wave spec"),
        value.wave_spec_bytes
    );
    assert_eq!(spec.spec_id.as_str(), value.wave_spec_fingerprint);
    assert_eq!(spec.profile, profile);
    assert_eq!(spec.data_snapshot_id.as_str(), value.snapshot_id);
    assert_eq!(spec.discovery_requests, [request]);
    assert_eq!(spec.profile.folds.len(), 1);
    assert_eq!(spec.discovery_requests.len(), 1);
    let fold = &spec.profile.folds[0];
    assert_eq!(
        fold.train.start.date(),
        spec.discovery_requests[0].train.start
    );
    assert_eq!(fold.train.end.date(), spec.discovery_requests[0].train.end);
    assert_eq!(
        fold.validation.start.date(),
        spec.discovery_requests[0].validation.start
    );
    assert_eq!(
        fold.validation.end.date(),
        spec.discovery_requests[0].validation.end
    );
    assert!(spec.profile.final_holdout.start > fold.validation.end.date());
    assert_eq!(
        value.corpus_fingerprint,
        recompute_corpus_fingerprint(value)
    );

    let workers = validate_node_roster(value);
    let parity = &value.parity;
    assert!(valid_sha256(&parity.task_fingerprint));
    assert_eq!(parity.serial_owner_id, parity.linux_owner_id);
    assert_eq!(parity.serial_owner_id, parity.windows_owner_id);
    assert_eq!(parity.serial_owner_sha256, parity.linux_owner_sha256);
    assert_eq!(parity.serial_owner_sha256, parity.windows_owner_sha256);
    assert!(valid_sha256(&parity.serial_owner_id));
    assert!(valid_sha256(&parity.serial_owner_sha256));
    let request = &spec.discovery_requests[0];
    let request_bytes = request.encode_canonical().unwrap();
    let request_owner = ResearchTaskInputOwner {
        kind: ResearchTaskInputKind::MineRun,
        owner_id: value.mine_request_fingerprint.clone(),
        owner_sha256: format!("{:x}", Sha256::digest(&request_bytes)),
    };
    let snapshot_owner = ResearchTaskInputOwner {
        kind: ResearchTaskInputKind::DataSnapshot,
        owner_id: value.snapshot_id.clone(),
        owner_sha256: value.snapshot_manifest_sha256.clone(),
    };
    let permitted_date_images = vec![
        alfars_data::legacy::research::MiningDateImage {
            role: alfars_data::legacy::research::MiningDateImageRole::Train,
            fold_ordinal: Some(0),
            range: request.train,
        },
        alfars_data::legacy::research::MiningDateImage {
            role: alfars_data::legacy::research::MiningDateImageRole::Validation,
            fold_ordinal: Some(0),
            range: request.validation,
        },
    ];

    assert_eq!(value.workloads.len(), REPLICATION_COUNT);
    let workloads = value
        .workloads
        .iter()
        .map(|workload| (workload.ordinal, workload))
        .collect::<BTreeMap<_, _>>();
    assert_eq!(workloads.len(), REPLICATION_COUNT);
    let mut assigned_counts = BTreeMap::<String, usize>::new();
    for ordinal in 0..REPLICATION_COUNT {
        let workload = workloads
            .get(&(ordinal as u32))
            .expect("Golden-4 ordinals are exactly 0..31");
        assert!(valid_sha256(&workload.workload_fingerprint));
        assert_eq!(workload.owner.kind, ResearchTaskKind::DiscoveryFold);
        assert_eq!(workload.owner.data_snapshot_id, spec.data_snapshot_id);
        assert_eq!(workload.owner.data_manifest.format_version, FORMAT_VERSION);
        assert_eq!(
            workload.owner.data_manifest.media_type,
            ResearchTransferMediaType::DataSnapshotManifest
        );
        assert_eq!(
            workload.owner.data_manifest.sha256,
            value.snapshot_manifest_sha256
        );
        assert_eq!(workload.owner.permitted_date_images, permitted_date_images);
        assert_eq!(
            workload.owner.input_owners,
            [snapshot_owner.clone(), request_owner.clone()]
        );
        assert_eq!(workload.owner.limits, spec.limits);
        assert_eq!(
            workload.owner.deterministic_seed,
            workload.deterministic_seed
        );
        assert_eq!(
            workload.workload_fingerprint,
            recompute_workload_fingerprint(workload.ordinal, &workload.owner)
        );
        let task_fingerprint = super::research::mine_semantic_task_fingerprint(
            &spec.data_snapshot_id,
            0,
            &value.mine_request_fingerprint,
            workload.deterministic_seed,
            spec.limits.max_task_allocation_bytes,
        )
        .expect("Golden-4 semantic Mine task owner recomputes");
        assert_eq!(parity.task_fingerprint, task_fingerprint);
        let payload = alfars_mine::DistributedMineDiscoveryPayload {
            format_version: FORMAT_VERSION,
            request: request.clone(),
            request_ordinal: 0,
            task_fingerprint,
            deterministic_seed: workload.deterministic_seed,
            max_task_allocation_bytes: spec.limits.max_task_allocation_bytes,
        };
        let payload_bytes = payload.encode_canonical().unwrap();
        assert_eq!(workload.owner.payload.format_version, FORMAT_VERSION);
        assert_eq!(
            workload.owner.payload.media_type,
            ResearchTransferMediaType::MineDiscoveryPayload
        );
        assert_eq!(
            workload.owner.payload.sha256,
            format!("{:x}", Sha256::digest(&payload_bytes))
        );
        assert_eq!(
            workload.owner.payload.byte_len,
            u64::try_from(payload_bytes.len()).unwrap()
        );
        assert_eq!(workload.semantic_owner_id, parity.serial_owner_id);
        assert_eq!(workload.semantic_owner_sha256, parity.serial_owner_sha256);
        assert!(valid_sha256(&workload.semantic_owner_id));
        assert!(valid_sha256(&workload.semantic_owner_sha256));
        assert!(workers.contains(&workload.assigned_worker_id));
        *assigned_counts
            .entry(workload.assigned_worker_id.clone())
            .or_default() += 1;
    }
    assert_eq!(assigned_counts.len(), 2);
    assert!(assigned_counts.values().all(|count| *count > 0));

    let graph_fingerprint =
        recompute_pre_lease_graph_fingerprint(&value.corpus_fingerprint, &value.workloads);
    assert!(valid_sha256(&value.cold_operational_graph_fingerprint));
    assert_eq!(value.cold_receipts.len(), REPLICATION_COUNT);
    let mut cold_result_payload = None;
    for receipt in &value.cold_receipts {
        let workload = workloads
            .get(&receipt.ordinal)
            .expect("Golden-4 cold receipt belongs to the fixed workload roster");
        assert_eq!(receipt.worker_id, workload.assigned_worker_id);
        assert_eq!(receipt.semantic_owner_id, workload.semantic_owner_id);
        assert_eq!(
            receipt.semantic_owner_sha256,
            workload.semantic_owner_sha256
        );
        assert_eq!(receipt.result_payload.format_version, FORMAT_VERSION);
        assert_eq!(
            receipt.result_payload.media_type,
            ResearchTransferMediaType::MineDiscoveryResult
        );
        assert_eq!(receipt.result_payload.sha256, receipt.semantic_owner_sha256);
        assert!(receipt.result_payload.byte_len > 0);
        if let Some(expected) = cold_result_payload.as_ref() {
            assert_eq!(expected, &receipt.result_payload);
        } else {
            cold_result_payload = Some(receipt.result_payload.clone());
        }
    }
    assert_eq!(
        value.cold_operational_graph_fingerprint,
        operational_receipt_graph_fingerprint(&value.cold_receipts)
    );
    let mut operational_graphs =
        BTreeSet::from([value.cold_operational_graph_fingerprint.as_str()]);
    let mut predecessor_request_sha256 = None;
    let frozen_timeout_micros = value
        .untimed_warmup
        .offline_makespan_micros
        .max(value.untimed_warmup.distributed_makespan_micros)
        .checked_mul(3)
        .expect("Golden-4 frozen warmup-derived cap fits u64");
    assert!(frozen_timeout_micros > 0);
    let mut stable_node_bindings = None;
    for pair in std::iter::once(&value.untimed_warmup).chain(&value.trials) {
        assert_eq!(pair.request.run_challenge, value.run_challenge);
        assert_eq!(pair.preflight.run_challenge, value.run_challenge);
        assert!(valid_sha256(&pair.request.operational_graph_fingerprint));
        assert_eq!(
            pair.request.operational_graph_fingerprint,
            operational_receipt_graph_fingerprint(&pair.receipts)
        );
        assert!(operational_graphs.insert(&pair.request.operational_graph_fingerprint));
        assert_eq!(
            pair.request.cold_receipt_roster_sha256,
            receipt_roster_sha256(&value.cold_receipts)
        );
        assert_eq!(
            pair.request.predecessor_request_sha256,
            predecessor_request_sha256
        );
        predecessor_request_sha256 = Some(pair.request_sha256.clone());
        assert_eq!(pair.request.node_bindings.len(), 2);
        assert!(
            pair.request
                .node_bindings
                .windows(2)
                .all(|bindings| bindings[0].worker_id < bindings[1].worker_id)
        );
        assert_eq!(
            pair.request
                .node_bindings
                .iter()
                .map(|binding| binding.worker_id.clone())
                .collect::<BTreeSet<_>>(),
            workers
        );
        assert!(pair.request.node_bindings.iter().all(|binding| {
            valid_sha256(&binding.worker_id)
                && valid_sha256(&binding.session_id)
                && valid_sha256(&binding.plan_sha256)
                && valid_sha256(&binding.binary_sha256)
                && binding.coordinator_generation > 0
        }));
        if let Some(expected) = stable_node_bindings.as_ref() {
            assert_eq!(&pair.request.node_bindings, expected);
        } else {
            assert_eq!(
                pair.request
                    .node_bindings
                    .iter()
                    .map(|binding| binding.session_id.as_str())
                    .collect::<BTreeSet<_>>()
                    .len(),
                2
            );
            assert_eq!(
                pair.request
                    .node_bindings
                    .iter()
                    .map(|binding| binding.coordinator_generation)
                    .collect::<BTreeSet<_>>()
                    .len(),
                1
            );
            stable_node_bindings = Some(pair.request.node_bindings.clone());
        }
        if pair.ordinal == 0 {
            assert!(pair.request.frozen_timeout_micros.is_none());
        } else {
            let limit = pair
                .request
                .frozen_timeout_micros
                .expect("Golden-4 timed trial has one frozen warmup cap");
            assert_eq!(limit, frozen_timeout_micros);
            assert!(pair.offline_makespan_micros <= limit);
            assert!(pair.distributed_makespan_micros <= limit);
        }
        for phase in &pair.phases {
            assert_eq!(phase.ready.format_version, FORMAT_VERSION);
            assert_eq!(phase.release.format_version, FORMAT_VERSION);
            assert_eq!(phase.ready.run_challenge, value.run_challenge);
            assert_eq!(phase.release.run_challenge, value.run_challenge);
            assert_eq!(phase.ready.session_id, phase.release.session_id);
            assert_eq!(phase.ready.plan_sha256, phase.release.plan_sha256);
            assert_eq!(phase.ready.binary_sha256.as_str(), {
                pair.request
                    .node_bindings
                    .iter()
                    .find(|binding| binding.worker_id == phase.worker_id)
                    .unwrap()
                    .binary_sha256
                    .as_str()
            });
            assert_eq!(phase.ready.host_attestation.format_version, FORMAT_VERSION);
        }
    }
    let receipt_batches = std::iter::once(value.cold_receipts.as_slice())
        .chain(std::iter::once(value.untimed_warmup.receipts.as_slice()))
        .chain(value.trials.iter().map(|pair| pair.receipts.as_slice()))
        .collect::<Vec<_>>();
    assert!(globally_disjoint_receipt_graph(&receipt_batches));
    let bindings = stable_node_bindings
        .expect("Golden-4 warmup fixes the immutable worker session roster")
        .into_iter()
        .map(|binding| (binding.worker_id.clone(), binding))
        .collect::<BTreeMap<_, _>>();
    assert!(value.nodes.iter().all(|node| {
        bindings
            .get(&node.worker_id)
            .is_some_and(|binding| binding.binary_sha256 == node.binary_sha256)
    }));
    assert!(
        receipt_batches
            .iter()
            .flat_map(|batch| *batch)
            .all(|receipt| {
                bindings.get(&receipt.worker_id).is_some_and(|binding| {
                    receipt.worker_session_id == binding.session_id
                        && receipt.coordinator_generation == binding.coordinator_generation
                })
            })
    );
    let canonical_result_payload = value
        .untimed_warmup
        .receipts
        .first()
        .expect("Golden-4 warmup has a durable result")
        .result_payload
        .clone();
    assert_eq!(
        cold_result_payload.expect("Golden-4 cold result owner exists"),
        canonical_result_payload
    );
    assert!(
        std::iter::once(&value.untimed_warmup)
            .chain(&value.trials)
            .flat_map(|pair| &pair.receipts)
            .all(|receipt| receipt.result_payload == canonical_result_payload)
    );
    validate_pair(
        &value.untimed_warmup,
        0,
        "offline_then_distributed",
        &graph_fingerprint,
        &workers,
        &workloads,
        &value.capture_commit,
    );
    assert_eq!(value.trials.len(), TRIAL_COUNT);
    let mut ratios = Vec::with_capacity(TRIAL_COUNT);
    for (index, trial) in value.trials.iter().enumerate() {
        let ordinal = u32::try_from(index + 1).unwrap();
        let order = if ordinal % 2 == 1 {
            "offline_then_distributed"
        } else {
            "distributed_then_offline"
        };
        ratios.push(validate_pair(
            trial,
            ordinal,
            order,
            &graph_fingerprint,
            &workers,
            &workloads,
            &value.capture_commit,
        ));
    }
    ratios.sort_by(f64::total_cmp);
    assert_eq!(value.median_overhead_ratio.to_bits(), ratios[3].to_bits());
    assert!(value.median_overhead_ratio <= MAX_OVERHEAD_RATIO);

    assert_eq!(value.cold_transfer.len(), 2);
    assert_eq!(
        value
            .cold_transfer
            .iter()
            .map(|entry| entry.worker_id.clone())
            .collect::<BTreeSet<_>>(),
        workers
    );
    assert!(
        value
            .cold_transfer
            .iter()
            .all(|entry| entry.bytes > 0 && entry.duration_micros > 0)
    );
    assert_eq!(
        value.factor_attempt_count_before, value.factor_attempt_count_after,
        "Golden-4 performance waves must add zero FactorWarehouse attempts/N"
    );
    assert_eq!(value.drain.len(), 2);
    assert_eq!(
        value
            .drain
            .iter()
            .map(|entry| entry.worker_id.clone())
            .collect::<BTreeSet<_>>(),
        workers
    );
    assert!(value.drain.iter().all(|entry| {
        bindings
            .get(&entry.worker_id)
            .is_some_and(|binding| binding.session_id == entry.session_id)
            && entry.state == "offline"
            && entry.active_task_count == 0
            && entry.process_exit_code == 0
    }));
}

#[cfg(target_os = "linux")]
fn required_absolute_file(name: &str) -> PathBuf {
    let path = PathBuf::from(required_env(name));
    assert!(path.is_absolute(), "{name} must be absolute");
    assert!(path.is_file(), "{name} must identify an existing file");
    path
}

#[cfg(target_os = "linux")]
fn required_empty_directory(name: &str) -> PathBuf {
    let path = PathBuf::from(required_env(name));
    assert!(path.is_absolute(), "{name} must be absolute");
    assert!(
        path.is_dir(),
        "{name} must identify a caller-created directory"
    );
    assert!(
        fs::read_dir(&path)
            .unwrap_or_else(|error| panic!("{name} is unreadable: {error}"))
            .next()
            .is_none(),
        "{name} must be empty before capture"
    );
    path
}

#[cfg(target_os = "linux")]
fn required_node_control_root(name: &str) -> PathBuf {
    let root = required_empty_directory(name);
    use std::os::unix::fs::DirBuilderExt;
    for child in [
        "requests",
        "ready",
        "preflight",
        "preflight_ready",
        "distributed_release",
        "distributed_ready",
        "releases",
        "offline",
        "finalize",
        "captures",
    ] {
        fs::DirBuilder::new()
            .mode(0o700)
            .create(root.join(child))
            .unwrap_or_else(|error| panic!("{name} layout creation failed: {error}"));
    }
    root
}

#[cfg(target_os = "linux")]
fn authority_workloads(
    batch: &Golden4PreparedBatch,
    completed: &Golden4CompletedBatch,
) -> Vec<Golden4WorkloadEvidence> {
    let receipts = completed
        .receipts
        .iter()
        .map(|receipt| (receipt.ordinal, receipt))
        .collect::<BTreeMap<_, _>>();
    assert_eq!(receipts.len(), REPLICATION_COUNT);
    let mut workloads = batch
        .envelopes
        .iter()
        .map(|(ordinal, envelope, worker_id)| {
            let receipt = receipts
                .get(ordinal)
                .expect("Golden-4 cold result covers every workload");
            assert_eq!(receipt.worker_id, worker_id.as_str());
            let owner = workload_owner(envelope);
            Golden4WorkloadEvidence {
                ordinal: *ordinal,
                workload_fingerprint: recompute_workload_fingerprint(*ordinal, &owner),
                owner,
                deterministic_seed: envelope.deterministic_seed,
                assigned_worker_id: worker_id.as_str().into(),
                semantic_owner_id: receipt.semantic_owner_id.clone(),
                semantic_owner_sha256: receipt.semantic_owner_sha256.clone(),
            }
        })
        .collect::<Vec<_>>();
    workloads.sort_unstable_by_key(|workload| workload.ordinal);
    assert_eq!(workloads.len(), REPLICATION_COUNT);
    assert!(
        workloads
            .windows(2)
            .all(|pair| pair[0].ordinal < pair[1].ordinal)
    );
    workloads
}

#[cfg(target_os = "linux")]
fn authority_batch_capture(
    handshake: &Golden4BatchHandshake,
    first_lease_tick_micros: u64,
    completed: &Golden4CompletedBatch,
    cache_misses: u32,
) -> Golden4AuthorityBatchCapture {
    assert!(first_lease_tick_micros > 0);
    assert!(completed.final_tick_micros > first_lease_tick_micros);
    Golden4AuthorityBatchCapture {
        ordinal: handshake.request.ordinal,
        execution_order: handshake.request.execution_order.clone(),
        pre_lease_graph_fingerprint: handshake.request.pre_lease_graph_fingerprint.clone(),
        request: handshake.request.clone(),
        request_sha256: handshake.request_sha256.clone(),
        preflight: handshake.preflight.clone(),
        preflight_sha256: handshake.preflight_sha256.clone(),
        first_lease_tick_micros,
        final_receipt_tick_micros: completed.final_tick_micros,
        receipts: completed.receipts.clone(),
        retries: completed.retries,
        timeouts: 0,
        cache_misses,
        mismatches: completed.mismatches,
    }
}

#[cfg(target_os = "linux")]
fn node_capture_makespan(captures: &[Golden4NodeCapture; 2]) -> u64 {
    captures
        .iter()
        .map(|capture| {
            assert_eq!(capture.batches.len(), 1);
            capture.batches[0].duration_micros
        })
        .max()
        .expect("Golden-4 has two offline captures")
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "operator-run on the immutable Linux authority with two authentic workers"]
fn capture_distributed_mining_golden4_authority() {
    let config_path = required_absolute_file("ALFARS_GOLDEN4_COORDINATOR_CONFIG");
    let limits_path = required_absolute_file("ALFARS_GOLDEN4_LIMITS");
    let universe_path = required_absolute_file("ALFARS_GOLDEN4_UNIVERSE_DECL");
    let control_dir = required_empty_directory("ALFARS_GOLDEN4_CONTROL_DIR");
    let linux_control_root = required_node_control_root("ALFARS_GOLDEN4_LINUX_CONTROL_ROOT");
    let windows_control_root = required_node_control_root("ALFARS_GOLDEN4_WINDOWS_CONTROL_ROOT");
    let exit_dir = required_empty_directory("ALFARS_GOLDEN4_EXIT_DIR");
    let exchange_directories = [
        &control_dir,
        &linux_control_root,
        &windows_control_root,
        &exit_dir,
    ];
    for (index, left) in exchange_directories.iter().enumerate() {
        for right in &exchange_directories[index + 1..] {
            assert!(
                !left.starts_with(right) && !right.starts_with(left),
                "Golden-4 exchange directories must be pairwise disjoint"
            );
        }
    }
    let output_path = PathBuf::from(required_env("ALFARS_GOLDEN4_AUTHORITY_OUTPUT"));
    assert!(output_path.is_absolute());
    assert!(!output_path.exists(), "authority output is immutable");
    assert!(output_path.parent().is_some_and(std::path::Path::is_dir));

    let capture_commit = required_env("ALFARS_GOLDEN4_CAPTURE_COMMIT");
    assert!(valid_git_hash(&capture_commit));
    assert_eq!(capture_commit, alfars_core::provenance::git_hash());
    let run_challenge = random_run_challenge();
    assert!(valid_sha256(&run_challenge));
    let captured_at_utc = required_env("ALFARS_GOLDEN4_CAPTURED_AT_UTC");
    assert!(!captured_at_utc.trim().is_empty());
    let dataset = required_env("ALFARS_GOLDEN4_DATASET");
    assert!(!dataset.trim().is_empty());
    let cutoff_micros = required_env("ALFARS_GOLDEN4_CUTOFF_MICROS")
        .parse::<u64>()
        .expect("ALFARS_GOLDEN4_CUTOFF_MICROS is u64");
    assert!(cutoff_micros > 0);
    let operator_timeout_seconds = required_env("ALFARS_GOLDEN4_OPERATOR_TIMEOUT_SECONDS")
        .parse::<u64>()
        .expect("ALFARS_GOLDEN4_OPERATOR_TIMEOUT_SECONDS is u64");
    assert!(operator_timeout_seconds > 0);
    let operator_timeout = std::time::Duration::from_secs(operator_timeout_seconds);
    let authority_placement = probe_authority_placement();

    let limits: DistributedTaskLimits =
        read_canonical_json(&limits_path, "Golden-4 distributed limits");
    limits
        .validate()
        .expect("Golden-4 distributed limits validate");
    assert_eq!(limits.max_wave_tasks, 1);
    assert_eq!(limits.max_workers, 2);
    assert_eq!(limits.max_lease_batch, 1);
    let universe: Golden4UniverseDeclaration =
        read_canonical_json(&universe_path, "Golden-4 universe declaration");
    assert!(!universe.name.trim().is_empty());
    assert!(!universe.base_alias.trim().is_empty());

    let launch = load_distributed_research_config(&config_path)
        .expect("Golden-4 distributed config loads")
        .expect("Golden-4 config binds distributed_research");
    assert_eq!(launch.code_git_hash, capture_commit);
    assert_eq!(launch.credential_roster.len(), 2);
    assert_eq!(launch.allowed_binaries.len(), 2);
    assert_eq!(
        launch
            .allowed_binaries
            .iter()
            .map(|binary| binary.operating_system)
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([
            ResearchWorkerOperatingSystem::Linux,
            ResearchWorkerOperatingSystem::Windows,
        ])
    );
    let data_env = alfars_data::from_config(&config_path)
        .expect("Golden-4 authentic configured Data environment opens");
    let (warehouse_config, profile) = load_factor_warehouse_config(&config_path)
        .expect("Golden-4 factor warehouse config loads")
        .expect("Golden-4 config binds factor_warehouse and its profile");
    {
        use std::os::unix::fs::PermissionsExt;

        let metadata = fs::symlink_metadata(&warehouse_config.root)
            .expect("Golden-4 warehouse root must be caller-created");
        assert!(metadata.is_dir() && !metadata.file_type().is_symlink());
        assert_eq!(metadata.permissions().mode() & 0o777, 0o700);
        for other in [&launch.journal_root, &launch.transfer_root] {
            assert!(
                !warehouse_config.root.starts_with(other)
                    && !other.starts_with(&warehouse_config.root),
                "Golden-4 warehouse, journal, and transfer roots must be disjoint"
            );
        }
    }
    profile
        .validate()
        .expect("Golden-4 configured profile validates");
    assert_eq!(profile.folds.len(), 1);
    assert_eq!(profile.universe, universe.name);
    assert_eq!(
        profile.max_task_allocation_bytes,
        limits.max_task_allocation_bytes as u64
    );
    let fold = &profile.folds[0];
    assert!(profile.final_holdout.start > fold.validation.end.date());
    assert!(profile.final_holdout.start <= profile.final_holdout.end);

    let clock: Box<dyn Clock> = Box::new(SystemClock::new());
    let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle::new(0));
    let mut lab = DistributedLab::from_distributed_config(
        clock,
        launch,
        data_env,
        warehouse_config,
        profile.clone(),
        audit,
    )
    .expect("Golden-4 authority opens from normal config");
    {
        let coordinator = lab
            .distributed_research
            .as_ref()
            .expect("Golden-4 coordinator is bound");
        assert!(coordinator.journal.specs.is_empty());
        assert!(coordinator.journal.waves.is_empty());
        assert!(coordinator.journal.snapshot_descriptors.is_empty());
        assert!(coordinator.journal.task_envelopes.is_empty());
        assert!(coordinator.journal.tasks.is_empty());
        assert!(coordinator.journal.sessions.is_empty());
    }
    lab.set_cutoff(Timestamp::from_micros(cutoff_micros))
        .expect("Golden-4 authority cutoff is adjudicated");
    let definition = lab
        .universe_define(
            &universe.name,
            &universe.base_alias,
            universe.excludes.clone(),
            None,
        )
        .expect("Golden-4 normal named-PIT universe is committed");
    assert_eq!(definition.name, universe.name);
    assert_eq!(definition.base_alias, universe.base_alias);
    assert_eq!(definition.excludes, universe.excludes);

    let (snapshot_id, scope_id, instrument_ids) = lab
        .create_mining_snapshot(&dataset, &profile, &limits)
        .expect("Golden-4 normal authentic mining snapshot is committed");
    let request =
        alfars_lab::legacy::task_graph::scheduler::retained_real_gp_mine_request(instrument_ids)
            .expect("Golden-4 reuses the retained B16 Mine request builder");
    assert_eq!(request.train.start, fold.train.start.date());
    assert_eq!(request.train.end, fold.train.end.date());
    assert_eq!(request.validation.start, fold.validation.start.date());
    assert_eq!(request.validation.end, fold.validation.end.date());
    assert!(request.test.is_none());
    assert_eq!(
        request.max_task_allocation_bytes,
        profile.max_task_allocation_bytes
    );
    let request_bytes = request
        .encode_canonical()
        .expect("Golden-4 Mine request canonical owner");
    assert_eq!(
        request_bytes,
        alfars_lab::legacy::task_graph::scheduler::retained_real_gp_mine_request(
            request.universe.clone(),
        )
        .expect("Golden-4 retained request owner replay")
        .encode_canonical()
        .unwrap()
    );
    let request_fingerprint = request
        .deterministic_fingerprint()
        .expect("Golden-4 Mine request fingerprint");
    let spec = MiningWaveSpec::new(
        lab.factor_warehouse_store()
            .expect("Golden-4 FactorWarehouse is bound")
            .config()
            .research_namespace
            .clone(),
        profile.clone(),
        scope_id,
        snapshot_id.clone(),
        vec![request.clone()],
        limits.clone(),
    )
    .expect("Golden-4 normal one-fold wave specification");
    let profile_bytes = canonical_owner_bytes(&profile, "Golden-4 profile owner");
    let spec_bytes = canonical_owner_bytes(&spec, "Golden-4 wave spec owner");
    let profile_fingerprint = profile.deterministic_fingerprint.clone();
    let spec_fingerprint = spec.spec_id.as_str().to_string();
    let warehouse = lab
        .factor_warehouse_store()
        .expect("Golden-4 FactorWarehouse is bound")
        .clone();
    let factor_attempt_count_before = factor_attempt_count(&warehouse);
    assert_eq!(
        factor_attempt_count_before, 0,
        "Golden-4 requires a dedicated fresh FactorWarehouse anchor"
    );
    let (manifest, manifest_descriptor, transfer_store, policy_fingerprint) = {
        let coordinator = lab
            .distributed_research
            .as_mut()
            .expect("Golden-4 coordinator is bound");
        coordinator.benchmark_leasing_paused = true;
        (
            coordinator
                .snapshots
                .get(&snapshot_id)
                .cloned()
                .expect("Golden-4 snapshot owner is committed"),
            coordinator
                .journal
                .snapshot_descriptors
                .get(&snapshot_id)
                .cloned()
                .expect("Golden-4 snapshot descriptor is committed"),
            coordinator.transfer_store.clone(),
            coordinator.worker_policy.deterministic_fingerprint.clone(),
        )
    };
    assert_eq!(manifest.id, snapshot_id);
    transfer_store
        .open_blob(&manifest_descriptor)
        .expect("Golden-4 manifest CAS owner validates");
    let mut snapshot_member_sha256 = manifest
        .members
        .iter()
        .map(|member| {
            let descriptor = ResearchTransferBlobDescriptor {
                format_version: FORMAT_VERSION,
                sha256: member.sha256.clone(),
                byte_len: member.byte_len,
                media_type: ResearchTransferMediaType::DataSnapshotMember,
            };
            transfer_store
                .open_blob(&descriptor)
                .expect("Golden-4 streamed snapshot member CAS owner validates");
            member.sha256.clone()
        })
        .collect::<Vec<_>>();
    snapshot_member_sha256.sort_unstable();
    assert!(!snapshot_member_sha256.is_empty());
    assert!(
        snapshot_member_sha256
            .windows(2)
            .all(|pair| pair[0] < pair[1])
    );

    let listener_endpoint = lab
        .start_research_coordinator()
        .expect("Golden-4 embedded coordinator starts");
    let listener = lab
        .research_listener_clone()
        .expect("Golden-4 embedded listener clones");
    write_immutable_json(
        &exchange_path(&control_dir, "authority-endpoint.json"),
        &Golden4AuthorityEndpoint {
            format_version: FORMAT_VERSION,
            capture_commit: capture_commit.clone(),
            endpoint: format!("http://{listener_endpoint}"),
            compatibility_policy_fingerprint: policy_fingerprint,
        },
        "Golden-4 authority endpoint",
    );
    let DistributedLab {
        lab,
        distributed_research,
    } = lab;
    let lab = Arc::new(Mutex::new(lab));
    let distributed = Arc::new(Mutex::new(distributed_research));
    let stop = Arc::new(AtomicBool::new(false));
    let server_lab = Arc::clone(&lab);
    let server_distributed = Arc::clone(&distributed);
    let server_stop = Arc::clone(&stop);
    let server = std::thread::spawn(move || {
        serve_research_listener(server_lab, server_distributed, listener, server_stop)
    });
    let (linux, windows) = wait_for_workers(&distributed, operator_timeout);

    let cold_transfer_start = benchmark_transfer_len(&distributed);
    let cold_batch = {
        let mut lab = lab.lock().expect("Golden-4 authority mutex");
        let mut distributed = distributed.lock().expect("Golden-4 coordinator mutex");
        let coordinator = distributed.as_mut().unwrap();
        prepare_authority_batch(
            &mut lab,
            coordinator,
            &spec,
            &linux.worker_id,
            &windows.worker_id,
            None,
        )
    };
    let (cold_first_tick, cold_completed, _) =
        run_distributed_half(&distributed, &cold_batch, operator_timeout);
    let cold_operational_graph_fingerprint = operational_graph_fingerprint(&cold_batch);
    let cold_receipt_roster_sha256 = receipt_roster_sha256(&cold_completed.receipts);
    let cold_transfer_end = benchmark_transfer_len(&distributed);
    let cold_transfer = {
        let distributed = distributed.lock().expect("Golden-4 coordinator mutex");
        let coordinator = distributed.as_ref().unwrap();
        cold_transfer_evidence(
            &coordinator.benchmark_blob_transfers[cold_transfer_start..cold_transfer_end],
            &cold_batch,
            &manifest,
        )
    };
    assert_eq!(cold_completed.retries, 0);
    assert_eq!(cold_completed.mismatches, 0);
    let workloads = authority_workloads(&cold_batch, &cold_completed);
    let parity_lease = cold_completed
        .leases
        .first()
        .expect("Golden-4 cold batch has leases")
        .1
        .clone();
    let payload_bytes = read_transfer_bytes(
        &transfer_store,
        &parity_lease.envelope.payload,
        parity_lease.envelope.limits.max_task_allocation_bytes,
    );
    let payload = alfars_mine::DistributedMineDiscoveryPayload::decode_canonical(&payload_bytes)
        .expect("Golden-4 committed semantic payload decodes");
    let serial = execute_cached_research_task(&parity_lease, &transfer_store, None)
        .expect("Golden-4 serial authority parity run succeeds");
    assert_eq!(
        serial.result.payload,
        cold_completed.receipts[0].result_payload
    );
    for workload in &workloads {
        assert_eq!(workload.semantic_owner_id, serial.result.semantic_owner_id);
        assert_eq!(
            workload.semantic_owner_sha256,
            serial.result.semantic_owner_sha256
        );
    }
    let [linux_concurrency, windows_concurrency] = {
        let distributed = distributed.lock().expect("Golden-4 coordinator mutex");
        let coordinator = distributed.as_ref().unwrap();
        [&linux, &windows].map(|session| {
            *coordinator
                .session_capacities
                .get(&session.session_id)
                .expect("Golden-4 registered worker capacity is committed")
        })
    };
    let linux_plan = make_node_plan(
        &capture_commit,
        &run_challenge,
        &linux,
        linux_concurrency,
        &cold_completed,
        &transfer_store,
    );
    let windows_plan = make_node_plan(
        &capture_commit,
        &run_challenge,
        &windows,
        windows_concurrency,
        &cold_completed,
        &transfer_store,
    );
    let expected_cache_descriptors = [
        planned_descriptor_roster(&linux_plan, &transfer_store).len(),
        planned_descriptor_roster(&windows_plan, &transfer_store).len(),
    ];
    let linux_plan_sha256 = file_sha256(&linux_plan);
    let windows_plan_sha256 = file_sha256(&windows_plan);
    let mut node_bindings = vec![
        Golden4NodeBinding {
            worker_id: linux.worker_id.as_str().into(),
            session_id: linux.session_id.as_str().into(),
            coordinator_generation: linux.coordinator_generation,
            plan_sha256: linux_plan_sha256,
            binary_sha256: linux.build.binary_sha256.clone(),
        },
        Golden4NodeBinding {
            worker_id: windows.worker_id.as_str().into(),
            session_id: windows.session_id.as_str().into(),
            coordinator_generation: windows.coordinator_generation,
            plan_sha256: windows_plan_sha256,
            binary_sha256: windows.build.binary_sha256.clone(),
        },
    ];
    node_bindings.sort_unstable_by(|left, right| left.worker_id.cmp(&right.worker_id));
    write_immutable_json(
        &exchange_path(&linux_control_root, "plan.json"),
        &linux_plan,
        "Golden-4 Linux node plan",
    );
    write_immutable_json(
        &exchange_path(&windows_control_root, "plan.json"),
        &windows_plan,
        "Golden-4 Windows node plan",
    );
    write_immutable_json(
        &exchange_path(&control_dir, "cold-authority.json"),
        &Golden4ColdAuthorityCapture {
            format_version: FORMAT_VERSION,
            run_challenge: run_challenge.clone(),
            operational_graph_fingerprint: cold_operational_graph_fingerprint.clone(),
            first_lease_tick_micros: cold_first_tick,
            final_receipt_tick_micros: cold_completed.final_tick_micros,
            receipts: cold_completed.receipts.clone(),
            transfer: cold_transfer.clone(),
            retries: cold_completed.retries,
            mismatches: cold_completed.mismatches,
        },
        "Golden-4 cold authority capture",
    );
    {
        let lab = lab.lock().expect("Golden-4 authority mutex");
        let mut distributed = distributed.lock().expect("Golden-4 coordinator mutex");
        abandon_completed_batch(&lab, distributed.as_mut().unwrap(), &cold_batch);
    }

    let corpus_fingerprint = static_corpus_fingerprint(
        snapshot_id.as_str(),
        &manifest_descriptor.sha256,
        &snapshot_member_sha256,
        &request_fingerprint,
        &request_bytes,
        &profile_fingerprint,
        &profile_bytes,
        &spec_fingerprint,
        &spec_bytes,
        REPLICATION_COUNT,
        &workloads,
    );
    let graph_fingerprint = recompute_pre_lease_graph_fingerprint(&corpus_fingerprint, &workloads);
    let workload_map = workloads
        .iter()
        .map(|workload| (workload.ordinal, workload))
        .collect::<BTreeMap<_, _>>();
    let mut authority_batches = Vec::with_capacity(TRIAL_COUNT + 1);
    let mut trial_ratios = Vec::with_capacity(TRIAL_COUNT);
    let mut benchmark_timeout = operator_timeout;
    let mut predecessor_request_sha256 = None;
    for ordinal in 0..=TRIAL_COUNT as u32 {
        let execution_order = if ordinal == 0 || ordinal % 2 == 1 {
            "offline_then_distributed"
        } else {
            "distributed_then_offline"
        };
        let batch = {
            let mut lab = lab.lock().expect("Golden-4 authority mutex");
            let mut distributed = distributed.lock().expect("Golden-4 coordinator mutex");
            prepare_authority_batch(
                &mut lab,
                distributed.as_mut().unwrap(),
                &spec,
                &linux.worker_id,
                &windows.worker_id,
                Some(&workloads),
            )
        };
        let operational_graph_fingerprint = operational_graph_fingerprint(&batch);
        let handshake = preflight_batch(
            Golden4BatchRequest {
                format_version: FORMAT_VERSION,
                capture_commit: capture_commit.clone(),
                run_challenge: run_challenge.clone(),
                ordinal,
                execution_order: execution_order.into(),
                pre_lease_graph_fingerprint: graph_fingerprint.clone(),
                operational_graph_fingerprint,
                cold_receipt_roster_sha256: cold_receipt_roster_sha256.clone(),
                predecessor_request_sha256: predecessor_request_sha256.clone(),
                frozen_timeout_micros: (ordinal != 0).then(|| {
                    u64::try_from(benchmark_timeout.as_micros())
                        .expect("Golden-4 frozen timeout fits u64")
                }),
                node_bindings: node_bindings.clone(),
            },
            &capture_commit,
            [&linux, &windows],
            [
                &expected_cache_descriptors[0],
                &expected_cache_descriptors[1],
            ],
            [&linux_control_root, &windows_control_root],
            operator_timeout,
        );
        predecessor_request_sha256 = Some(handshake.request_sha256.clone());
        assert_eq!(
            probe_authority_placement(),
            authority_placement,
            "Golden-4 authority placement changed before a timed pair"
        );
        let (captures, first_tick, completed, cache_misses) =
            if execution_order == "offline_then_distributed" {
                let offline = release_offline_phase(
                    &handshake,
                    None,
                    &capture_commit,
                    [&linux, &windows],
                    [&linux_control_root, &windows_control_root],
                    operator_timeout,
                );
                let (first_tick, completed, cache_misses) =
                    run_distributed_half(&distributed, &batch, benchmark_timeout);
                let captures = finalize_batch(
                    &handshake,
                    None,
                    &offline,
                    &receipt_roster_sha256(&completed.receipts),
                    &capture_commit,
                    [&linux, &windows],
                    [linux_concurrency, windows_concurrency],
                    [&linux_control_root, &windows_control_root],
                    operator_timeout,
                );
                (captures, first_tick, completed, cache_misses)
            } else {
                let distributed_phase = release_distributed_phase(
                    &handshake,
                    &capture_commit,
                    [&linux, &windows],
                    [&linux_control_root, &windows_control_root],
                    operator_timeout,
                );
                let (first_tick, completed, cache_misses) =
                    run_distributed_half(&distributed, &batch, benchmark_timeout);
                let receipt_roster_sha256 = receipt_roster_sha256(&completed.receipts);
                let offline = release_offline_phase(
                    &handshake,
                    Some(receipt_roster_sha256.clone()),
                    &capture_commit,
                    [&linux, &windows],
                    [&linux_control_root, &windows_control_root],
                    operator_timeout,
                );
                let captures = finalize_batch(
                    &handshake,
                    Some(&distributed_phase),
                    &offline,
                    &receipt_roster_sha256,
                    &capture_commit,
                    [&linux, &windows],
                    [linux_concurrency, windows_concurrency],
                    [&linux_control_root, &windows_control_root],
                    operator_timeout,
                );
                (captures, first_tick, completed, cache_misses)
            };
        assert_eq!(
            probe_authority_placement(),
            authority_placement,
            "Golden-4 authority placement changed during a timed pair"
        );
        assert_eq!(cache_misses, 0, "timed Golden-4 cache must remain warm");
        assert_eq!(completed.retries, 0);
        assert_eq!(completed.mismatches, 0);
        let distributed_duration = completed
            .final_tick_micros
            .checked_sub(first_tick)
            .expect("Golden-4 final receipt follows first lease");
        match handshake.request.frozen_timeout_micros {
            None => assert_eq!(ordinal, 0),
            Some(limit) => assert!(distributed_duration <= limit),
        }
        let authority_batch =
            authority_batch_capture(&handshake, first_tick, &completed, cache_misses);
        let pair = assemble_pair(&authority_batch, &captures[0], &captures[1], &workload_map);
        assert_eq!(pair.retries, 0);
        assert_eq!(pair.timeouts, 0);
        assert_eq!(pair.cache_misses, 0);
        assert_eq!(pair.mismatches, 0);
        if ordinal != 0 {
            trial_ratios.push(pair.overhead_ratio);
        }
        write_immutable_json(
            &exchange_path(&control_dir, &format!("authority-batch-{ordinal}.json")),
            &authority_batch,
            "Golden-4 authority batch",
        );
        if ordinal == 0 {
            let warmup_makespan = node_capture_makespan(&captures).max(
                completed
                    .final_tick_micros
                    .checked_sub(first_tick)
                    .expect("Golden-4 distributed warmup duration"),
            );
            let timeout_micros = warmup_makespan
                .checked_mul(3)
                .expect("Golden-4 warmup timeout fits u64");
            benchmark_timeout = std::time::Duration::from_micros(timeout_micros);
            assert!(!benchmark_timeout.is_zero());
        }
        authority_batches.push(authority_batch);
        {
            let lab = lab.lock().expect("Golden-4 authority mutex");
            let mut distributed = distributed.lock().expect("Golden-4 coordinator mutex");
            abandon_completed_batch(&lab, distributed.as_mut().unwrap(), &batch);
        }
    }
    assert_eq!(
        probe_authority_placement(),
        authority_placement,
        "Golden-4 authority placement changed during the benchmark"
    );
    trial_ratios.sort_by(f64::total_cmp);
    assert_eq!(trial_ratios.len(), TRIAL_COUNT);
    assert!(trial_ratios[TRIAL_COUNT / 2] <= MAX_OVERHEAD_RATIO);
    let factor_attempt_count_after = factor_attempt_count(&warehouse);
    assert_eq!(factor_attempt_count_before, factor_attempt_count_after);

    let mut drains = Vec::with_capacity(2);
    for session in [&linux, &windows] {
        let receipt = {
            let mut lab = lab.lock().expect("Golden-4 authority mutex");
            let mut distributed = distributed.lock().expect("Golden-4 coordinator mutex");
            distributed
                .as_mut()
                .unwrap()
                .drain_research_worker(&mut lab, &session.worker_id)
                .expect("Golden-4 worker drain is durable")
        };
        assert_eq!(receipt.session_id, session.session_id);
        assert_eq!(receipt.state, ResearchWorkerState::Offline);
        assert_eq!(receipt.active_task_count, 0);
        let exit_path = exchange_path(&exit_dir, &format!("{}.json", session.worker_id));
        wait_for_path(&exit_path, operator_timeout, "Golden-4 worker process exit");
        let exit: Golden4ProcessExitEvidence =
            read_canonical_json(&exit_path, "Golden-4 worker process exit");
        assert_eq!(exit.format_version, FORMAT_VERSION);
        assert_eq!(exit.capture_commit, capture_commit);
        assert_eq!(exit.worker_id, session.worker_id.as_str());
        assert_eq!(exit.session_id, session.session_id.as_str());
        assert_eq!(exit.process_exit_code, 0);
        drains.push(Golden4DrainEvidence {
            worker_id: session.worker_id.as_str().into(),
            session_id: session.session_id.as_str().into(),
            state: "offline".into(),
            active_task_count: receipt.active_task_count,
            released_task_count: receipt.released_task_count,
            process_exit_code: exit.process_exit_code,
        });
    }
    drains.sort_unstable_by(|left, right| left.worker_id.cmp(&right.worker_id));
    {
        let mut distributed = distributed.lock().expect("Golden-4 coordinator mutex");
        let coordinator = distributed.as_mut().unwrap();
        let sessions = &coordinator.journal.sessions;
        assert_eq!(sessions.len(), 2);
        for original in [&linux, &windows] {
            let terminal = sessions
                .get(&original.worker_id)
                .expect("Golden-4 worker identity remains committed");
            assert_eq!(terminal.worker_id, original.worker_id);
            assert_eq!(terminal.node_name, original.node_name);
            assert_eq!(terminal.session_id, original.session_id);
            assert_eq!(
                terminal.coordinator_generation,
                original.coordinator_generation
            );
            assert_eq!(terminal.build, original.build);
            assert_eq!(terminal.platform, original.platform);
            assert_eq!(terminal.capabilities, original.capabilities);
            assert_eq!(terminal.registered_at, original.registered_at);
            assert_eq!(terminal.state, ResearchWorkerState::Offline);
        }
        coordinator
            .stop_research_coordinator()
            .expect("Golden-4 coordinator stops only after drain and process exit");
    }
    stop.store(true, Ordering::Release);
    server
        .join()
        .expect("Golden-4 server thread does not panic")
        .expect("Golden-4 server exits cleanly");

    let mut authority_batches = authority_batches.into_iter();
    let untimed_warmup = authority_batches.next().expect("Golden-4 warmup exists");
    let trials = authority_batches.collect::<Vec<_>>();
    assert_eq!(trials.len(), TRIAL_COUNT);
    let authority = Golden4AuthorityCapture {
        format_version: FORMAT_VERSION,
        captured_at_utc,
        capture_commit,
        run_challenge,
        snapshot_id: snapshot_id.as_str().into(),
        snapshot_manifest_sha256: manifest_descriptor.sha256,
        snapshot_member_sha256,
        mine_request_fingerprint: request_fingerprint,
        mine_request_bytes: request_bytes,
        profile_fingerprint,
        profile_bytes,
        wave_spec_fingerprint: spec_fingerprint,
        wave_spec_bytes: spec_bytes,
        replication_count: REPLICATION_COUNT,
        parity_task_fingerprint: payload.task_fingerprint,
        serial_owner_id: serial.result.semantic_owner_id,
        serial_owner_sha256: serial.result.semantic_owner_sha256,
        authority_placement,
        workloads,
        untimed_warmup,
        trials,
        cold_transfer,
        cold_operational_graph_fingerprint,
        cold_receipts: cold_completed.receipts,
        factor_attempt_count_before,
        factor_attempt_count_after,
        drain: drains,
    };
    write_immutable_json(&output_path, &authority, "Golden-4 authority capture");
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "operator-run once from immutable authority and two-node captures"]
fn assemble_distributed_mining_golden4() {
    let authority_path = PathBuf::from(required_env("ALFARS_GOLDEN4_AUTHORITY_CAPTURE"));
    let linux_directory =
        PathBuf::from(required_env("ALFARS_GOLDEN4_LINUX_CONTROL_ROOT")).join("captures");
    let windows_directory =
        PathBuf::from(required_env("ALFARS_GOLDEN4_WINDOWS_CONTROL_ROOT")).join("captures");
    let output_path = PathBuf::from(required_env("ALFARS_GOLDEN4_GOLDEN_OUTPUT"));
    assert_eq!(output_path, golden_path());
    let authority: Golden4AuthorityCapture =
        read_canonical_json(&authority_path, "Golden-4 authority capture");
    assert_eq!(authority.format_version, FORMAT_VERSION);
    assert!(valid_git_hash(&authority.capture_commit));
    assert_eq!(authority.replication_count, REPLICATION_COUNT);
    assert!(valid_sha256(&authority.parity_task_fingerprint));
    assert!(valid_sha256(&authority.serial_owner_id));
    assert!(valid_sha256(&authority.serial_owner_sha256));
    assert_eq!(authority.workloads.len(), REPLICATION_COUNT);
    assert!(
        authority
            .workloads
            .windows(2)
            .all(|pair| pair[0].ordinal < pair[1].ordinal)
    );
    let workloads = authority
        .workloads
        .iter()
        .map(|workload| (workload.ordinal, workload))
        .collect::<BTreeMap<_, _>>();
    assert_eq!(workloads.len(), REPLICATION_COUNT);
    for ordinal in 0..REPLICATION_COUNT as u32 {
        let workload = workloads.get(&ordinal).expect("authority workload 0..31");
        assert_eq!(workload.semantic_owner_id, authority.serial_owner_id);
        assert_eq!(
            workload.semantic_owner_sha256,
            authority.serial_owner_sha256
        );
    }

    let linux = load_node_capture_directory(&linux_directory, "linux");
    let windows = load_node_capture_directory(&windows_directory, "windows");
    let linux_node = linux.get(&0).unwrap().node.clone();
    let windows_node = windows.get(&0).unwrap().node.clone();
    assert_ne!(linux_node.worker_id, windows_node.worker_id);
    for capture in linux.values().chain(windows.values()) {
        assert_eq!(capture.capture_commit, authority.capture_commit);
    }
    let linux_parity = linux.get(&0).unwrap();
    let windows_parity = windows.get(&0).unwrap();
    assert_eq!(
        linux_parity.parity_owner_id.as_deref(),
        Some(authority.serial_owner_id.as_str())
    );
    assert_eq!(
        windows_parity.parity_owner_id.as_deref(),
        Some(authority.serial_owner_id.as_str())
    );
    assert_eq!(
        linux_parity.parity_owner_sha256.as_deref(),
        Some(authority.serial_owner_sha256.as_str())
    );
    assert_eq!(
        windows_parity.parity_owner_sha256.as_deref(),
        Some(authority.serial_owner_sha256.as_str())
    );
    assert!(linux.values().skip(1).all(|capture| {
        capture.parity_owner_id.is_none() && capture.parity_owner_sha256.is_none()
    }));
    assert!(windows.values().skip(1).all(|capture| {
        capture.parity_owner_id.is_none() && capture.parity_owner_sha256.is_none()
    }));

    let untimed_warmup = assemble_pair(
        &authority.untimed_warmup,
        linux.get(&0).unwrap(),
        windows.get(&0).unwrap(),
        &workloads,
    );
    assert_eq!(authority.trials.len(), TRIAL_COUNT);
    let mut trials = Vec::with_capacity(TRIAL_COUNT);
    for (index, capture) in authority.trials.iter().enumerate() {
        let ordinal = u32::try_from(index + 1).unwrap();
        assert_eq!(capture.ordinal, ordinal);
        trials.push(assemble_pair(
            capture,
            linux.get(&ordinal).unwrap(),
            windows.get(&ordinal).unwrap(),
            &workloads,
        ));
    }
    let mut ratios = trials
        .iter()
        .map(|trial| trial.overhead_ratio)
        .collect::<Vec<_>>();
    ratios.sort_by(f64::total_cmp);
    let mut nodes = vec![linux_node, windows_node];
    nodes.sort_unstable_by(|left, right| left.worker_id.cmp(&right.worker_id));
    let mut cold_transfer = authority.cold_transfer.clone();
    cold_transfer.sort_unstable_by(|left, right| left.worker_id.cmp(&right.worker_id));
    let mut drain = authority.drain.clone();
    drain.sort_unstable_by(|left, right| left.worker_id.cmp(&right.worker_id));
    let mut value = Golden4PilotEvidence {
        format_version: FORMAT_VERSION,
        captured_at_utc: authority.captured_at_utc,
        capture_commit: authority.capture_commit,
        run_challenge: authority.run_challenge,
        snapshot_id: authority.snapshot_id,
        snapshot_manifest_sha256: authority.snapshot_manifest_sha256,
        snapshot_member_sha256: authority.snapshot_member_sha256,
        mine_request_fingerprint: authority.mine_request_fingerprint,
        mine_request_bytes: authority.mine_request_bytes,
        profile_fingerprint: authority.profile_fingerprint,
        profile_bytes: authority.profile_bytes,
        wave_spec_fingerprint: authority.wave_spec_fingerprint,
        wave_spec_bytes: authority.wave_spec_bytes,
        replication_count: authority.replication_count,
        parity: Golden4ParityEvidence {
            task_fingerprint: authority.parity_task_fingerprint,
            serial_owner_id: authority.serial_owner_id.clone(),
            serial_owner_sha256: authority.serial_owner_sha256.clone(),
            linux_owner_id: authority.serial_owner_id.clone(),
            linux_owner_sha256: authority.serial_owner_sha256.clone(),
            windows_owner_id: authority.serial_owner_id,
            windows_owner_sha256: authority.serial_owner_sha256,
        },
        authority_placement: authority.authority_placement,
        nodes,
        workloads: authority.workloads,
        untimed_warmup,
        trials,
        cold_transfer,
        cold_operational_graph_fingerprint: authority.cold_operational_graph_fingerprint,
        cold_receipts: authority.cold_receipts,
        median_overhead_ratio: ratios[3],
        factor_attempt_count_before: authority.factor_attempt_count_before,
        factor_attempt_count_after: authority.factor_attempt_count_after,
        drain,
        corpus_fingerprint: String::new(),
    };
    value.corpus_fingerprint = recompute_corpus_fingerprint(&value);
    validate_golden(&value);
    write_immutable_json(&output_path, &value, "Golden-4 final corpus");
}

#[cfg(target_os = "linux")]
#[test]
fn distributed_mining_windows_worker_linux_authority_real_data() {
    let value = load_golden();
    assert_eq!(value.parity.serial_owner_id, value.parity.linux_owner_id);
    assert_eq!(value.parity.serial_owner_id, value.parity.windows_owner_id);
    assert_eq!(
        value.parity.serial_owner_sha256,
        value.parity.linux_owner_sha256
    );
    assert_eq!(
        value.parity.serial_owner_sha256,
        value.parity.windows_owner_sha256
    );
}

#[cfg(target_os = "linux")]
#[test]
fn distributed_mining_control_overhead_authentic_workload() {
    let value = load_golden();
    assert_eq!(value.replication_count, REPLICATION_COUNT);
    assert_eq!(value.trials.len(), TRIAL_COUNT);
    assert!(value.median_overhead_ratio <= MAX_OVERHEAD_RATIO);
    assert_eq!(
        value.factor_attempt_count_before,
        value.factor_attempt_count_after
    );
}

#[cfg(target_os = "linux")]
#[test]
fn distributed_mining_static_corpus_excludes_dynamic_evidence() {
    let value = load_golden();
    let expected = recompute_corpus_fingerprint(&value);

    let mut dynamic = value.clone();
    dynamic.untimed_warmup.first_lease_tick_micros = dynamic
        .untimed_warmup
        .first_lease_tick_micros
        .checked_add(1)
        .unwrap();
    dynamic.untimed_warmup.receipts[0].receipt_id = "f".repeat(64);
    dynamic.factor_attempt_count_after = dynamic.factor_attempt_count_after.checked_add(1).unwrap();
    assert_eq!(recompute_corpus_fingerprint(&dynamic), expected);

    let mut mutations = Vec::new();
    let mut snapshot = value.clone();
    snapshot.snapshot_id = "f".repeat(64);
    mutations.push(snapshot);
    let mut manifest = value.clone();
    manifest.snapshot_manifest_sha256 = "f".repeat(64);
    mutations.push(manifest);
    let mut member = value.clone();
    member.snapshot_member_sha256[0] = "f".repeat(64);
    mutations.push(member);
    let mut request = value.clone();
    request.mine_request_bytes.push(0);
    mutations.push(request);
    let mut profile = value.clone();
    profile.profile_bytes.push(0);
    mutations.push(profile);
    let mut spec = value.clone();
    spec.wave_spec_bytes.push(0);
    mutations.push(spec);
    let mut workload = value.clone();
    workload.workloads[0].workload_fingerprint = "f".repeat(64);
    mutations.push(workload);
    let mut assignment = value.clone();
    assignment.workloads[0].assigned_worker_id = "f".repeat(64);
    mutations.push(assignment);
    assert!(
        mutations
            .iter()
            .all(|mutation| recompute_corpus_fingerprint(mutation) != expected)
    );
}

fn protocol_receipt_batch(
    sequence_start: u64,
    identity_start: u64,
) -> Vec<Golden4ResultReceiptEvidence> {
    (0..REPLICATION_COUNT)
        .map(|ordinal| {
            let identity = identity_start + ordinal as u64;
            let identifier = |offset: u64| format!("{:064x}", identity * 16 + offset);
            let task_id = identifier(2);
            let task_fingerprint = "a".repeat(64);
            let worker_session_id = "c".repeat(64);
            let checkpoint_payload_sha256 = "f".repeat(64);
            let semantic_owner_id = "d".repeat(64);
            let semantic_owner_sha256 = "e".repeat(64);
            let checkpoint_id = golden_hash(
                b"alfars.research-task-checkpoint\0",
                &(
                    task_id.as_str(),
                    1_u64,
                    task_fingerprint.as_str(),
                    checkpoint_payload_sha256.as_str(),
                    worker_session_id.as_str(),
                    1_u64,
                ),
            );
            let receipt_id = golden_hash(
                b"alfars.research-task-result-receipt\0",
                &(
                    task_id.as_str(),
                    task_fingerprint.as_str(),
                    semantic_owner_id.as_str(),
                    semantic_owner_sha256.as_str(),
                    worker_session_id.as_str(),
                    1_u64,
                ),
            );
            Golden4ResultReceiptEvidence {
                ordinal: ordinal as u32,
                wave_id: identifier(1),
                wave_sequence: sequence_start + ordinal as u64,
                task_id,
                task_fingerprint,
                worker_id: "b".repeat(64),
                worker_session_id,
                coordinator_generation: 1,
                fencing_epoch: 1,
                checkpoint_id,
                checkpoint_sequence: 1,
                checkpoint_payload: ResearchTransferBlobDescriptor {
                    format_version: FORMAT_VERSION,
                    sha256: checkpoint_payload_sha256,
                    byte_len: 1,
                    media_type: ResearchTransferMediaType::MineDiscoveryCheckpoint,
                },
                checkpoint_committed_at_micros: sequence_start + ordinal as u64,
                receipt_id,
                receipt_committed_at_micros: sequence_start + ordinal as u64,
                semantic_owner_id,
                semantic_owner_sha256: semantic_owner_sha256.clone(),
                result_payload: ResearchTransferBlobDescriptor {
                    format_version: FORMAT_VERSION,
                    sha256: semantic_owner_sha256,
                    byte_len: 1,
                    media_type: ResearchTransferMediaType::MineDiscoveryResult,
                },
            }
        })
        .collect()
}

#[test]
fn distributed_mining_global_receipt_graph_rejects_cross_batch_replay() {
    let first = protocol_receipt_batch(1, 1);
    let mut second = protocol_receipt_batch(33, 33);
    assert!(globally_disjoint_receipt_graph(&[&first, &second]));
    second[0].receipt_id = first[0].receipt_id.clone();
    assert!(!globally_disjoint_receipt_graph(&[&first, &second]));
    let mut second = protocol_receipt_batch(33, 33);
    second[0].wave_sequence = first[31].wave_sequence;
    assert!(!globally_disjoint_receipt_graph(&[&first, &second]));
}
