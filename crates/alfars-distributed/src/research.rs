//! Single-authority distributed research coordination (CR-092/B24).
//!
//! The public carriers in this module are semantic owners. Network framing,
//! credentials and filesystem paths remain outside their identities.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Cursor, Read};
use std::net::TcpListener;
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use alfars_contracts::domain_ids::expr::FactorResearchScopeId;
use alfars_core::time::{Duration, Timestamp};
use alfars_data::legacy::research::{LegacyResearchEnvExt, MiningDataSnapshotId, MiningDateImage};
use alfars_mine::MineRunRequest;
#[cfg(target_os = "linux")]
use alfars_persistence::legacy::research_transfer::ResearchCoordinatorAuthorityBindingInput;
use alfars_persistence::legacy::research_transfer::{
    ResearchCoordinatorAuthorityBinding, ResearchTransferBlobDescriptor, ResearchTransferMediaType,
    ResearchTransferStore, ResearchTransferStoreConfig,
};
use alfars_persistence::{
    Checkpoint, CheckpointStore, PersistenceError, ResearchLocalPersistenceStore,
};
#[cfg(target_os = "linux")]
use alfars_persistence::{PersistenceLimits, ResearchLocalPersistenceConfig};
use alfars_warehouse::WarehouseBatchId;

use alfars_lab::{
    AlfarsLab, DirectedMineCandidate, FactorResearchProfile, LabError, expand_directed_definitions,
    insert_directed_definition,
};

const FORMAT_VERSION: u16 = 1;
const MAX_AUTHORITY_WORKERS: usize = 1_024;
const MAX_COLLECTION_ITEMS: usize = 1_000_000;
const MAX_JSON_DEPTH: usize = 128;
const MAX_LEASE_BATCH: usize = 4_096;
const MAX_MANIFEST_BYTES: u64 = 536_870_912;
const MAX_OWNER_BYTES: u64 = 68_719_476_736;
const MAX_SNAPSHOT_BYTES: u64 = 70_368_744_177_664;
const LEASE_TTL_MICROS: u64 = 300_000_000;
const RENEW_AFTER_MICROS: u64 = 100_000_000;

fn distributed_error(code: DistributedResearchErrorCode, detail: impl Into<String>) -> LabError {
    LabError::DistributedResearch {
        code,
        detail: detail.into(),
    }
}

pub fn distributed_persistence_error(error: PersistenceError) -> LabError {
    let detail = error.to_string();
    let code = match error {
        PersistenceError::InvalidResearchConfig(_)
        | PersistenceError::InvalidWarehouseConfig(_)
        | PersistenceError::InvalidConfig(_)
        | PersistenceError::KeyInvalid
        | PersistenceError::ReadOnlyViolation(_) => DistributedResearchErrorCode::InvalidRequest,
        PersistenceError::ResearchUnsupportedFormat(_) | PersistenceError::UnsupportedFormat(_) => {
            DistributedResearchErrorCode::UnsupportedVersion
        }
        PersistenceError::ResearchUnsupportedFilesystem(_)
        | PersistenceError::UnsupportedFilesystem(_) => {
            DistributedResearchErrorCode::UnsupportedCapability
        }
        PersistenceError::NotFound => DistributedResearchErrorCode::NotFound,
        PersistenceError::ResearchLimitExceeded { .. }
        | PersistenceError::TransferLimit { .. }
        | PersistenceError::DecompressionLimitExceeded { .. }
        | PersistenceError::LimitExceeded(_) => DistributedResearchErrorCode::ResourceLimit,
        PersistenceError::AuthorityBusy
        | PersistenceError::ResearchStoreBusy
        | PersistenceError::WriterBusy
        | PersistenceError::Busy(_) => DistributedResearchErrorCode::AuthorityBusy,
        PersistenceError::AuthorityBindingMismatch(_) => {
            DistributedResearchErrorCode::AuthorityBindingMismatch
        }
        PersistenceError::ResearchConflict(_)
        | PersistenceError::Conflict(_)
        | PersistenceError::Collision(_)
        | PersistenceError::AlreadyExists(_)
        | PersistenceError::ConcurrentNamespaceUpdate => DistributedResearchErrorCode::Conflict,
        PersistenceError::TransferIntegrity(_)
        | PersistenceError::ResearchIntegrity(_)
        | PersistenceError::Integrity(_)
        | PersistenceError::FingerprintMismatch
        | PersistenceError::CompressionFailed(_)
        | PersistenceError::DecompressionFailed(_)
        | PersistenceError::WalCorruption { .. }
        | PersistenceError::ResearchRecoveryRequired(_)
        | PersistenceError::RecoveryRequired(_)
        | PersistenceError::ResearchWriteIndeterminate(_)
        | PersistenceError::WriteIndeterminate(_) => DistributedResearchErrorCode::Integrity,
        PersistenceError::ResearchIo(_) | PersistenceError::Io(_) => {
            DistributedResearchErrorCode::CoordinatorUnavailable
        }
        PersistenceError::Internal(_) => DistributedResearchErrorCode::Internal,
    };
    distributed_error(code, detail)
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn hash_canonical_bytes<T: Serialize>(domain: &[u8], value: &T) -> Result<[u8; 32], LabError> {
    let bytes = serde_json::to_vec(value).map_err(|error| {
        distributed_error(
            DistributedResearchErrorCode::Internal,
            format!("distributed owner encoding failed: {error}"),
        )
    })?;
    let mut digest = Sha256::new();
    digest.update(domain);
    digest.update((bytes.len() as u64).to_be_bytes());
    digest.update(bytes);
    Ok(digest.finalize().into())
}

fn hash_canonical<T: Serialize>(domain: &[u8], value: &T) -> Result<String, LabError> {
    Ok(
        alfars_core::ids::Sha256Hex::<()>::from_bytes(hash_canonical_bytes(domain, value)?)
            .into_inner(),
    )
}

pub use alfars_contracts::domain_ids::distributed::{
    DistributedResearchErrorCode, MiningWaveId, MiningWaveSpecId, ResearchTaskCheckpointId,
    ResearchTaskId, ResearchTaskReceiptId, ResearchWorkerId, ResearchWorkerSessionId,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DistributedTaskLimits {
    pub max_manifest_members: usize,
    pub max_manifest_bytes: u64,
    pub max_snapshot_bytes: u64,
    pub max_wave_tasks: usize,
    pub max_workers: usize,
    pub max_task_inputs: usize,
    pub max_directed_candidates: usize,
    pub max_json_depth: usize,
    pub max_task_bytes: u64,
    pub max_checkpoint_bytes: u64,
    pub max_result_bytes: u64,
    pub max_transfer_blob_bytes: u64,
    pub max_lease_batch: usize,
    pub max_concurrent_tasks_per_worker: usize,
    pub max_task_allocation_bytes: usize,
}

impl DistributedTaskLimits {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        max_manifest_members: usize,
        max_manifest_bytes: u64,
        max_snapshot_bytes: u64,
        max_wave_tasks: usize,
        max_workers: usize,
        max_task_inputs: usize,
        max_directed_candidates: usize,
        max_json_depth: usize,
        max_task_bytes: u64,
        max_checkpoint_bytes: u64,
        max_result_bytes: u64,
        max_transfer_blob_bytes: u64,
        max_lease_batch: usize,
        max_concurrent_tasks_per_worker: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<Self, LabError> {
        let value = Self {
            max_manifest_members,
            max_manifest_bytes,
            max_snapshot_bytes,
            max_wave_tasks,
            max_workers,
            max_task_inputs,
            max_directed_candidates,
            max_json_depth,
            max_task_bytes,
            max_checkpoint_bytes,
            max_result_bytes,
            max_transfer_blob_bytes,
            max_lease_batch,
            max_concurrent_tasks_per_worker,
            max_task_allocation_bytes,
        };
        value.validate()?;
        Ok(value)
    }

    pub fn validate(&self) -> Result<(), LabError> {
        let counts = [
            self.max_manifest_members,
            self.max_wave_tasks,
            self.max_task_inputs,
            self.max_directed_candidates,
        ];
        let bytes = [
            self.max_task_bytes,
            self.max_checkpoint_bytes,
            self.max_result_bytes,
            self.max_transfer_blob_bytes,
            u64::try_from(self.max_task_allocation_bytes).unwrap_or(u64::MAX),
        ];
        if counts
            .iter()
            .any(|value| *value == 0 || *value > MAX_COLLECTION_ITEMS)
            || self.max_workers == 0
            || self.max_workers > MAX_AUTHORITY_WORKERS
            || self.max_json_depth == 0
            || self.max_json_depth > MAX_JSON_DEPTH
            || self.max_lease_batch == 0
            || self.max_lease_batch > MAX_LEASE_BATCH
            || self.max_concurrent_tasks_per_worker == 0
            || self.max_concurrent_tasks_per_worker > MAX_LEASE_BATCH
            || self.max_manifest_bytes == 0
            || self.max_manifest_bytes > MAX_MANIFEST_BYTES
            || self.max_snapshot_bytes == 0
            || self.max_snapshot_bytes > MAX_SNAPSHOT_BYTES
            || bytes
                .iter()
                .any(|value| *value == 0 || *value > MAX_OWNER_BYTES)
            || self.max_manifest_bytes > self.max_snapshot_bytes
            || self.max_task_bytes > self.max_transfer_blob_bytes
            || self.max_checkpoint_bytes > self.max_transfer_blob_bytes
            || self.max_result_bytes > self.max_transfer_blob_bytes
            || self.max_lease_batch > self.max_wave_tasks
            || self.max_concurrent_tasks_per_worker > self.max_wave_tasks
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::ResourceLimit,
                "distributed task limits violate the v1 closed bounds",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MiningWaveSpec {
    pub format_version: u16,
    pub spec_id: MiningWaveSpecId,
    pub research_namespace: String,
    pub profile: FactorResearchProfile,
    pub research_scope_id: FactorResearchScopeId,
    pub data_snapshot_id: MiningDataSnapshotId,
    pub discovery_requests: Vec<MineRunRequest>,
    pub limits: DistributedTaskLimits,
}

#[derive(Serialize)]
struct MiningWaveSpecIdentity<'a> {
    format_version: u16,
    research_namespace: &'a str,
    profile: &'a FactorResearchProfile,
    research_scope_id: &'a FactorResearchScopeId,
    data_snapshot_id: &'a MiningDataSnapshotId,
    discovery_requests: &'a [MineRunRequest],
    limits: &'a DistributedTaskLimits,
}

impl MiningWaveSpec {
    pub fn new(
        research_namespace: String,
        profile: FactorResearchProfile,
        research_scope_id: FactorResearchScopeId,
        data_snapshot_id: MiningDataSnapshotId,
        discovery_requests: Vec<MineRunRequest>,
        limits: DistributedTaskLimits,
    ) -> Result<Self, LabError> {
        let mut value = Self {
            format_version: FORMAT_VERSION,
            spec_id: MiningWaveSpecId::from_digest([0u8; 32]),
            research_namespace,
            profile,
            research_scope_id,
            data_snapshot_id,
            discovery_requests,
            limits,
        };
        value.spec_id = value.recompute_id()?;
        value.validate()?;
        Ok(value)
    }

    fn recompute_id(&self) -> Result<MiningWaveSpecId, LabError> {
        Ok(MiningWaveSpecId::from_digest(hash_canonical_bytes(
            b"alfars.mining-wave-spec\0",
            &MiningWaveSpecIdentity {
                format_version: self.format_version,
                research_namespace: &self.research_namespace,
                profile: &self.profile,
                research_scope_id: &self.research_scope_id,
                data_snapshot_id: &self.data_snapshot_id,
                discovery_requests: &self.discovery_requests,
                limits: &self.limits,
            },
        )?))
    }

    pub fn validate(&self) -> Result<(), LabError> {
        self.profile.validate()?;
        self.limits.validate()?;
        if self.format_version != FORMAT_VERSION
            || self.research_namespace.trim().is_empty()
            || self.research_namespace.len() > 256
            || self.discovery_requests.is_empty()
            || self.discovery_requests.len() != self.profile.folds.len()
            || self.discovery_requests.len() > self.limits.max_wave_tasks
            || self.spec_id != self.recompute_id()?
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                "invalid mining wave specification",
            ));
        }
        let first = self.discovery_requests.first().expect("nonempty checked");
        for (ordinal, (request, fold)) in self
            .discovery_requests
            .iter()
            .zip(&self.profile.folds)
            .enumerate()
        {
            request.validate().map_err(|detail| {
                distributed_error(DistributedResearchErrorCode::InvalidRequest, detail)
            })?;
            let dates_match = alfars_core::time::TradingDate::from(request.train.start())
                == fold.train.start
                && alfars_core::time::TradingDate::from(request.train.end()) == fold.train.end
                && alfars_core::time::TradingDate::from(request.validation.start())
                    == fold.validation.start
                && alfars_core::time::TradingDate::from(request.validation.end())
                    == fold.validation.end;
            let declaration_match = request.objective == first.objective
                && request.universe == first.universe
                && request.operators == first.operators
                && request.fields == first.fields
                && request.budget == first.budget
                && request.max_task_allocation_bytes == first.max_task_allocation_bytes
                && request.source == first.source;
            if request.test.is_some()
                || !dates_match
                || !declaration_match
                || request.universe.is_empty()
                || request.max_task_allocation_bytes
                    > u64::try_from(self.limits.max_task_allocation_bytes).unwrap_or(u64::MAX)
            {
                return Err(distributed_error(
                    DistributedResearchErrorCode::InvalidRequest,
                    format!("discovery request {ordinal} does not exact-map to its profile fold"),
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MiningWaveState {
    Draft,
    Discovering,
    DiscoveryClosed,
    Admitting,
    Published,
    Aborted,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MiningWave {
    pub format_version: u16,
    pub id: MiningWaveId,
    pub spec_id: MiningWaveSpecId,
    pub sequence: u64,
    pub state: MiningWaveState,
    pub coordinator_generation: u64,
    pub profile_fingerprint: String,
    pub research_scope_id: FactorResearchScopeId,
    pub data_snapshot_id: MiningDataSnapshotId,
    pub discovery_task_count: usize,
    pub discovery_completed_task_count: usize,
    pub directed_candidate_count: usize,
    pub terminal_error: Option<DistributedResearchErrorCode>,
    pub warehouse_batch_id: Option<WarehouseBatchId>,
    pub created_at: Timestamp,
    pub updated_at: Timestamp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchTaskKind {
    DiscoveryFold,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchWorkerOperatingSystem {
    Linux,
    Windows,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchWorkerArchitecture {
    X86_64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchWorkerCompute {
    Cpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchWorkerCapability {
    CpuMineDataCacheV1,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchWorkerBuild {
    pub code_git_hash: String,
    pub cargo_lock_sha256: String,
    pub rustc_semver: String,
    pub feature_fingerprint: String,
    pub binary_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchWorkerBinaryAdmission {
    pub operating_system: ResearchWorkerOperatingSystem,
    pub architecture: ResearchWorkerArchitecture,
    pub pointer_width: u8,
    pub compute: ResearchWorkerCompute,
    pub binary_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchWorkerCompatibilityPolicy {
    pub format_version: u16,
    pub code_git_hash: String,
    pub cargo_lock_sha256: String,
    pub rustc_semver: String,
    pub feature_fingerprint: String,
    pub allowed_binaries: Vec<ResearchWorkerBinaryAdmission>,
    pub deterministic_fingerprint: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchTaskInputKind {
    DataSnapshot,
    MineRun,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchTaskInputOwner {
    pub kind: ResearchTaskInputKind,
    pub owner_id: String,
    pub owner_sha256: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchSemanticOwnerKind {
    MineRun,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchWorkerPlatform {
    pub operating_system: ResearchWorkerOperatingSystem,
    pub architecture: ResearchWorkerArchitecture,
    pub pointer_width: u8,
    pub compute: ResearchWorkerCompute,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchWorkerDeclaration {
    pub format_version: u16,
    pub node_name: String,
    pub build: ResearchWorkerBuild,
    pub platform: ResearchWorkerPlatform,
    pub capabilities: Vec<ResearchWorkerCapability>,
    pub max_concurrent_tasks: usize,
    pub max_task_allocation_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchWorkerState {
    Active,
    Draining,
    Offline,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchWorkerSession {
    pub format_version: u16,
    pub worker_id: ResearchWorkerId,
    pub node_name: String,
    pub session_id: ResearchWorkerSessionId,
    pub coordinator_generation: u64,
    pub state: ResearchWorkerState,
    pub build: ResearchWorkerBuild,
    pub platform: ResearchWorkerPlatform,
    pub capabilities: Vec<ResearchWorkerCapability>,
    pub registered_at: Timestamp,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchTaskEnvelope {
    pub format_version: u16,
    pub task_id: ResearchTaskId,
    pub wave_id: MiningWaveId,
    pub kind: ResearchTaskKind,
    pub ordinal: u32,
    pub data_snapshot_id: MiningDataSnapshotId,
    pub data_manifest: ResearchTransferBlobDescriptor,
    pub permitted_date_images: Vec<MiningDateImage>,
    pub input_owners: Vec<ResearchTaskInputOwner>,
    pub payload: ResearchTransferBlobDescriptor,
    pub required_capability: ResearchWorkerCapability,
    pub deterministic_seed: u64,
    pub limits: DistributedTaskLimits,
    pub fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchTaskLease {
    pub format_version: u16,
    pub envelope: ResearchTaskEnvelope,
    pub worker_session_id: ResearchWorkerSessionId,
    pub fencing_epoch: u64,
    pub coordinator_generation: u64,
    pub lease_ttl: Duration,
    pub renew_after: Duration,
}

impl ResearchTaskLease {
    pub fn fixed_timing() -> (Duration, Duration) {
        (
            Duration::from_micros(LEASE_TTL_MICROS),
            Duration::from_micros(RENEW_AFTER_MICROS),
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchTaskCheckpoint {
    pub format_version: u16,
    pub task_id: ResearchTaskId,
    pub sequence: u64,
    pub task_fingerprint: String,
    pub payload: ResearchTransferBlobDescriptor,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchTaskResult {
    pub format_version: u16,
    pub task_id: ResearchTaskId,
    pub task_fingerprint: String,
    pub semantic_owner_kind: ResearchSemanticOwnerKind,
    pub semantic_owner_id: String,
    pub semantic_owner_sha256: String,
    pub payload: ResearchTransferBlobDescriptor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MiningWaveAdmissionState {
    Prepared,
    Submitted,
    Committed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MiningWaveAdmissionRecord {
    pub format_version: u16,
    pub wave_id: MiningWaveId,
    pub predecessor_sequence: u64,
    pub sequence: u64,
    pub factor_task_id: alfars_lab::TaskId,
    pub request_fingerprint: String,
    pub state: MiningWaveAdmissionState,
    pub warehouse_batch_id: Option<WarehouseBatchId>,
    pub report_fingerprint: Option<String>,
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MiningPerformanceAbandonRecord {
    pub format_version: u16,
    pub batch_fingerprint: String,
    pub wave_ids: Vec<MiningWaveId>,
    pub predecessor_sequences: Vec<u64>,
    pub result_receipt_fingerprints: Vec<String>,
    pub abandoned_at: Timestamp,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchTaskReceipt {
    pub format_version: u16,
    pub receipt_id: ResearchTaskReceiptId,
    pub task_id: ResearchTaskId,
    pub worker_session_id: ResearchWorkerSessionId,
    pub fencing_epoch: u64,
    pub semantic_owner_id: String,
    pub semantic_owner_sha256: String,
    pub committed_at: Timestamp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchTaskState {
    Ready,
    Leased,
    Checkpointed,
    ResultCommitted,
    Nondeterministic,
    InvalidResult,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchTaskCheckpointReceipt {
    pub format_version: u16,
    pub checkpoint_id: ResearchTaskCheckpointId,
    pub task_id: ResearchTaskId,
    pub worker_session_id: ResearchWorkerSessionId,
    pub fencing_epoch: u64,
    pub sequence: u64,
    pub payload_sha256: String,
    pub committed_at: Timestamp,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchTaskStatus {
    pub format_version: u16,
    pub task_id: ResearchTaskId,
    pub state: ResearchTaskState,
    pub worker_session_id: Option<ResearchWorkerSessionId>,
    pub fencing_epoch: u64,
    pub checkpoint: Option<ResearchTaskCheckpointReceipt>,
    pub result: Option<ResearchTaskReceipt>,
    pub terminal_error: Option<DistributedResearchErrorCode>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchWorkerDrainReceipt {
    pub format_version: u16,
    pub worker_id: ResearchWorkerId,
    pub session_id: ResearchWorkerSessionId,
    pub state: ResearchWorkerState,
    pub active_task_count: usize,
    pub released_task_count: usize,
    pub at: Timestamp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchWorkerLeaseDirective {
    Continue,
    Drain,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchWorkerLeaseRequest {
    pub format_version: u16,
    pub session_id: ResearchWorkerSessionId,
    pub maximum: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchWorkerLeaseResponse {
    pub format_version: u16,
    pub directive: ResearchWorkerLeaseDirective,
    pub leases: Vec<ResearchTaskLease>,
    pub drain_receipt: Option<ResearchWorkerDrainReceipt>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchTaskRenewResponse {
    pub format_version: u16,
    pub directive: ResearchWorkerLeaseDirective,
    pub lease: ResearchTaskLease,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchTaskCheckpointRequest {
    pub format_version: u16,
    pub lease: ResearchTaskLease,
    pub checkpoint: ResearchTaskCheckpoint,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchTaskCommitRequest {
    pub format_version: u16,
    pub lease: ResearchTaskLease,
    pub result: ResearchTaskResult,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DistributedResearchErrorBody {
    pub format_version: u16,
    pub code: DistributedResearchErrorCode,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchBlobLeaseAuthorization {
    pub format_version: u16,
    pub task_id: ResearchTaskId,
    pub task_fingerprint: String,
    pub worker_session_id: ResearchWorkerSessionId,
    pub coordinator_generation: u64,
    pub fencing_epoch: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchBlobUploadReceipt {
    pub format_version: u16,
    pub authorization: ResearchBlobLeaseAuthorization,
    pub descriptor: ResearchTransferBlobDescriptor,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchWorkerCredentialAdmission {
    pub node_name: String,
    pub credential_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DistributedResearchLaunchConfig {
    pub format_version: u16,
    pub listen: String,
    pub journal_schema: String,
    pub journal_root: PathBuf,
    pub journal_max_key_bytes: usize,
    pub journal_max_record_bytes: u64,
    pub journal_max_records: usize,
    pub journal_max_state_bytes: u64,
    pub journal_max_stale_tmp_entries: usize,
    pub journal_max_task_allocation_bytes: usize,
    pub transfer_root: PathBuf,
    pub transfer_max_blob_bytes: u64,
    pub transfer_max_total_bytes: u64,
    pub transfer_max_blob_count: usize,
    pub transfer_buffer_bytes: usize,
    pub transfer_max_task_allocation_bytes: usize,
    pub credential_roster: Vec<ResearchWorkerCredentialAdmission>,
    pub code_git_hash: String,
    pub cargo_lock_sha256: String,
    pub rustc_semver: String,
    pub feature_fingerprint: String,
    pub allowed_binaries: Vec<ResearchWorkerBinaryAdmission>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchWorkerLaunchConfig {
    pub format_version: u16,
    pub node_name: String,
    pub endpoint: String,
    pub credential_file: PathBuf,
    pub cache_root: PathBuf,
    pub cache_max_blob_bytes: u64,
    pub cache_max_total_bytes: u64,
    pub cache_max_blob_count: usize,
    pub cache_buffer_bytes: usize,
    pub cache_max_task_allocation_bytes: usize,
    pub max_concurrent_tasks: usize,
    pub capabilities: Vec<ResearchWorkerCapability>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DistributedSharedConfigFile {
    version: u32,
    env: toml::Value,
    instrument: Option<toml::Value>,
    data: toml::Value,
    tushare: Option<toml::Value>,
    paths: Option<toml::Value>,
    mine: Option<toml::Value>,
    factor_warehouse: Option<toml::Value>,
    distributed_research: Option<DistributedResearchLaunchConfig>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkerSharedConfigFile {
    distributed_worker: ResearchWorkerLaunchConfig,
}

fn normalized_node_name(value: &str) -> Option<String> {
    let normalized = value.trim().to_ascii_lowercase();
    (!normalized.is_empty()
        && normalized.len() <= 128
        && normalized.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'-' | b'_' | b'.')
        }))
    .then_some(normalized)
}

fn normalized_absolute(path: &Path) -> bool {
    path.is_absolute()
        && path != Path::new("/")
        && path.components().all(|component| {
            matches!(
                component,
                Component::Prefix(_) | Component::RootDir | Component::Normal(_)
            )
        })
}

fn valid_git_hash(value: &str) -> bool {
    value.len() == 40
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

impl ResearchWorkerCompatibilityPolicy {
    fn identity(&self) -> Result<String, LabError> {
        hash_canonical(
            b"alfars.research-worker-compatibility-policy\0",
            &(
                self.format_version,
                self.code_git_hash.as_str(),
                self.cargo_lock_sha256.as_str(),
                self.rustc_semver.as_str(),
                self.feature_fingerprint.as_str(),
                self.allowed_binaries.as_slice(),
            ),
        )
    }

    pub fn from_launch(launch: &DistributedResearchLaunchConfig) -> Result<Self, LabError> {
        let mut value = Self {
            format_version: FORMAT_VERSION,
            code_git_hash: launch.code_git_hash.clone(),
            cargo_lock_sha256: launch.cargo_lock_sha256.clone(),
            rustc_semver: launch.rustc_semver.clone(),
            feature_fingerprint: launch.feature_fingerprint.clone(),
            allowed_binaries: launch.allowed_binaries.clone(),
            deterministic_fingerprint: String::new(),
        };
        value.deterministic_fingerprint = value.identity()?;
        value.validate()?;
        Ok(value)
    }

    pub fn validate(&self) -> Result<(), LabError> {
        if self.format_version != FORMAT_VERSION
            || !valid_git_hash(&self.code_git_hash)
            || !valid_sha256(&self.cargo_lock_sha256)
            || self.rustc_semver.trim().is_empty()
            || self.rustc_semver.len() > 64
            || !valid_sha256(&self.feature_fingerprint)
            || self.allowed_binaries.is_empty()
            || self.allowed_binaries.len() > MAX_AUTHORITY_WORKERS
            || !self
                .allowed_binaries
                .windows(2)
                .all(|pair| pair[0] < pair[1])
            || self.allowed_binaries.iter().any(|binary| {
                binary.architecture != ResearchWorkerArchitecture::X86_64
                    || binary.pointer_width != 64
                    || binary.compute != ResearchWorkerCompute::Cpu
                    || !valid_sha256(&binary.binary_sha256)
            })
            || self.deterministic_fingerprint != self.identity()?
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::UnsupportedCapability,
                "invalid worker compatibility policy",
            ));
        }
        Ok(())
    }

    pub fn admits(&self, declaration: &ResearchWorkerDeclaration) -> bool {
        declaration.format_version == FORMAT_VERSION
            && declaration.build.code_git_hash == self.code_git_hash
            && declaration.build.cargo_lock_sha256 == self.cargo_lock_sha256
            && declaration.build.rustc_semver == self.rustc_semver
            && declaration.build.feature_fingerprint == self.feature_fingerprint
            && declaration.platform.architecture == ResearchWorkerArchitecture::X86_64
            && declaration.platform.pointer_width == 64
            && declaration.platform.compute == ResearchWorkerCompute::Cpu
            && declaration.capabilities == [ResearchWorkerCapability::CpuMineDataCacheV1]
            && self
                .allowed_binaries
                .binary_search(&ResearchWorkerBinaryAdmission {
                    operating_system: declaration.platform.operating_system,
                    architecture: declaration.platform.architecture,
                    pointer_width: declaration.platform.pointer_width,
                    compute: declaration.platform.compute,
                    binary_sha256: declaration.build.binary_sha256.clone(),
                })
                .is_ok()
    }
}

impl DistributedResearchLaunchConfig {
    fn validate(&mut self) -> Result<(), LabError> {
        let listen = self
            .listen
            .parse::<std::net::SocketAddr>()
            .map_err(|error| {
                distributed_error(
                    DistributedResearchErrorCode::InvalidRequest,
                    format!("invalid distributed listen address: {error}"),
                )
            })?;
        for credential in &mut self.credential_roster {
            credential.node_name =
                normalized_node_name(&credential.node_name).ok_or_else(|| {
                    distributed_error(
                        DistributedResearchErrorCode::InvalidRequest,
                        "invalid credential node name",
                    )
                })?;
        }
        self.credential_roster
            .sort_unstable_by(|left, right| left.node_name.cmp(&right.node_name));
        self.allowed_binaries.sort_unstable();
        if self.format_version != FORMAT_VERSION
            || !listen.ip().is_loopback()
            || self.journal_schema != "distributed-research-v1"
            || !normalized_absolute(&self.journal_root)
            || !normalized_absolute(&self.transfer_root)
            || self.journal_root == self.transfer_root
            || self.credential_roster.is_empty()
            || self.credential_roster.len() > MAX_AUTHORITY_WORKERS
            || !self
                .credential_roster
                .windows(2)
                .all(|pair| pair[0].node_name < pair[1].node_name)
            || self
                .credential_roster
                .iter()
                .any(|credential| !valid_sha256(&credential.credential_sha256))
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                "invalid distributed research launch declaration",
            ));
        }
        let transfer = ResearchTransferStoreConfig {
            root: self.transfer_root.clone(),
            max_blob_bytes: self.transfer_max_blob_bytes,
            max_total_bytes: self.transfer_max_total_bytes,
            max_blob_count: self.transfer_max_blob_count,
            buffer_bytes: self.transfer_buffer_bytes,
            max_task_allocation_bytes: self.transfer_max_task_allocation_bytes,
        };
        if self.journal_max_key_bytes == 0
            || self.journal_max_record_bytes == 0
            || self.journal_max_records == 0
            || self.journal_max_state_bytes < self.journal_max_record_bytes
            || self.journal_max_stale_tmp_entries == 0
            || self.journal_max_task_allocation_bytes == 0
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::ResourceLimit,
                "invalid research journal limits",
            ));
        }
        transfer.validate().map_err(distributed_persistence_error)?;
        ResearchWorkerCompatibilityPolicy::from_launch(self)?;
        Ok(())
    }

    #[cfg(target_os = "linux")]
    fn journal_config(&self) -> ResearchLocalPersistenceConfig {
        ResearchLocalPersistenceConfig {
            root: self.journal_root.clone(),
            limits: PersistenceLimits {
                max_key_bytes: self.journal_max_key_bytes,
                max_record_bytes: self.journal_max_record_bytes,
                max_records: self.journal_max_records,
                max_state_bytes: self.journal_max_state_bytes,
                max_stale_tmp_entries: self.journal_max_stale_tmp_entries,
                max_task_allocation_bytes: self.journal_max_task_allocation_bytes,
            },
        }
    }

    #[cfg(target_os = "linux")]
    fn transfer_config(&self) -> ResearchTransferStoreConfig {
        ResearchTransferStoreConfig {
            root: self.transfer_root.clone(),
            max_blob_bytes: self.transfer_max_blob_bytes,
            max_total_bytes: self.transfer_max_total_bytes,
            max_blob_count: self.transfer_max_blob_count,
            buffer_bytes: self.transfer_buffer_bytes,
            max_task_allocation_bytes: self.transfer_max_task_allocation_bytes,
        }
    }
}

pub fn load_distributed_research_config(
    path: &Path,
) -> Result<Option<DistributedResearchLaunchConfig>, LabError> {
    let text = std::fs::read_to_string(path).map_err(|error| {
        distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            format!("distributed config read failed: {error}"),
        )
    })?;
    let shared: DistributedSharedConfigFile = toml::from_str(&text).map_err(|error| {
        distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            format!("distributed config decode failed: {error}"),
        )
    })?;
    let _ = (
        shared.env,
        shared.instrument,
        shared.data,
        shared.tushare,
        shared.paths,
        shared.mine,
        shared.factor_warehouse,
    );
    if shared.version != 1 {
        return Err(distributed_error(
            DistributedResearchErrorCode::UnsupportedVersion,
            "shared config version must be 1",
        ));
    }
    let Some(mut launch) = shared.distributed_research else {
        return Ok(None);
    };
    launch.validate()?;
    Ok(Some(launch))
}

pub fn load_research_worker_config(path: &Path) -> Result<ResearchWorkerLaunchConfig, LabError> {
    let text = std::fs::read_to_string(path).map_err(|error| {
        distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            format!("worker config read failed: {error}"),
        )
    })?;
    let shared: WorkerSharedConfigFile = toml::from_str(&text).map_err(|error| {
        distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            format!("worker config decode failed: {error}"),
        )
    })?;
    let value = shared.distributed_worker;
    let endpoint = value.endpoint.parse::<reqwest::Url>().ok();
    if value.format_version != FORMAT_VERSION
        || normalized_node_name(&value.node_name).as_deref() != Some(value.node_name.as_str())
        || endpoint.as_ref().is_none_or(|endpoint| {
            endpoint.scheme() != "http"
                || endpoint
                    .host_str()
                    .is_none_or(|host| host != "127.0.0.1" && host != "localhost" && host != "::1")
                || endpoint.query().is_some()
                || endpoint.fragment().is_some()
                || endpoint.path() != "/"
        })
        || !value.credential_file.is_absolute()
        || !normalized_absolute(&value.cache_root)
        || value.max_concurrent_tasks == 0
        || value.max_concurrent_tasks > MAX_LEASE_BATCH
        || value.capabilities != [ResearchWorkerCapability::CpuMineDataCacheV1]
    {
        return Err(distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            "invalid distributed worker launch declaration",
        ));
    }
    ResearchTransferStoreConfig {
        root: value.cache_root.clone(),
        max_blob_bytes: value.cache_max_blob_bytes,
        max_total_bytes: value.cache_max_total_bytes,
        max_blob_count: value.cache_max_blob_count,
        buffer_bytes: value.cache_buffer_bytes,
        max_task_allocation_bytes: value.cache_max_task_allocation_bytes,
    }
    .validate()
    .map_err(distributed_persistence_error)?;
    Ok(value)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DistributedResearchJournal {
    pub format_version: u16,
    pub coordinator_generation: u64,
    pub next_wave_sequence: u64,
    pub next_session_ordinal: u64,
    pub specs: BTreeMap<MiningWaveSpecId, MiningWaveSpec>,
    pub waves: BTreeMap<MiningWaveId, MiningWave>,
    pub snapshot_descriptors: BTreeMap<MiningDataSnapshotId, ResearchTransferBlobDescriptor>,
    #[serde(default)]
    pub snapshot_datasets: BTreeMap<MiningDataSnapshotId, alfars_core::ids::DatasetHandle>,
    pub task_envelopes: BTreeMap<ResearchTaskId, ResearchTaskEnvelope>,
    #[serde(default)]
    pub task_checkpoints: BTreeMap<ResearchTaskId, ResearchTaskCheckpoint>,
    #[serde(default)]
    pub task_results: BTreeMap<ResearchTaskId, ResearchTaskResult>,
    #[serde(default)]
    pub directed_candidates: BTreeMap<MiningWaveId, Vec<DirectedMineCandidate>>,
    #[serde(default)]
    pub admissions: BTreeMap<MiningWaveId, MiningWaveAdmissionRecord>,
    #[cfg(test)]
    #[serde(default)]
    pub performance_abandons: BTreeMap<String, MiningPerformanceAbandonRecord>,
    pub tasks: BTreeMap<ResearchTaskId, ResearchTaskStatus>,
    pub sessions: BTreeMap<ResearchWorkerId, ResearchWorkerSession>,
    pub session_ordinals: BTreeMap<ResearchWorkerId, u64>,
    pub drain_receipts: BTreeMap<ResearchWorkerId, ResearchWorkerDrainReceipt>,
    pub worker_wave_assignments: BTreeMap<MiningWaveId, BTreeSet<ResearchWorkerId>>,
}

impl DistributedResearchJournal {
    #[cfg(target_os = "linux")]
    pub fn empty() -> Self {
        Self {
            format_version: FORMAT_VERSION,
            coordinator_generation: 0,
            next_wave_sequence: 1,
            next_session_ordinal: 1,
            specs: BTreeMap::new(),
            waves: BTreeMap::new(),
            snapshot_descriptors: BTreeMap::new(),
            snapshot_datasets: BTreeMap::new(),
            task_envelopes: BTreeMap::new(),
            task_checkpoints: BTreeMap::new(),
            task_results: BTreeMap::new(),
            directed_candidates: BTreeMap::new(),
            admissions: BTreeMap::new(),
            #[cfg(test)]
            performance_abandons: BTreeMap::new(),
            tasks: BTreeMap::new(),
            sessions: BTreeMap::new(),
            session_ordinals: BTreeMap::new(),
            drain_receipts: BTreeMap::new(),
            worker_wave_assignments: BTreeMap::new(),
        }
    }
}

pub struct DistributedResearchCoordinator {
    pub journal: DistributedResearchJournal,
    pub journal_store: ResearchLocalPersistenceStore,
    pub transfer_store: ResearchTransferStore,
    pub snapshots:
        BTreeMap<MiningDataSnapshotId, alfars_data::legacy::research::MiningDataSnapshotManifest>,
    pub worker_policy: ResearchWorkerCompatibilityPolicy,
    pub credential_roster: BTreeMap<String, String>,
    pub listen: String,
    pub running: bool,
    pub listener: Option<TcpListener>,
    pub monotonic_deadlines: BTreeMap<ResearchTaskId, u64>,
    pub monotonic_origin: Instant,
    pub last_monotonic_tick: u64,
    pub session_capacities: BTreeMap<ResearchWorkerSessionId, usize>,
    #[cfg(test)]
    pub benchmark_task_assignments: BTreeMap<ResearchTaskId, ResearchWorkerId>,
    #[cfg(test)]
    pub benchmark_active_waves: BTreeSet<MiningWaveId>,
    #[cfg(test)]
    pub benchmark_leasing_paused: bool,
    #[cfg(test)]
    pub benchmark_final_receipt_tick_micros: Option<u64>,
    #[cfg(test)]
    pub benchmark_blob_transfers: Vec<BenchmarkBlobTransfer>,
    #[cfg(test)]
    pub benchmark_blob_transfers_inflight:
        BTreeMap<(ResearchTaskId, String), (ResearchWorkerId, u64, u64)>,
    pub authority: FactorWarehouseCoordinatorAuthority,
}

/// Distributed single-coordinator exclusive authority lease binding a
/// `ResearchRw` [`alfars_warehouse::FactorWarehouseStore`] to its local journal
/// and transfer store (relocated from `alfars-warehouse` in ADR-018 Stage 1a).
pub struct FactorWarehouseCoordinatorAuthority {
    _lease: alfars_warehouse::WarehouseAuthorityLease,
    binding: ResearchCoordinatorAuthorityBinding,
}

impl FactorWarehouseCoordinatorAuthority {
    #[cfg(target_os = "linux")]
    pub fn open(
        warehouse: &alfars_warehouse::FactorWarehouseStore,
        binding: &ResearchCoordinatorAuthorityBinding,
        journal: &ResearchLocalPersistenceStore,
        transfer: &ResearchTransferStore,
    ) -> Result<Self, PersistenceError> {
        binding.validate()?;
        let expected =
            ResearchCoordinatorAuthorityBinding::new(ResearchCoordinatorAuthorityBindingInput {
                journal_root: journal.root(),
                journal_schema: journal.schema(),
                warehouse_format_version: warehouse.config().format_version,
                warehouse_research_namespace: &warehouse.config().research_namespace,
                warehouse_root: &warehouse.config().root,
                transfer_root: transfer.root(),
                credential_set_fingerprint: binding.credential_set_fingerprint.clone(),
                worker_policy_fingerprint: binding.worker_policy_fingerprint.clone(),
            })?;
        if &expected != binding {
            return Err(PersistenceError::AuthorityBindingMismatch(
                "binding roots or warehouse identity differ".into(),
            ));
        }
        let bytes = serde_json::to_vec(binding).map_err(|error| {
            PersistenceError::Internal(format!("authority binding encode failed: {error}"))
        })?;
        let checkpoints = CheckpointStore::from_research_local(journal);
        let owner_key = Checkpoint::new("distributed-research.authority-binding.v1");
        let journal_exists = std::cell::Cell::new(false);
        let lease = warehouse.open_authority_lease(
            &bytes,
            |marker_exists| {
                let journal_owner = match checkpoints.load(&owner_key) {
                    Ok(stored) => Some(stored),
                    Err(PersistenceError::NotFound) => None,
                    Err(error) => return Err(error),
                };
                if journal_owner
                    .as_ref()
                    .is_some_and(|stored| stored.as_slice() != bytes.as_slice())
                {
                    return Err(PersistenceError::AuthorityBindingMismatch(
                        "journal authority owner contains a different binding".into(),
                    ));
                }
                journal_exists.set(journal_owner.is_some());
                if !marker_exists && journal_exists.get() {
                    return Err(PersistenceError::AuthorityBindingMismatch(
                        "journal authority owner exists without warehouse marker".into(),
                    ));
                }
                Ok(())
            },
            || {
                if !journal_exists.get() {
                    checkpoints.insert_if_absent_exact(&owner_key, &bytes)?;
                }
                Ok(())
            },
        )?;
        Ok(Self {
            _lease: lease,
            binding: binding.clone(),
        })
    }

    pub fn binding(&self) -> &ResearchCoordinatorAuthorityBinding {
        &self.binding
    }
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BenchmarkBlobTransfer {
    pub task_id: ResearchTaskId,
    pub worker_id: ResearchWorkerId,
    pub sha256: String,
    pub byte_len: u64,
    pub started_tick_micros: u64,
    pub completed_tick_micros: u64,
}

pub struct ExecutedResearchTask {
    pub checkpoint: ResearchTaskCheckpoint,
    pub checkpoint_bytes: Vec<u8>,
    pub result: ResearchTaskResult,
    pub result_bytes: Vec<u8>,
}

fn read_cached_blob(
    store: &ResearchTransferStore,
    descriptor: &ResearchTransferBlobDescriptor,
    allocation_cap: usize,
) -> Result<Vec<u8>, LabError> {
    let length = usize::try_from(descriptor.byte_len).map_err(|_| {
        distributed_error(
            DistributedResearchErrorCode::ResourceLimit,
            "cached blob length exceeds host width",
        )
    })?;
    if length > allocation_cap {
        return Err(distributed_error(
            DistributedResearchErrorCode::ResourceLimit,
            "cached blob exceeds task allocation cap",
        ));
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(length).map_err(|_| {
        distributed_error(
            DistributedResearchErrorCode::ResourceLimit,
            "cached blob reservation failed",
        )
    })?;
    store
        .open_blob(descriptor)
        .map_err(distributed_persistence_error)?
        .read_to_end(&mut bytes)
        .map_err(|error| {
            distributed_error(
                DistributedResearchErrorCode::Integrity,
                format!("cached blob read failed: {error}"),
            )
        })?;
    if bytes.len() != length {
        return Err(distributed_error(
            DistributedResearchErrorCode::Integrity,
            "cached blob length changed after validation",
        ));
    }
    Ok(bytes)
}

pub fn execute_cached_research_task(
    lease: &ResearchTaskLease,
    cache: &ResearchTransferStore,
    prior_checkpoint: Option<&[u8]>,
) -> Result<ExecutedResearchTask, LabError> {
    struct CacheSource<'a> {
        cache: &'a ResearchTransferStore,
    }

    impl alfars_data::legacy::research::MiningSnapshotMemberSource for CacheSource<'_> {
        fn open_member(
            &self,
            member: &alfars_data::legacy::research::MiningDataSnapshotMember,
        ) -> Result<Box<dyn Read + Send>, alfars_data::DataError> {
            self.cache
                .open_blob(&ResearchTransferBlobDescriptor {
                    format_version: FORMAT_VERSION,
                    sha256: member.sha256.clone(),
                    byte_len: member.byte_len,
                    media_type: ResearchTransferMediaType::DataSnapshotMember,
                })
                .map(|file| Box::new(file) as Box<dyn Read + Send>)
                .map_err(|error| alfars_data::DataError::Contract {
                    detail: format!("verified mining cache member is unavailable: {error}"),
                })
        }
    }

    if lease.format_version != FORMAT_VERSION
        || lease.envelope.format_version != FORMAT_VERSION
        || lease.envelope.kind != ResearchTaskKind::DiscoveryFold
        || lease.envelope.required_capability != ResearchWorkerCapability::CpuMineDataCacheV1
        || lease.envelope.fingerprint.is_empty()
    {
        return Err(distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            "worker lease is not a supported discovery task",
        ));
    }
    let cap = lease.envelope.limits.max_task_allocation_bytes;
    let manifest_bytes = read_cached_blob(cache, &lease.envelope.data_manifest, cap)?;
    let payload_bytes = read_cached_blob(cache, &lease.envelope.payload, cap)?;
    let payload = alfars_mine::DistributedMineDiscoveryPayload::decode_canonical(&payload_bytes)
        .map_err(|error| {
            distributed_error(
                DistributedResearchErrorCode::Integrity,
                format!("cached Mine payload is invalid: {error:?}"),
            )
        })?;
    if !mine_payload_matches_envelope(&payload, &lease.envelope)? {
        return Err(distributed_error(
            DistributedResearchErrorCode::Integrity,
            "cached Mine payload differs from its task envelope",
        ));
    }
    let data = alfars_data::legacy::research::MiningTaskDataView::from_verified_cache(
        &manifest_bytes,
        &lease.envelope.data_snapshot_id,
        &lease.envelope.permitted_date_images,
        &CacheSource { cache },
        lease.envelope.limits.max_manifest_bytes,
        cap,
    )
    .map_err(|error| {
        distributed_error(
            DistributedResearchErrorCode::Integrity,
            format!("cached mining Data view is invalid: {error}"),
        )
    })?;
    let checkpoint =
        alfars_mine::DistributedMineCheckpoint::started(&payload).map_err(|error| {
            distributed_error(
                DistributedResearchErrorCode::Internal,
                format!("Mine checkpoint construction failed: {error:?}"),
            )
        })?;
    let checkpoint_bytes = checkpoint.encode_canonical().map_err(|error| {
        distributed_error(
            DistributedResearchErrorCode::Internal,
            format!("Mine checkpoint encoding failed: {error:?}"),
        )
    })?;
    if data.permitted_date_image_count() != 2 {
        return Err(distributed_error(
            DistributedResearchErrorCode::InvalidResult,
            "distributed Mine task requires exactly two permitted date images",
        ));
    }
    let to_portable = |role: alfars_data::legacy::research::MiningDateImageRole,
                       window: alfars_core::time::DateRange|
     -> Result<alfars_mine::PortableMiningPhase, LabError> {
        let phase = data
            .portable_phase(role, window, &payload.request.fields)
            .map_err(|error| match error {
                alfars_data::DataError::ResourceLimit { .. } => distributed_error(
                    DistributedResearchErrorCode::ResourceLimit,
                    format!("distributed Mine phase resource limit: {error}"),
                ),
                other => distributed_error(
                    DistributedResearchErrorCode::InvalidResult,
                    format!("distributed Mine phase extraction failed: {other}"),
                ),
            })?;
        Ok(alfars_mine::PortableMiningPhase {
            panel: phase.panel,
            returns: phase.returns,
            input_fingerprint: phase.input_fingerprint,
            cutoff_micros: phase.cutoff_micros,
            generation: phase.generation,
            calendar_fingerprint: phase.calendar_fingerprint,
        })
    };
    let train_phase = to_portable(
        alfars_data::legacy::research::MiningDateImageRole::Train,
        payload.request.train,
    )?;
    let validation_phase = to_portable(
        alfars_data::legacy::research::MiningDateImageRole::Validation,
        payload.request.validation,
    )?;
    let record = if let Some(bytes) = prior_checkpoint {
        let restored =
            alfars_mine::DistributedMineCheckpoint::decode_canonical(bytes).map_err(|error| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    format!("Mine checkpoint replay failed: {error:?}"),
                )
            })?;
        alfars_mine::MineEngine::resume_distributed_task(
            &payload,
            &restored,
            train_phase,
            validation_phase,
        )
    } else {
        alfars_mine::MineEngine::execute_distributed_task(&payload, train_phase, validation_phase)
    }
    .map_err(|error| {
        distributed_error(
            DistributedResearchErrorCode::InvalidResult,
            format!("distributed Mine execution failed: {error:?}"),
        )
    })?;
    let result_bytes = record.encode_canonical().map_err(|error| {
        distributed_error(
            DistributedResearchErrorCode::InvalidResult,
            format!("distributed Mine result encoding failed: {error}"),
        )
    })?;
    let result_len = u64::try_from(result_bytes.len()).map_err(|_| {
        distributed_error(
            DistributedResearchErrorCode::ResourceLimit,
            "distributed Mine result length exceeds u64",
        )
    })?;
    if result_len > lease.envelope.limits.max_result_bytes
        || result_len > lease.envelope.limits.max_transfer_blob_bytes
    {
        return Err(distributed_error(
            DistributedResearchErrorCode::ResourceLimit,
            "distributed Mine result exceeds its output cap",
        ));
    }
    let checkpoint_descriptor = ResearchTransferBlobDescriptor {
        format_version: FORMAT_VERSION,
        sha256: format!("{:x}", Sha256::digest(&checkpoint_bytes)),
        byte_len: u64::try_from(checkpoint_bytes.len()).map_err(|_| {
            distributed_error(
                DistributedResearchErrorCode::ResourceLimit,
                "Mine checkpoint length exceeds u64",
            )
        })?,
        media_type: ResearchTransferMediaType::MineDiscoveryCheckpoint,
    };
    let result_descriptor = ResearchTransferBlobDescriptor {
        format_version: FORMAT_VERSION,
        sha256: format!("{:x}", Sha256::digest(&result_bytes)),
        byte_len: result_len,
        media_type: ResearchTransferMediaType::MineDiscoveryResult,
    };
    Ok(ExecutedResearchTask {
        checkpoint: ResearchTaskCheckpoint {
            format_version: FORMAT_VERSION,
            task_id: lease.envelope.task_id.clone(),
            sequence: checkpoint.sequence,
            task_fingerprint: lease.envelope.fingerprint.clone(),
            payload: checkpoint_descriptor,
        },
        checkpoint_bytes,
        result: ResearchTaskResult {
            format_version: FORMAT_VERSION,
            task_id: lease.envelope.task_id.clone(),
            task_fingerprint: lease.envelope.fingerprint.clone(),
            semantic_owner_kind: ResearchSemanticOwnerKind::MineRun,
            semantic_owner_id: record.deterministic_fingerprint,
            semantic_owner_sha256: result_descriptor.sha256.clone(),
            payload: result_descriptor,
        },
        result_bytes,
    })
}

pub(super) fn mine_semantic_task_fingerprint(
    data_snapshot_id: &MiningDataSnapshotId,
    request_ordinal: u32,
    request_fingerprint: &str,
    deterministic_seed: u64,
    max_task_allocation_bytes: usize,
) -> Result<String, LabError> {
    hash_canonical(
        b"alfars.distributed-mine-semantic-task\0",
        &(
            FORMAT_VERSION,
            data_snapshot_id,
            request_ordinal,
            request_fingerprint,
            deterministic_seed,
            max_task_allocation_bytes,
        ),
    )
}

fn mine_payload_matches_envelope(
    payload: &alfars_mine::DistributedMineDiscoveryPayload,
    envelope: &ResearchTaskEnvelope,
) -> Result<bool, LabError> {
    let request_fingerprint = payload
        .request
        .deterministic_fingerprint()
        .map_err(|detail| {
            distributed_error(DistributedResearchErrorCode::InvalidRequest, detail)
        })?;
    let request_bytes = payload.request.encode_canonical().map_err(|detail| {
        distributed_error(DistributedResearchErrorCode::InvalidRequest, detail)
    })?;
    let request_owner = envelope
        .input_owners
        .iter()
        .find(|owner| owner.kind == ResearchTaskInputKind::MineRun);
    let expected_semantic = mine_semantic_task_fingerprint(
        &envelope.data_snapshot_id,
        envelope.ordinal,
        &request_fingerprint,
        envelope.deterministic_seed,
        envelope.limits.max_task_allocation_bytes,
    )?;
    Ok(payload.request_ordinal == envelope.ordinal
        && payload.deterministic_seed == envelope.deterministic_seed
        && payload.max_task_allocation_bytes == envelope.limits.max_task_allocation_bytes
        && payload.task_fingerprint == expected_semantic
        && request_owner.is_some_and(|owner| {
            owner.owner_id == request_fingerprint
                && owner.owner_sha256 == format!("{:x}", Sha256::digest(&request_bytes))
        }))
}

fn committed_mine_payload(
    coordinator: &DistributedResearchCoordinator,
    envelope: &ResearchTaskEnvelope,
) -> Result<alfars_mine::DistributedMineDiscoveryPayload, LabError> {
    let bytes = read_cached_blob(
        &coordinator.transfer_store,
        &envelope.payload,
        envelope.limits.max_task_allocation_bytes,
    )?;
    let payload = alfars_mine::DistributedMineDiscoveryPayload::decode_canonical(&bytes).map_err(
        |error| {
            distributed_error(
                DistributedResearchErrorCode::Integrity,
                format!("committed Mine payload is invalid: {error:?}"),
            )
        },
    )?;
    if !mine_payload_matches_envelope(&payload, envelope)? {
        return Err(distributed_error(
            DistributedResearchErrorCode::Integrity,
            "committed Mine payload differs from its task envelope",
        ));
    }
    Ok(payload)
}

impl DistributedResearchCoordinator {
    #[cfg(target_os = "linux")]
    pub fn open(
        launch: &DistributedResearchLaunchConfig,
        opened_at: Timestamp,
        warehouse: &alfars_warehouse::FactorWarehouseStore,
    ) -> Result<Self, LabError> {
        let journal_store = ResearchLocalPersistenceStore::open(
            &launch.journal_config(),
            launch.journal_schema.clone(),
        )
        .map_err(distributed_persistence_error)?;
        let transfer_store = ResearchTransferStore::open(&launch.transfer_config())
            .map_err(distributed_persistence_error)?;
        let worker_policy = ResearchWorkerCompatibilityPolicy::from_launch(launch)?;
        let credential_set_fingerprint = hash_canonical(
            b"alfars.research-worker-credential-set\0",
            &launch
                .credential_roster
                .iter()
                .map(|entry| (entry.node_name.as_str(), entry.credential_sha256.as_str()))
                .collect::<Vec<_>>(),
        )?;
        let binding =
            ResearchCoordinatorAuthorityBinding::new(ResearchCoordinatorAuthorityBindingInput {
                journal_root: journal_store.root(),
                journal_schema: journal_store.schema(),
                warehouse_format_version: warehouse.config().format_version,
                warehouse_research_namespace: &warehouse.config().research_namespace,
                warehouse_root: &warehouse.config().root,
                transfer_root: transfer_store.root(),
                credential_set_fingerprint,
                worker_policy_fingerprint: worker_policy.deterministic_fingerprint.clone(),
            })
            .map_err(distributed_persistence_error)?;
        let authority = FactorWarehouseCoordinatorAuthority::open(
            warehouse,
            &binding,
            &journal_store,
            &transfer_store,
        )
        .map_err(distributed_persistence_error)?;
        let checkpoints = CheckpointStore::from_research_local(&journal_store);
        let mut journal =
            match checkpoints.load(&Checkpoint::new("distributed-research.journal.v1")) {
                Ok(bytes) => serde_json::from_slice::<DistributedResearchJournal>(&bytes).map_err(
                    |error| {
                        distributed_error(
                            DistributedResearchErrorCode::Integrity,
                            format!("distributed journal decode failed: {error}"),
                        )
                    },
                )?,
                Err(alfars_persistence::PersistenceError::NotFound) => {
                    DistributedResearchJournal::empty()
                }
                Err(error) => return Err(distributed_persistence_error(error)),
            };
        if journal.format_version != FORMAT_VERSION {
            return Err(distributed_error(
                DistributedResearchErrorCode::UnsupportedVersion,
                "unsupported distributed journal version",
            ));
        }
        journal.coordinator_generation =
            journal
                .coordinator_generation
                .checked_add(1)
                .ok_or_else(|| {
                    distributed_error(
                        DistributedResearchErrorCode::Internal,
                        "coordinator generation overflow",
                    )
                })?;
        let mut released_by_worker = BTreeMap::<ResearchWorkerId, usize>::new();
        for status in journal.tasks.values_mut() {
            if matches!(
                status.state,
                ResearchTaskState::Leased | ResearchTaskState::Checkpointed
            ) {
                if let Some(session_id) = status.worker_session_id.as_ref()
                    && let Some((worker_id, _)) = journal
                        .sessions
                        .iter()
                        .find(|(_, session)| &session.session_id == session_id)
                {
                    *released_by_worker.entry(worker_id.clone()).or_default() += 1;
                }
                status.state = ResearchTaskState::Ready;
                status.worker_session_id = None;
            }
        }
        for (worker_id, session) in &mut journal.sessions {
            if session.state != ResearchWorkerState::Offline {
                session.state = ResearchWorkerState::Offline;
                journal.drain_receipts.insert(
                    worker_id.clone(),
                    ResearchWorkerDrainReceipt {
                        format_version: FORMAT_VERSION,
                        worker_id: worker_id.clone(),
                        session_id: session.session_id.clone(),
                        state: ResearchWorkerState::Offline,
                        active_task_count: 0,
                        released_task_count: released_by_worker
                            .get(worker_id)
                            .copied()
                            .unwrap_or(0),
                        at: opened_at,
                    },
                );
            }
        }
        let bytes = serde_json::to_vec(&journal).map_err(|error| {
            distributed_error(
                DistributedResearchErrorCode::Internal,
                format!("distributed journal encode failed: {error}"),
            )
        })?;
        checkpoints
            .save(&Checkpoint::new("distributed-research.journal.v1"), &bytes)
            .map_err(distributed_persistence_error)?;
        let mut snapshots = BTreeMap::new();
        for (snapshot_id, descriptor) in &journal.snapshot_descriptors {
            let mut file = transfer_store
                .open_blob(descriptor)
                .map_err(distributed_persistence_error)?;
            let byte_len = usize::try_from(descriptor.byte_len).map_err(|_| {
                distributed_error(
                    DistributedResearchErrorCode::ResourceLimit,
                    "snapshot manifest length exceeds host width",
                )
            })?;
            if byte_len > launch.journal_max_task_allocation_bytes {
                return Err(distributed_error(
                    DistributedResearchErrorCode::ResourceLimit,
                    "snapshot manifest exceeds journal task cap",
                ));
            }
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(byte_len).map_err(|_| {
                distributed_error(
                    DistributedResearchErrorCode::ResourceLimit,
                    "snapshot manifest restart reservation failed",
                )
            })?;
            file.read_to_end(&mut bytes).map_err(|error| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    format!("snapshot manifest restart read failed: {error}"),
                )
            })?;
            let manifest =
                alfars_data::legacy::research::MiningDataSnapshotManifest::decode_canonical(
                    &bytes,
                    descriptor.byte_len,
                    launch.journal_max_task_allocation_bytes,
                )
                .map_err(|error| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        format!("snapshot manifest restart validation failed: {error}"),
                    )
                })?;
            if &manifest.id != snapshot_id {
                return Err(distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "snapshot manifest journal key mismatch",
                ));
            }
            snapshots.insert(snapshot_id.clone(), manifest);
        }
        Ok(Self {
            journal,
            journal_store,
            transfer_store,
            snapshots,
            worker_policy,
            credential_roster: launch
                .credential_roster
                .iter()
                .map(|entry| (entry.node_name.clone(), entry.credential_sha256.clone()))
                .collect(),
            listen: launch.listen.clone(),
            running: false,
            listener: None,
            monotonic_deadlines: BTreeMap::new(),
            monotonic_origin: Instant::now(),
            last_monotonic_tick: 0,
            session_capacities: BTreeMap::new(),
            #[cfg(test)]
            benchmark_task_assignments: BTreeMap::new(),
            #[cfg(test)]
            benchmark_active_waves: BTreeSet::new(),
            #[cfg(test)]
            benchmark_leasing_paused: false,
            #[cfg(test)]
            benchmark_final_receipt_tick_micros: None,
            #[cfg(test)]
            benchmark_blob_transfers: Vec::new(),
            #[cfg(test)]
            benchmark_blob_transfers_inflight: BTreeMap::new(),
            authority,
        })
    }

    pub fn persist(&self) -> Result<(), LabError> {
        self.persist_journal(&self.journal)
    }

    pub fn persist_journal(&self, journal: &DistributedResearchJournal) -> Result<(), LabError> {
        let bytes = serde_json::to_vec(journal).map_err(|error| {
            distributed_error(
                DistributedResearchErrorCode::Internal,
                format!("distributed journal encode failed: {error}"),
            )
        })?;
        CheckpointStore::from_research_local(&self.journal_store)
            .save(&Checkpoint::new("distributed-research.journal.v1"), &bytes)
            .map_err(distributed_persistence_error)
    }

    fn monotonic_now(&mut self) -> Result<u64, LabError> {
        let observed =
            u64::try_from(self.monotonic_origin.elapsed().as_micros()).map_err(|_| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "coordinator monotonic clock exceeds u64",
                )
            })?;
        if observed < self.last_monotonic_tick {
            return Err(distributed_error(
                DistributedResearchErrorCode::Integrity,
                "coordinator monotonic clock moved backward",
            ));
        }
        self.last_monotonic_tick = observed;
        Ok(observed)
    }

    fn expired_tasks(&self, now: u64) -> Vec<ResearchTaskId> {
        self.monotonic_deadlines
            .iter()
            .filter_map(|(task_id, deadline)| (now >= *deadline).then_some(task_id.clone()))
            .collect()
    }

    fn validate_live_lease(
        &mut self,
        lease: &ResearchTaskLease,
    ) -> Result<
        (
            u64,
            ResearchWorkerId,
            ResearchWorkerState,
            ResearchTaskStatus,
        ),
        LabError,
    > {
        if lease.format_version != FORMAT_VERSION
            || ResearchTaskLease::fixed_timing() != (lease.lease_ttl, lease.renew_after)
            || self.journal.task_envelopes.get(&lease.envelope.task_id) != Some(&lease.envelope)
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::Integrity,
                "lease envelope differs from the committed authority owner",
            ));
        }
        if lease.coordinator_generation != self.journal.coordinator_generation {
            return Err(distributed_error(
                DistributedResearchErrorCode::StaleGeneration,
                "lease belongs to a stale coordinator generation",
            ));
        }
        let (worker_id, session) = self
            .journal
            .sessions
            .iter()
            .find(|(_, session)| session.session_id == lease.worker_session_id)
            .map(|(worker_id, session)| (worker_id.clone(), session.clone()))
            .ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::StaleSession,
                    "lease worker session is not current",
                )
            })?;
        let status = self
            .journal
            .tasks
            .get(&lease.envelope.task_id)
            .cloned()
            .ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::NotFound,
                    "lease task is not committed",
                )
            })?;
        if status.worker_session_id.as_ref() != Some(&lease.worker_session_id) {
            return Err(distributed_error(
                DistributedResearchErrorCode::StaleSession,
                "lease no longer owns the task session",
            ));
        }
        if status.fencing_epoch != lease.fencing_epoch {
            return Err(distributed_error(
                DistributedResearchErrorCode::StaleFence,
                "lease fencing epoch is stale",
            ));
        }
        if !matches!(
            status.state,
            ResearchTaskState::Leased | ResearchTaskState::Checkpointed
        ) {
            return Err(distributed_error(
                DistributedResearchErrorCode::Conflict,
                "lease task is not mutable",
            ));
        }
        let now = self.monotonic_now()?;
        let deadline = self
            .monotonic_deadlines
            .get(&lease.envelope.task_id)
            .copied()
            .ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::LeaseExpired,
                    "lease has no live monotonic deadline",
                )
            })?;
        if now >= deadline {
            return Err(distributed_error(
                DistributedResearchErrorCode::LeaseExpired,
                "lease reached its monotonic deadline",
            ));
        }
        Ok((now, worker_id, session.state, status))
    }
}

#[cfg(not(target_os = "linux"))]
pub fn from_distributed_config(
    clock: Box<dyn alfars_core::time::Clock>,
    launch: DistributedResearchLaunchConfig,
    data_env: alfars_data::AssembledDataEnv,
    factor_warehouse: alfars_warehouse::FactorWarehouseConfig,
    profile: FactorResearchProfile,
    audit: alfars_audit::AuditEngine,
) -> Result<(AlfarsLab, DistributedResearchCoordinator), LabError> {
    let _ = (clock, launch, data_env, factor_warehouse, profile, audit);
    Err(distributed_error(
        DistributedResearchErrorCode::UnsupportedCapability,
        "research coordinator authority requires Linux",
    ))
}

#[cfg(target_os = "linux")]
pub fn from_distributed_config(
    clock: Box<dyn alfars_core::time::Clock>,
    mut launch: DistributedResearchLaunchConfig,
    data_env: alfars_data::AssembledDataEnv,
    factor_warehouse: alfars_warehouse::FactorWarehouseConfig,
    profile: FactorResearchProfile,
    audit: alfars_audit::AuditEngine,
) -> Result<(AlfarsLab, DistributedResearchCoordinator), LabError> {
    launch.validate()?;
    let opened_at = clock.now();
    let route_1d = data_env
        .routes
        .get("1d")
        .or(data_env.master_source.as_ref())
        .cloned()
        .unwrap_or_else(|| "none".to_string());
    let version = alfars_core::ids::DataVersion {
        dataset: alfars_core::ids::DatasetHandle::new(1),
        schema: alfars_core::ids::SchemaVersion { major: 1, minor: 0 },
        fingerprint: format!("config:{}:{route_1d}", data_env.scope),
        created_at: Timestamp::from_micros(0),
        supersedes: None,
    };
    let profile_name = data_env.scope.clone();
    let persistence = alfars_persistence::PersistenceStore::new(
        alfars_core::ids::StorageHandle::new(1),
        "distributed-authority-local-scheduler-v1".into(),
    );
    let mut lab = AlfarsLab::new(clock, persistence, audit);
    lab.bind_data_pool(alfars_data::DataPool::new(version));
    lab.bind_profile(&profile_name, None);
    lab.bind_data_env(data_env);
    let warehouse = alfars_warehouse::FactorWarehouseStore::open(&factor_warehouse)
        .map_err(|error| LabError::Internal(format!("factor warehouse open: {error}")))?;
    warehouse
        .initialize()
        .map_err(|error| LabError::Internal(format!("factor warehouse initialize: {error}")))?;
    let coordinator = DistributedResearchCoordinator::open(&launch, opened_at, &warehouse)?;
    let scheduler_store = coordinator.journal_store.clone();
    lab.bind_factor_warehouse_store(warehouse, profile)?;
    lab.set_scheduler_checkpoint_store(Some(scheduler_store));
    Ok((lab, coordinator))
}

impl DistributedResearchCoordinator {
    pub fn is_running(&self) -> bool {
        self.running
    }

    pub fn authenticate_research_credential(
        &self,
        credential_sha256: &str,
    ) -> Result<String, LabError> {
        let coordinator = self;
        coordinator
            .credential_roster
            .iter()
            .find_map(|(node, expected)| {
                (expected.as_bytes() == credential_sha256.as_bytes()).then_some(node.clone())
            })
            .ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::AuthenticationFailed,
                    "worker credential is not admitted",
                )
            })
    }

    pub fn research_session_node(
        &self,
        session_id: &ResearchWorkerSessionId,
    ) -> Result<String, LabError> {
        let coordinator = self;
        coordinator
            .journal
            .sessions
            .values()
            .find_map(|session| {
                (&session.session_id == session_id).then_some(session.node_name.clone())
            })
            .ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::StaleSession,
                    "worker session is not current",
                )
            })
    }

    fn validate_blob_authorization(
        &mut self,
        authorization: &ResearchBlobLeaseAuthorization,
    ) -> Result<ResearchTaskEnvelope, LabError> {
        let coordinator = self;
        if authorization.format_version != FORMAT_VERSION
            || authorization.coordinator_generation != coordinator.journal.coordinator_generation
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::StaleGeneration,
                "blob authorization belongs to a stale coordinator generation",
            ));
        }
        let envelope = coordinator
            .journal
            .task_envelopes
            .get(&authorization.task_id)
            .cloned()
            .ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::NotFound,
                    "blob authorization task is not committed",
                )
            })?;
        let status = coordinator
            .journal
            .tasks
            .get(&authorization.task_id)
            .ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::NotFound,
                    "blob authorization status is missing",
                )
            })?;
        if envelope.fingerprint != authorization.task_fingerprint
            || status.worker_session_id.as_ref() != Some(&authorization.worker_session_id)
            || status.fencing_epoch != authorization.fencing_epoch
            || !matches!(
                status.state,
                ResearchTaskState::Leased | ResearchTaskState::Checkpointed
            )
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::StaleFence,
                "blob authorization does not own the current task fence",
            ));
        }
        let now = coordinator.monotonic_now()?;
        if coordinator
            .monotonic_deadlines
            .get(&authorization.task_id)
            .is_none_or(|deadline| now >= *deadline)
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::LeaseExpired,
                "blob authorization lease expired",
            ));
        }
        Ok(envelope)
    }

    pub fn open_research_task_blob(
        &mut self,
        authorization: &ResearchBlobLeaseAuthorization,
        sha256: &str,
    ) -> Result<(ResearchTransferBlobDescriptor, std::fs::File), LabError> {
        if !valid_sha256(sha256) {
            return Err(distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                "blob path digest must be lowercase SHA-256",
            ));
        }
        let envelope = self.validate_blob_authorization(authorization)?;
        let coordinator = self;
        let descriptor = if envelope.data_manifest.sha256 == sha256 {
            envelope.data_manifest.clone()
        } else if envelope.payload.sha256 == sha256 {
            envelope.payload.clone()
        } else {
            let manifest = coordinator
                .snapshots
                .get(&envelope.data_snapshot_id)
                .ok_or_else(|| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        "task snapshot manifest is missing",
                    )
                })?;
            let member = manifest
                .members
                .iter()
                .find(|member| member.sha256 == sha256)
                .ok_or_else(|| {
                    distributed_error(
                        DistributedResearchErrorCode::ScopeMismatch,
                        "blob is outside the task input closure",
                    )
                })?;
            let image = manifest
                .date_images
                .get(usize::try_from(member.date_image_ordinal).map_err(|_| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        "snapshot image ordinal exceeds host width",
                    )
                })?)
                .ok_or_else(|| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        "snapshot member image ordinal is invalid",
                    )
                })?;
            if !envelope.permitted_date_images.contains(image) {
                return Err(distributed_error(
                    DistributedResearchErrorCode::ScopeMismatch,
                    "snapshot member is outside the task date images",
                ));
            }
            ResearchTransferBlobDescriptor {
                format_version: FORMAT_VERSION,
                sha256: member.sha256.clone(),
                byte_len: member.byte_len,
                media_type: ResearchTransferMediaType::DataSnapshotMember,
            }
        };
        let file = coordinator
            .transfer_store
            .open_blob(&descriptor)
            .map_err(distributed_persistence_error)?;
        Ok((descriptor, file))
    }

    #[cfg(test)]
    pub fn begin_benchmark_blob_transfer(
        &mut self,
        authorization: &ResearchBlobLeaseAuthorization,
        descriptor: &ResearchTransferBlobDescriptor,
    ) -> Result<(), LabError> {
        let now = {
            let coordinator = &mut *self;
            coordinator.monotonic_now()?
        };
        let coordinator = self;
        let worker_id = coordinator
            .journal
            .sessions
            .iter()
            .find_map(|(worker_id, session)| {
                (session.session_id == authorization.worker_session_id).then_some(worker_id.clone())
            })
            .ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::StaleSession,
                    "benchmark transfer session is not registered",
                )
            })?;
        let key = (authorization.task_id.clone(), descriptor.sha256.clone());
        match coordinator.benchmark_blob_transfers_inflight.entry(key) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert((worker_id, descriptor.byte_len, now));
            }
            std::collections::btree_map::Entry::Occupied(_) => {
                return Err(distributed_error(
                    DistributedResearchErrorCode::Conflict,
                    "benchmark blob transfer was started twice before completion",
                ));
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn finish_benchmark_blob_transfer(
        &mut self,
        authorization: &ResearchBlobLeaseAuthorization,
        descriptor: &ResearchTransferBlobDescriptor,
    ) -> Result<(), LabError> {
        let now = {
            let coordinator = &mut *self;
            coordinator.monotonic_now()?
        };
        let coordinator = self;
        let key = (authorization.task_id.clone(), descriptor.sha256.clone());
        let (worker_id, byte_len, started_tick_micros) = coordinator
            .benchmark_blob_transfers_inflight
            .get(&key)
            .cloned()
            .ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "benchmark blob transfer completion has no matching grant",
                )
            })?;
        if byte_len != descriptor.byte_len || now < started_tick_micros {
            return Err(distributed_error(
                DistributedResearchErrorCode::Integrity,
                "benchmark blob transfer completion differs from its grant",
            ));
        }
        coordinator.benchmark_blob_transfers_inflight.remove(&key);
        coordinator
            .benchmark_blob_transfers
            .push(BenchmarkBlobTransfer {
                task_id: authorization.task_id.clone(),
                worker_id,
                sha256: descriptor.sha256.clone(),
                byte_len,
                started_tick_micros,
                completed_tick_micros: now,
            });
        Ok(())
    }

    pub fn admit_research_task_blob<R: Read>(
        &mut self,
        authorization: &ResearchBlobLeaseAuthorization,
        descriptor: &ResearchTransferBlobDescriptor,
        reader: &mut R,
    ) -> Result<ResearchBlobUploadReceipt, LabError> {
        let envelope = self.validate_blob_authorization(authorization)?;
        if descriptor.format_version != FORMAT_VERSION
            || !matches!(
                descriptor.media_type,
                ResearchTransferMediaType::MineDiscoveryCheckpoint
                    | ResearchTransferMediaType::MineDiscoveryResult
            )
            || descriptor.byte_len > envelope.limits.max_transfer_blob_bytes
            || (descriptor.media_type == ResearchTransferMediaType::MineDiscoveryCheckpoint
                && descriptor.byte_len > envelope.limits.max_checkpoint_bytes)
            || (descriptor.media_type == ResearchTransferMediaType::MineDiscoveryResult
                && descriptor.byte_len > envelope.limits.max_result_bytes)
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::ScopeMismatch,
                "blob upload is outside the task output capability",
            ));
        }
        let coordinator = &mut *self;
        let staged = coordinator
            .transfer_store
            .stage(descriptor, reader)
            .map_err(distributed_persistence_error)?;
        self.validate_blob_authorization(authorization)?;
        staged.publish().map_err(distributed_persistence_error)?;
        Ok(ResearchBlobUploadReceipt {
            format_version: FORMAT_VERSION,
            authorization: authorization.clone(),
            descriptor: descriptor.clone(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn append_research_audit(
        &self,
        lab: &mut AlfarsLab,
        kind: crate::coordination_audit::ResearchCoordinationAuditKind,
        wave_id: Option<MiningWaveId>,
        worker_id: Option<ResearchWorkerId>,
        session_id: Option<ResearchWorkerSessionId>,
        task_id: Option<ResearchTaskId>,
        fencing_epoch: Option<u64>,
        mut owner_ids: Vec<String>,
        error: Option<DistributedResearchErrorCode>,
    ) -> Result<(), LabError> {
        owner_ids.sort_unstable();
        owner_ids.dedup();
        let coordinator = self;
        let payload = crate::coordination_audit::ResearchCoordinationAudit {
            format_version: FORMAT_VERSION,
            kind,
            authority_id: coordinator.authority.binding().authority_id.clone(),
            coordinator_generation: coordinator.journal.coordinator_generation,
            wave_id,
            worker_id,
            session_id,
            task_id,
            fencing_epoch,
            owner_ids,
            error,
        };
        let payload_bytes = alfars_core::codec::canonical_json::canonical_json_to_vec_bounded(
            &payload,
            crate::coordination_audit::MAX_RESEARCH_AUDIT_BYTES,
        )
        .map_err(|codec_error| {
            distributed_error(
                DistributedResearchErrorCode::Internal,
                format!("distributed coordination audit encode failed: {codec_error}"),
            )
        })?;
        let payload_json = String::from_utf8(payload_bytes).map_err(|utf8_error| {
            distributed_error(
                DistributedResearchErrorCode::Internal,
                format!("distributed coordination audit utf8 failed: {utf8_error}"),
            )
        })?;
        lab.audit_engine_mut()
            .append(
                &alfars_audit::AuditEventKind::ResearchCoordination,
                "distributed-coordinator",
                &alfars_audit::AuditPayload::Structured {
                    schema: crate::coordination_audit::RESEARCH_COORDINATION_AUDIT_SCHEMA
                        .to_string(),
                    payload_json,
                },
            )
            .map(|_| ())
            .map_err(|audit_error| {
                distributed_error(
                    DistributedResearchErrorCode::Internal,
                    format!("distributed coordination audit append failed: {audit_error}"),
                )
            })
    }

    pub fn start_research_coordinator(&mut self, lab: &mut AlfarsLab) -> Result<String, LabError> {
        let (listen, opened) = {
            let coordinator = &mut *self;
            coordinator
                .authority
                .binding()
                .validate()
                .map_err(distributed_persistence_error)?;
            if coordinator.running {
                (coordinator.listen.clone(), false)
            } else {
                let listener = TcpListener::bind(&coordinator.listen).map_err(|error| {
                    distributed_error(
                        DistributedResearchErrorCode::AuthorityBusy,
                        format!("coordinator loopback bind failed: {error}"),
                    )
                })?;
                listener.set_nonblocking(true).map_err(|error| {
                    distributed_error(
                        DistributedResearchErrorCode::Internal,
                        format!("coordinator listener setup failed: {error}"),
                    )
                })?;
                coordinator.listen = listener
                    .local_addr()
                    .map_err(|error| {
                        distributed_error(
                            DistributedResearchErrorCode::Internal,
                            format!("coordinator listener identity failed: {error}"),
                        )
                    })?
                    .to_string();
                coordinator.listener = Some(listener);
                coordinator.running = true;
                (coordinator.listen.clone(), true)
            }
        };
        if opened {
            self.append_research_audit(
                lab,
                crate::coordination_audit::ResearchCoordinationAuditKind::AuthorityOpened,
                None,
                None,
                None,
                None,
                None,
                Vec::new(),
                None,
            )?;
        }
        Ok(listen)
    }

    pub fn research_listener_clone(&self) -> Result<TcpListener, LabError> {
        self.listener
            .as_ref()
            .ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::CoordinatorUnavailable,
                    "research coordinator listener is not running",
                )
            })?
            .try_clone()
            .map_err(|error| {
                distributed_error(
                    DistributedResearchErrorCode::Internal,
                    format!("coordinator listener clone failed: {error}"),
                )
            })
    }

    pub fn research_coordinator_endpoint(&self) -> Result<String, LabError> {
        self.running.then(|| self.listen.clone()).ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::CoordinatorUnavailable,
                "research coordinator is not running",
            )
        })
    }

    pub fn stop_research_coordinator(&mut self) -> Result<(), LabError> {
        let coordinator = self;
        if coordinator.journal.waves.values().any(|wave| {
            !matches!(
                wave.state,
                MiningWaveState::Published | MiningWaveState::Aborted
            )
        }) || coordinator
            .journal
            .sessions
            .values()
            .any(|session| session.state != ResearchWorkerState::Offline)
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::Conflict,
                "coordinator stop requires terminal waves and Offline workers",
            ));
        }
        coordinator.listener = None;
        coordinator.running = false;
        Ok(())
    }

    pub fn create_mining_snapshot(
        &mut self,
        lab: &mut AlfarsLab,
        dataset: &str,
        profile: &FactorResearchProfile,
        limits: &DistributedTaskLimits,
    ) -> Result<(MiningDataSnapshotId, FactorResearchScopeId, Vec<u64>), LabError> {
        profile.validate()?;
        limits.validate()?;
        if lab.factor_research_profile().ok().as_ref() != Some(profile) {
            return Err(distributed_error(
                DistributedResearchErrorCode::ScopeMismatch,
                "snapshot profile does not match the bound authority profile",
            ));
        }
        let research = lab.research_ctx().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                "create_mining_snapshot requires an adjudicated research cutoff",
            )
        })?;
        let visibility = alfars_core::time::VisibilityCtx::Research(research);
        let definitions = lab.load_universes()?;
        let definition = definitions.get(&profile.universe).ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::ScopeMismatch,
                "profile universe is not defined in this Lab",
            )
        })?;
        let cutoff = lab.epoch_cutoff().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                "research cutoff is missing",
            )
        })?;
        let epoch_generation = u64::from(lab.epoch_generation());
        let data_env = lab.data_env_mut().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::CoordinatorUnavailable,
                "distributed authority has no assembled Data environment",
            )
        })?;
        let dataset_handle = data_env
            .env
            .datasets
            .iter()
            .find_map(|(name, handle)| (name == dataset).then_some(*handle))
            .ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::NotFound,
                    format!("mining dataset {dataset:?} is not registered"),
                )
            })?;
        let root = alfars_data::configured_tushare_dataset_root(
            &data_env.env.dataset_sources,
            &data_env.env.tushare_roots,
            dataset,
        )
        .ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::ScopeMismatch,
                "mining dataset is not the registered Tushare source",
            )
        })?;
        let lake =
            alfars_data::legacy::research::universe::UniverseLake::from_root(PathBuf::from(root));
        let selection = lake
            .resolve_selection(definition)
            .map_err(AlfarsLab::universe_err)?;
        let calendar = data_env.env.bound_calendar().map_err(|error| {
            distributed_error(
                DistributedResearchErrorCode::ScopeMismatch,
                format!("mining calendar unavailable: {error}"),
            )
        })?;
        let dates = calendar
            .semantics()
            .trading_days_in(profile.window)
            .iter()
            .copied()
            .map(alfars_core::time::Date::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| {
                distributed_error(
                    DistributedResearchErrorCode::InvalidRequest,
                    format!("calendar trading date out of range: {e}"),
                )
            })?;
        let participation = lake
            .participation(
                selection.resolved_base(),
                selection.sorted_excludes(),
                &dates,
            )
            .map_err(AlfarsLab::universe_err)?;
        let mut symbols = BTreeSet::new();
        for (_, members) in &participation {
            symbols.extend(members.iter().cloned());
        }
        if symbols.is_empty() {
            return Err(distributed_error(
                DistributedResearchErrorCode::ScopeMismatch,
                "mining universe has no admitted instruments",
            ));
        }
        let mut instrument_bindings = symbols
            .iter()
            .map(|symbol| {
                (
                    alfars_data::storage::sources::stable_instrument_id(symbol).as_u64(),
                    symbol.clone(),
                )
            })
            .collect::<Vec<_>>();
        instrument_bindings.sort_unstable();
        if instrument_bindings
            .windows(2)
            .any(|pair| pair[0].0 == pair[1].0)
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::Integrity,
                "mining universe contains a stable instrument-id collision",
            ));
        }
        for (instrument, symbol) in &instrument_bindings {
            match data_env.env.symbol_ids.get(instrument) {
                Some(existing) if existing != symbol => {
                    return Err(distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        "mining universe conflicts with the Data symbol authority",
                    ));
                }
                Some(_) => {}
                None => {
                    data_env.env.symbol_ids.insert(*instrument, symbol.clone());
                }
            }
        }
        data_env.pool.bind_panel_authority(
            data_env.env.bound_calendar.clone(),
            data_env.env.symbol_ids.clone(),
        );
        if data_env
            .env
            .archive
            .try_current_version(&dataset_handle)
            .is_none()
        {
            alfars_lab::scheduler::sync_dataset(
                data_env,
                dataset,
                Some(profile.window),
                alfars_data::SyncMode::Incremental,
            )
            .map_err(|error| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    format!("mining snapshot Data materialization failed: {error}"),
                )
            })?;
        }
        let instrument_ids = instrument_bindings
            .into_iter()
            .map(|(instrument, _)| instrument)
            .collect::<Vec<_>>();
        let universe_selection_fingerprint = hash_canonical(
            b"alfars.distributed-universe-selection\0",
            &(
                selection.resolved_base(),
                selection.sorted_excludes(),
                &participation,
                &instrument_ids,
            ),
        )?;
        let stable_universe =
            alfars_expr::legacy::factor_warehouse::UniverseSelectionDecl::from_named_pit(
                &selection,
            )
            .map_err(|error| {
                distributed_error(
                    DistributedResearchErrorCode::ScopeMismatch,
                    format!("stable universe projection failed: {error:?}"),
                )
            })?;
        let market_params = alfars_expr::legacy::registry::MarketParamsDecl {
            markets: vec![alfars_expr::legacy::registry::MarketParams {
                market: profile.market.clone(),
                params: Vec::new(),
                version: "cn-equity-daily".into(),
            }],
        };
        let research_scope_id = alfars_expr::legacy::factor_warehouse::derive_research_scope_id(
            &market_params,
            &stable_universe,
            alfars_core::time::Frequency::D1,
        )
        .map_err(|error| {
            distributed_error(
                DistributedResearchErrorCode::ScopeMismatch,
                format!("research scope derivation failed: {error:?}"),
            )
        })?;
        let mut date_images = Vec::new();
        date_images
            .try_reserve_exact(profile.folds.len().saturating_mul(2).saturating_add(1))
            .map_err(|_| {
                distributed_error(
                    DistributedResearchErrorCode::ResourceLimit,
                    "date-image roster reservation failed",
                )
            })?;
        for (ordinal, fold) in profile.folds.iter().enumerate() {
            let ordinal = u32::try_from(ordinal).map_err(|_| {
                distributed_error(
                    DistributedResearchErrorCode::ResourceLimit,
                    "fold ordinal exceeds u32",
                )
            })?;
            let fold_train_start =
                alfars_core::time::Date::try_from(fold.train.start).map_err(|e| {
                    distributed_error(
                        DistributedResearchErrorCode::InvalidRequest,
                        format!("invalid profile train fold start: {e}"),
                    )
                })?;
            let fold_train_end =
                alfars_core::time::Date::try_from(fold.train.end).map_err(|e| {
                    distributed_error(
                        DistributedResearchErrorCode::InvalidRequest,
                        format!("invalid profile train fold end: {e}"),
                    )
                })?;
            date_images.push(MiningDateImage {
                role: alfars_data::legacy::research::MiningDateImageRole::Train,
                fold_ordinal: Some(ordinal),
                range: alfars_core::time::DateRange::new(fold_train_start, fold_train_end)
                    .ok_or_else(|| {
                        distributed_error(
                            DistributedResearchErrorCode::InvalidRequest,
                            "invalid profile train fold",
                        )
                    })?,
            });
            let fold_val_start =
                alfars_core::time::Date::try_from(fold.validation.start).map_err(|e| {
                    distributed_error(
                        DistributedResearchErrorCode::InvalidRequest,
                        format!("invalid profile validation fold start: {e}"),
                    )
                })?;
            let fold_val_end =
                alfars_core::time::Date::try_from(fold.validation.end).map_err(|e| {
                    distributed_error(
                        DistributedResearchErrorCode::InvalidRequest,
                        format!("invalid profile validation fold end: {e}"),
                    )
                })?;
            date_images.push(MiningDateImage {
                role: alfars_data::legacy::research::MiningDateImageRole::Validation,
                fold_ordinal: Some(ordinal),
                range: alfars_core::time::DateRange::new(fold_val_start, fold_val_end).ok_or_else(
                    || {
                        distributed_error(
                            DistributedResearchErrorCode::InvalidRequest,
                            "invalid profile validation fold",
                        )
                    },
                )?,
            });
        }
        date_images.push(MiningDateImage {
            role: alfars_data::legacy::research::MiningDateImageRole::FinalHoldout,
            fold_ordinal: None,
            range: profile.final_holdout,
        });
        let manifest = data_env
            .env
            .mining_data_snapshot(
                &visibility,
                &alfars_data::legacy::research::MiningDataSnapshotRequest {
                    format_version: FORMAT_VERSION,
                    dataset: dataset_handle,
                    range: profile.window,
                    cutoff,
                    generation: epoch_generation,
                    market: profile.market.clone(),
                    frequency: alfars_core::time::Frequency::D1,
                    universe_selection_fingerprint,
                    instrument_ids: instrument_ids.clone(),
                    date_images,
                    max_manifest_members: limits.max_manifest_members,
                    max_manifest_bytes: limits.max_manifest_bytes,
                    max_snapshot_bytes: limits.max_snapshot_bytes,
                    max_task_allocation_bytes: limits.max_task_allocation_bytes,
                },
            )
            .map_err(|error| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    format!("mining snapshot construction failed: {error}"),
                )
            })?;
        let bytes = manifest.canonical_bytes().map_err(|error| {
            distributed_error(
                DistributedResearchErrorCode::Integrity,
                format!("mining manifest encode failed: {error}"),
            )
        })?;
        let descriptor = ResearchTransferBlobDescriptor {
            format_version: FORMAT_VERSION,
            sha256: format!("{:x}", Sha256::digest(&bytes)),
            byte_len: u64::try_from(bytes.len()).map_err(|_| {
                distributed_error(
                    DistributedResearchErrorCode::ResourceLimit,
                    "mining manifest length exceeds u64",
                )
            })?,
            media_type: ResearchTransferMediaType::DataSnapshotManifest,
        };
        let coordinator = self;
        for member in &manifest.members {
            let mut reader = data_env
                .env
                .open_mining_data_member(
                    &visibility,
                    &manifest,
                    &member.relative_name,
                    limits.max_task_allocation_bytes,
                )
                .map_err(|error| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        format!("snapshot member admission failed: {error}"),
                    )
                })?;
            coordinator
                .transfer_store
                .admit(
                    &ResearchTransferBlobDescriptor {
                        format_version: FORMAT_VERSION,
                        sha256: member.sha256.clone(),
                        byte_len: member.byte_len,
                        media_type: ResearchTransferMediaType::DataSnapshotMember,
                    },
                    &mut reader,
                )
                .map_err(distributed_persistence_error)?;
        }
        coordinator
            .transfer_store
            .admit(&descriptor, &mut Cursor::new(bytes))
            .map_err(distributed_persistence_error)?;
        match coordinator.snapshots.get(&manifest.id) {
            Some(existing)
                if existing == &manifest
                    && coordinator.journal.snapshot_datasets.get(&manifest.id)
                        == Some(&dataset_handle) => {}
            Some(_) => {
                return Err(distributed_error(
                    DistributedResearchErrorCode::Conflict,
                    "snapshot id already identifies different manifest bytes",
                ));
            }
            None => {
                coordinator
                    .snapshots
                    .insert(manifest.id.clone(), manifest.clone());
                coordinator
                    .journal
                    .snapshot_descriptors
                    .insert(manifest.id.clone(), descriptor);
                coordinator
                    .journal
                    .snapshot_datasets
                    .insert(manifest.id.clone(), dataset_handle);
                coordinator.persist()?;
            }
        }
        Ok((manifest.id, research_scope_id, instrument_ids))
    }

    pub fn create_mining_wave(
        &mut self,
        lab: &mut AlfarsLab,
        spec: &MiningWaveSpec,
    ) -> Result<MiningWave, LabError> {
        spec.validate()?;
        if lab.factor_research_profile().ok().as_ref() != Some(&spec.profile) {
            return Err(distributed_error(
                DistributedResearchErrorCode::ScopeMismatch,
                "wave profile differs from the bound authority profile",
            ));
        }
        let at = lab.clock_now();
        let coordinator = &mut *self;
        if !coordinator.snapshots.contains_key(&spec.data_snapshot_id) {
            return Err(distributed_error(
                DistributedResearchErrorCode::NotFound,
                "wave references an unknown mining snapshot",
            ));
        }
        if let Some(existing) = coordinator
            .journal
            .waves
            .values()
            .find(|wave| wave.spec_id == spec.spec_id)
        {
            return Ok(existing.clone());
        }
        let sequence = coordinator.journal.next_wave_sequence;
        coordinator.journal.next_wave_sequence = sequence.checked_add(1).ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::Internal,
                "mining wave sequence overflow",
            )
        })?;
        let id = MiningWaveId::from_digest(hash_canonical_bytes(
            b"alfars.mining-wave\0",
            &(spec.research_namespace.as_str(), sequence, &spec.spec_id),
        )?);
        let wave = MiningWave {
            format_version: FORMAT_VERSION,
            id: id.clone(),
            spec_id: spec.spec_id.clone(),
            sequence,
            state: MiningWaveState::Draft,
            coordinator_generation: coordinator.journal.coordinator_generation,
            profile_fingerprint: spec.profile.deterministic_fingerprint.clone(),
            research_scope_id: spec.research_scope_id.clone(),
            data_snapshot_id: spec.data_snapshot_id.clone(),
            discovery_task_count: spec.discovery_requests.len(),
            discovery_completed_task_count: 0,
            directed_candidate_count: 0,
            terminal_error: None,
            warehouse_batch_id: None,
            created_at: at,
            updated_at: at,
        };
        coordinator
            .journal
            .specs
            .insert(spec.spec_id.clone(), spec.clone());
        coordinator.journal.waves.insert(id, wave.clone());
        coordinator.persist()?;
        self.append_research_audit(
            lab,
            crate::coordination_audit::ResearchCoordinationAuditKind::WaveTransition,
            Some(wave.id.clone()),
            None,
            None,
            None,
            None,
            vec![wave.spec_id.as_str().to_string()],
            None,
        )?;
        Ok(wave)
    }

    pub fn mining_wave(&self, id: &MiningWaveId) -> Result<MiningWave, LabError> {
        self.journal.waves.get(id).cloned().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::NotFound,
                "mining wave is not committed",
            )
        })
    }

    #[cfg(test)]
    pub fn create_performance_mining_batch(
        &mut self,
        lab: &AlfarsLab,
        spec: &MiningWaveSpec,
    ) -> Result<Vec<MiningWave>, LabError> {
        spec.validate()?;
        if spec.profile.folds.len() != 1
            || spec.discovery_requests.len() != 1
            || lab.factor_research_profile().ok().as_ref() != Some(&spec.profile)
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::ScopeMismatch,
                "performance batch requires the bound one-fold, one-request profile",
            ));
        }
        let at = lab.clock_now();
        let coordinator = &mut *self;
        if !coordinator.snapshots.contains_key(&spec.data_snapshot_id) {
            return Err(distributed_error(
                DistributedResearchErrorCode::Conflict,
                "performance batch requires a committed snapshot",
            ));
        }
        if coordinator
            .journal
            .specs
            .get(&spec.spec_id)
            .is_some_and(|existing| existing != spec)
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::Integrity,
                "performance batch specification owner conflicts with the journal",
            ));
        }
        if coordinator
            .journal
            .waves
            .values()
            .any(|wave| wave.spec_id == spec.spec_id && wave.state != MiningWaveState::Aborted)
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::Conflict,
                "previous performance batch must be abandoned before the next batch",
            ));
        }
        let original = coordinator.journal.clone();
        let mut waves = Vec::new();
        waves.try_reserve_exact(32).map_err(|_| {
            distributed_error(
                DistributedResearchErrorCode::ResourceLimit,
                "performance wave roster reservation failed",
            )
        })?;
        coordinator
            .journal
            .specs
            .insert(spec.spec_id.clone(), spec.clone());
        for _ in 0..32 {
            let sequence = coordinator.journal.next_wave_sequence;
            coordinator.journal.next_wave_sequence = sequence.checked_add(1).ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Internal,
                    "performance wave sequence overflow",
                )
            })?;
            let id = MiningWaveId::from_digest(hash_canonical_bytes(
                b"alfars.mining-wave\0",
                &(spec.research_namespace.as_str(), sequence, &spec.spec_id),
            )?);
            let wave = MiningWave {
                format_version: FORMAT_VERSION,
                id: id.clone(),
                spec_id: spec.spec_id.clone(),
                sequence,
                state: MiningWaveState::Draft,
                coordinator_generation: coordinator.journal.coordinator_generation,
                profile_fingerprint: spec.profile.deterministic_fingerprint.clone(),
                research_scope_id: spec.research_scope_id.clone(),
                data_snapshot_id: spec.data_snapshot_id.clone(),
                discovery_task_count: 1,
                discovery_completed_task_count: 0,
                directed_candidate_count: 0,
                terminal_error: None,
                warehouse_batch_id: None,
                created_at: at,
                updated_at: at,
            };
            coordinator.journal.waves.insert(id, wave.clone());
            waves.push(wave);
        }
        if let Err(error) = coordinator.persist() {
            coordinator.journal = original;
            return Err(error);
        }
        Ok(waves)
    }

    #[cfg(test)]
    pub fn configure_performance_mining_batch(
        &mut self,
        assignments: &[(ResearchTaskId, MiningWaveId, ResearchWorkerId)],
    ) -> Result<(), LabError> {
        if assignments.len() != 32 {
            return Err(distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                "performance assignment requires exactly 32 rows",
            ));
        }
        let coordinator = self;
        if !coordinator.benchmark_leasing_paused
            || !coordinator.benchmark_task_assignments.is_empty()
            || !coordinator.benchmark_active_waves.is_empty()
            || coordinator.benchmark_final_receipt_tick_micros.is_some()
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::Conflict,
                "performance assignment requires an empty paused benchmark scheduler",
            ));
        }
        let mut task_assignments = BTreeMap::new();
        let mut active_waves = BTreeSet::new();
        for (task_id, wave_id, worker_id) in assignments {
            let status = coordinator.journal.tasks.get(task_id).ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "performance assignment task is missing",
                )
            })?;
            let envelope = coordinator
                .journal
                .task_envelopes
                .get(task_id)
                .ok_or_else(|| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        "performance assignment envelope is missing",
                    )
                })?;
            let wave = coordinator.journal.waves.get(wave_id).ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "performance assignment wave is missing",
                )
            })?;
            let session = coordinator.journal.sessions.get(worker_id).ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::NotFound,
                    "performance assignment worker is not registered",
                )
            })?;
            if envelope.wave_id != *wave_id
                || wave.state != MiningWaveState::Discovering
                || wave.discovery_task_count != 1
                || status.state != ResearchTaskState::Ready
                || status.fencing_epoch != 0
                || status.worker_session_id.is_some()
                || status.checkpoint.is_some()
                || status.result.is_some()
                || coordinator.journal.task_checkpoints.contains_key(task_id)
                || coordinator.journal.task_results.contains_key(task_id)
                || session.state != ResearchWorkerState::Active
            {
                return Err(distributed_error(
                    DistributedResearchErrorCode::Conflict,
                    "performance assignment graph is not Ready with zero receipts",
                ));
            }
            if task_assignments
                .insert(task_id.clone(), worker_id.clone())
                .is_some()
                || !active_waves.insert(wave_id.clone())
            {
                return Err(distributed_error(
                    DistributedResearchErrorCode::InvalidRequest,
                    "performance assignment contains a duplicate task or wave",
                ));
            }
        }
        coordinator.benchmark_task_assignments = task_assignments;
        coordinator.benchmark_active_waves = active_waves;
        Ok(())
    }

    #[cfg(test)]
    pub fn release_performance_mining_batch(&mut self) -> Result<u64, LabError> {
        let coordinator = self;
        if !coordinator.benchmark_leasing_paused
            || coordinator.benchmark_task_assignments.len() != 32
            || coordinator.benchmark_active_waves.len() != 32
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::Conflict,
                "performance release requires one complete paused batch",
            ));
        }
        let tick = coordinator.monotonic_now()?;
        if coordinator.benchmark_final_receipt_tick_micros.is_some() {
            return Err(distributed_error(
                DistributedResearchErrorCode::Conflict,
                "performance release retained a prior final-receipt tick",
            ));
        }
        coordinator.benchmark_leasing_paused = false;
        Ok(tick)
    }

    #[cfg(test)]
    pub fn pause_completed_performance_mining_batch(&mut self) -> Result<u64, LabError> {
        let coordinator = self;
        if coordinator.benchmark_leasing_paused
            || coordinator.benchmark_task_assignments.len() != 32
            || coordinator.benchmark_active_waves.len() != 32
            || coordinator
                .benchmark_task_assignments
                .keys()
                .any(|task_id| {
                    coordinator
                        .journal
                        .tasks
                        .get(task_id)
                        .is_none_or(|status| status.state != ResearchTaskState::ResultCommitted)
                })
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::Conflict,
                "performance completion requires 32 durable result receipts",
            ));
        }
        let tick = coordinator
            .benchmark_final_receipt_tick_micros
            .ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "performance completion has no authoritative final-receipt tick",
                )
            })?;
        coordinator.benchmark_leasing_paused = true;
        Ok(tick)
    }

    #[cfg(test)]
    pub fn clear_completed_performance_mining_batch(&mut self) -> Result<(), LabError> {
        let coordinator = self;
        if !coordinator.benchmark_leasing_paused
            || coordinator
                .benchmark_task_assignments
                .keys()
                .any(|task_id| {
                    coordinator
                        .journal
                        .tasks
                        .get(task_id)
                        .is_none_or(|status| status.state != ResearchTaskState::ResultCommitted)
                })
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::Conflict,
                "performance cleanup requires a paused completed batch",
            ));
        }
        coordinator.benchmark_task_assignments.clear();
        coordinator.benchmark_active_waves.clear();
        coordinator.benchmark_final_receipt_tick_micros = None;
        Ok(())
    }

    pub fn start_mining_discovery(
        &mut self,
        lab: &mut AlfarsLab,
        id: &MiningWaveId,
    ) -> Result<MiningWave, LabError> {
        let research = lab.research_ctx().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                "start_mining_discovery requires an adjudicated research cutoff",
            )
        })?;
        let visibility = alfars_core::time::VisibilityCtx::Research(research);
        let (spec, manifest, manifest_descriptor, existing_wave) = {
            let coordinator = &mut *self;
            let wave = coordinator.journal.waves.get(id).cloned().ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::NotFound,
                    "mining wave is not committed",
                )
            })?;
            if wave.state == MiningWaveState::Discovering {
                return Ok(wave);
            }
            if wave.state != MiningWaveState::Draft {
                return Err(distributed_error(
                    DistributedResearchErrorCode::Conflict,
                    "start_mining_discovery requires a Draft wave",
                ));
            }
            let spec = coordinator
                .journal
                .specs
                .get(&wave.spec_id)
                .cloned()
                .ok_or_else(|| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        "mining wave specification is missing",
                    )
                })?;
            let manifest = coordinator
                .snapshots
                .get(&wave.data_snapshot_id)
                .cloned()
                .ok_or_else(|| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        "mining snapshot manifest is missing",
                    )
                })?;
            let descriptor = coordinator
                .journal
                .snapshot_descriptors
                .get(&wave.data_snapshot_id)
                .cloned()
                .ok_or_else(|| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        "mining snapshot descriptor is missing",
                    )
                })?;
            (spec, manifest, descriptor, wave)
        };
        spec.validate()?;

        let data_env = lab.data_env_mut().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::CoordinatorUnavailable,
                "distributed authority has no assembled Data environment",
            )
        })?;
        let mut prepared = Vec::new();
        prepared
            .try_reserve_exact(spec.discovery_requests.len())
            .map_err(|_| {
                distributed_error(
                    DistributedResearchErrorCode::ResourceLimit,
                    "discovery task roster reservation failed",
                )
            })?;
        for (ordinal, request) in spec.discovery_requests.iter().enumerate() {
            let ordinal_u32 = u32::try_from(ordinal).map_err(|_| {
                distributed_error(
                    DistributedResearchErrorCode::ResourceLimit,
                    "discovery task ordinal exceeds u32",
                )
            })?;
            let (seed, _train_fingerprint, _validation_fingerprint) =
                alfars_lab::scheduler::prepare_distributed_mine_seed(request, data_env, research)?;
            let request_bytes = request.encode_canonical().map_err(|detail| {
                distributed_error(DistributedResearchErrorCode::InvalidRequest, detail)
            })?;
            let request_fingerprint = request.deterministic_fingerprint().map_err(|detail| {
                distributed_error(DistributedResearchErrorCode::InvalidRequest, detail)
            })?;
            let request_sha256 = format!("{:x}", Sha256::digest(&request_bytes));
            let input_owners = vec![
                ResearchTaskInputOwner {
                    kind: ResearchTaskInputKind::DataSnapshot,
                    owner_id: manifest.id.as_str().to_string(),
                    owner_sha256: manifest_descriptor.sha256.clone(),
                },
                ResearchTaskInputOwner {
                    kind: ResearchTaskInputKind::MineRun,
                    owner_id: request_fingerprint.clone(),
                    owner_sha256: request_sha256,
                },
            ];
            if input_owners.len() > spec.limits.max_task_inputs {
                return Err(distributed_error(
                    DistributedResearchErrorCode::ResourceLimit,
                    "discovery task input roster exceeds its cap",
                ));
            }
            let task_id = ResearchTaskId::from_digest(hash_canonical_bytes(
                b"alfars.research-task\0",
                &(
                    id,
                    ResearchTaskKind::DiscoveryFold,
                    ordinal_u32,
                    &input_owners,
                    ResearchWorkerCapability::CpuMineDataCacheV1,
                ),
            )?);
            let semantic_task_fingerprint = mine_semantic_task_fingerprint(
                &manifest.id,
                ordinal_u32,
                &request_fingerprint,
                seed,
                spec.limits.max_task_allocation_bytes,
            )?;
            let payload = alfars_mine::DistributedMineDiscoveryPayload {
                format_version: FORMAT_VERSION,
                request: request.clone(),
                request_ordinal: ordinal_u32,
                task_fingerprint: semantic_task_fingerprint,
                deterministic_seed: seed,
                max_task_allocation_bytes: spec.limits.max_task_allocation_bytes,
            };
            let payload_bytes = payload.encode_canonical().map_err(|error| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    format!("discovery payload encoding failed: {error:?}"),
                )
            })?;
            let payload_len = u64::try_from(payload_bytes.len()).map_err(|_| {
                distributed_error(
                    DistributedResearchErrorCode::ResourceLimit,
                    "discovery payload length exceeds u64",
                )
            })?;
            if payload_len > spec.limits.max_task_bytes
                || payload_len > spec.limits.max_transfer_blob_bytes
            {
                return Err(distributed_error(
                    DistributedResearchErrorCode::ResourceLimit,
                    "discovery payload exceeds its byte cap",
                ));
            }
            let payload_descriptor = ResearchTransferBlobDescriptor {
                format_version: FORMAT_VERSION,
                sha256: format!("{:x}", Sha256::digest(&payload_bytes)),
                byte_len: payload_len,
                media_type: ResearchTransferMediaType::MineDiscoveryPayload,
            };
            let permitted_date_images = manifest
                .date_images
                .iter()
                .filter(|image| image.fold_ordinal == Some(ordinal_u32))
                .cloned()
                .collect::<Vec<_>>();
            if permitted_date_images.len() != 2
                || !permitted_date_images.iter().any(|image| {
                    image.role == alfars_data::legacy::research::MiningDateImageRole::Train
                })
                || !permitted_date_images.iter().any(|image| {
                    image.role == alfars_data::legacy::research::MiningDateImageRole::Validation
                })
            {
                return Err(distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "snapshot does not contain the exact task fold images",
                ));
            }
            let portable = data_env
                .env
                .mining_task_data_view(
                    &visibility,
                    &manifest,
                    &permitted_date_images,
                    spec.limits.max_task_allocation_bytes,
                )
                .map_err(|error| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        format!("portable mining data validation failed: {error}"),
                    )
                })?;
            portable
                .portable_phase(
                    alfars_data::legacy::research::MiningDateImageRole::Train,
                    request.train,
                    &request.fields,
                )
                .and_then(|_| {
                    portable.portable_phase(
                        alfars_data::legacy::research::MiningDateImageRole::Validation,
                        request.validation,
                        &request.fields,
                    )
                })
                .map_err(|error| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        format!("portable mining phase validation failed: {error}"),
                    )
                })?;
            let mut envelope = ResearchTaskEnvelope {
                format_version: FORMAT_VERSION,
                task_id: task_id.clone(),
                wave_id: id.clone(),
                kind: ResearchTaskKind::DiscoveryFold,
                ordinal: ordinal_u32,
                data_snapshot_id: manifest.id.clone(),
                data_manifest: manifest_descriptor.clone(),
                permitted_date_images,
                input_owners,
                payload: payload_descriptor.clone(),
                required_capability: ResearchWorkerCapability::CpuMineDataCacheV1,
                deterministic_seed: seed,
                limits: spec.limits.clone(),
                fingerprint: String::new(),
            };
            envelope.fingerprint = hash_canonical(b"alfars.research-task-envelope\0", &envelope)?;
            prepared.push((task_id, envelope, payload_descriptor, payload_bytes));
        }

        let at = lab.clock_now();
        let coordinator = &mut *self;
        for (_, _, descriptor, bytes) in &prepared {
            coordinator
                .transfer_store
                .admit(descriptor, &mut Cursor::new(bytes.as_slice()))
                .map_err(distributed_persistence_error)?;
        }
        let mut next = coordinator.journal.clone();
        let wave = next.waves.get_mut(id).ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::Integrity,
                "mining wave disappeared during task preparation",
            )
        })?;
        if wave != &existing_wave {
            return Err(distributed_error(
                DistributedResearchErrorCode::Conflict,
                "mining wave changed during task preparation",
            ));
        }
        for (task_id, envelope, _, _) in prepared {
            if next
                .task_envelopes
                .insert(task_id.clone(), envelope)
                .is_some()
                || next
                    .tasks
                    .insert(
                        task_id.clone(),
                        ResearchTaskStatus {
                            format_version: FORMAT_VERSION,
                            task_id,
                            state: ResearchTaskState::Ready,
                            worker_session_id: None,
                            fencing_epoch: 0,
                            checkpoint: None,
                            result: None,
                            terminal_error: None,
                        },
                    )
                    .is_some()
            {
                return Err(distributed_error(
                    DistributedResearchErrorCode::Conflict,
                    "discovery task id collides with a committed task",
                ));
            }
        }
        wave.state = MiningWaveState::Discovering;
        wave.updated_at = at;
        let published = wave.clone();
        coordinator.persist_journal(&next)?;
        coordinator.journal = next;
        self.append_research_audit(
            lab,
            crate::coordination_audit::ResearchCoordinationAuditKind::WaveTransition,
            Some(published.id.clone()),
            None,
            None,
            None,
            None,
            vec![published.spec_id.as_str().to_string()],
            None,
        )?;
        Ok(published)
    }

    #[cfg(test)]
    pub fn abandon_mining_wave_for_performance(
        &mut self,
        lab: &AlfarsLab,
        ids: &[MiningWaveId],
    ) -> Result<Vec<MiningWave>, LabError> {
        if ids.len() != 32 || !ids.windows(2).all(|pair| pair[0] < pair[1]) {
            return Err(distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                "performance abandon requires exactly 32 ascending unique wave ids",
            ));
        }
        let at = lab.clock_now();
        let coordinator = self;

        let mut waves = Vec::new();
        let mut predecessor_sequences = Vec::new();
        let mut result_receipt_fingerprints = Vec::new();
        waves.try_reserve_exact(ids.len()).map_err(|_| {
            distributed_error(
                DistributedResearchErrorCode::ResourceLimit,
                "performance wave roster reservation failed",
            )
        })?;
        predecessor_sequences
            .try_reserve_exact(ids.len())
            .map_err(|_| {
                distributed_error(
                    DistributedResearchErrorCode::ResourceLimit,
                    "performance predecessor roster reservation failed",
                )
            })?;
        result_receipt_fingerprints
            .try_reserve_exact(ids.len())
            .map_err(|_| {
                distributed_error(
                    DistributedResearchErrorCode::ResourceLimit,
                    "performance receipt roster reservation failed",
                )
            })?;

        let mut common_spec: Option<MiningWaveSpec> = None;
        for id in ids {
            let wave = coordinator.journal.waves.get(id).cloned().ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::NotFound,
                    "performance abandon wave is not committed",
                )
            })?;
            let spec = coordinator
                .journal
                .specs
                .get(&wave.spec_id)
                .ok_or_else(|| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        "performance abandon wave specification is missing",
                    )
                })?;
            if spec.profile.folds.len() != 1
                || spec.discovery_requests.len() != 1
                || wave.discovery_task_count != 1
                || wave.discovery_completed_task_count != 1
                || wave.directed_candidate_count != 0
                || wave.warehouse_batch_id.is_some()
                || coordinator.journal.admissions.contains_key(id)
                || coordinator
                    .journal
                    .directed_candidates
                    .get(id)
                    .is_some_and(|candidates| !candidates.is_empty())
            {
                return Err(distributed_error(
                    DistributedResearchErrorCode::Conflict,
                    "performance abandon wave is not one completed non-admitted benchmark task",
                ));
            }
            if let Some(first) = common_spec.as_ref() {
                if first.format_version != spec.format_version
                    || first.profile != spec.profile
                    || first.research_scope_id != spec.research_scope_id
                    || first.data_snapshot_id != spec.data_snapshot_id
                    || first.discovery_requests != spec.discovery_requests
                    || first.limits != spec.limits
                {
                    return Err(distributed_error(
                        DistributedResearchErrorCode::Conflict,
                        "performance abandon waves do not belong to one benchmark batch",
                    ));
                }
            } else {
                common_spec = Some(spec.clone());
            }

            let matching_tasks = coordinator
                .journal
                .task_envelopes
                .iter()
                .filter(|(_, envelope)| envelope.wave_id == *id)
                .collect::<Vec<_>>();
            if matching_tasks.len() != 1 {
                return Err(distributed_error(
                    DistributedResearchErrorCode::Conflict,
                    "performance abandon wave does not own exactly one task",
                ));
            }
            let (task_id, _) = matching_tasks[0];
            let status = coordinator.journal.tasks.get(task_id).ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "performance abandon task status is missing",
                )
            })?;
            let receipt = status.result.as_ref().ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Conflict,
                    "performance abandon task has no durable result receipt",
                )
            })?;
            if status.state != ResearchTaskState::ResultCommitted
                || coordinator.journal.task_results.get(task_id).is_none()
            {
                return Err(distributed_error(
                    DistributedResearchErrorCode::Conflict,
                    "performance abandon task is not ResultCommitted",
                ));
            }
            predecessor_sequences.push(wave.sequence);
            result_receipt_fingerprints.push(receipt.receipt_id.as_str().to_string());
            waves.push(wave);
        }
        let mut ordered_sequences = predecessor_sequences.clone();
        ordered_sequences.sort_unstable();
        if !ordered_sequences
            .windows(2)
            .all(|pair| pair[0].checked_add(1) == Some(pair[1]))
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::Conflict,
                "performance abandon waves are not one consecutive checked-sequence batch",
            ));
        }

        let spec = common_spec.expect("32 waves establish one common benchmark spec");
        let batch_fingerprint = hash_canonical(
            b"alfars.mining-performance-abandon\0",
            &(
                spec.format_version,
                &spec.profile,
                &spec.research_scope_id,
                &spec.data_snapshot_id,
                &spec.discovery_requests,
                &spec.limits,
                ids,
                &predecessor_sequences,
                &result_receipt_fingerprints,
            ),
        )?;
        if let Some(existing) = coordinator
            .journal
            .performance_abandons
            .get(&batch_fingerprint)
        {
            if existing.wave_ids == ids
                && existing.predecessor_sequences == predecessor_sequences
                && existing.result_receipt_fingerprints == result_receipt_fingerprints
                && waves.iter().all(|wave| {
                    wave.state == MiningWaveState::Aborted
                        && wave.terminal_error.is_none()
                        && wave.warehouse_batch_id.is_none()
                })
            {
                return Ok(waves);
            }
            return Err(distributed_error(
                DistributedResearchErrorCode::Conflict,
                "performance abandon replay differs from its committed record",
            ));
        }
        if coordinator
            .journal
            .performance_abandons
            .values()
            .any(|record| record.wave_ids == ids)
            || waves
                .iter()
                .any(|wave| wave.state != MiningWaveState::Discovering)
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::Conflict,
                "performance abandon predecessor differs from the committed batch",
            ));
        }

        let mut next = coordinator.journal.clone();
        let mut committed = Vec::new();
        committed.try_reserve_exact(ids.len()).map_err(|_| {
            distributed_error(
                DistributedResearchErrorCode::ResourceLimit,
                "performance abandoned-wave roster reservation failed",
            )
        })?;
        for id in ids {
            let wave = next
                .waves
                .get_mut(id)
                .expect("performance wave roster was validated above");
            wave.state = MiningWaveState::Aborted;
            wave.terminal_error = None;
            wave.updated_at = at;
            committed.push(wave.clone());
        }
        next.performance_abandons.insert(
            batch_fingerprint.clone(),
            MiningPerformanceAbandonRecord {
                format_version: FORMAT_VERSION,
                batch_fingerprint,
                wave_ids: ids.to_vec(),
                predecessor_sequences,
                result_receipt_fingerprints,
                abandoned_at: at,
            },
        );
        coordinator.persist_journal(&next)?;
        coordinator.journal = next;
        Ok(committed)
    }

    pub fn close_mining_discovery(
        &mut self,
        lab: &mut AlfarsLab,
        id: &MiningWaveId,
    ) -> Result<MiningWave, LabError> {
        let at = lab.clock_now();
        let coordinator = &mut *self;
        let current = coordinator.journal.waves.get(id).cloned().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::NotFound,
                "mining wave is not committed",
            )
        })?;
        if current.state == MiningWaveState::DiscoveryClosed {
            return Ok(current);
        }
        if current.state != MiningWaveState::Discovering {
            return Err(distributed_error(
                DistributedResearchErrorCode::Conflict,
                "close_mining_discovery requires a Discovering wave",
            ));
        }
        let spec = coordinator
            .journal
            .specs
            .get(&current.spec_id)
            .cloned()
            .ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "mining wave specification is missing",
                )
            })?;
        if current.discovery_completed_task_count != spec.discovery_requests.len() {
            return Err(distributed_error(
                DistributedResearchErrorCode::Conflict,
                "discovery cannot close before every fold result is committed",
            ));
        }
        let mut task_ids = coordinator
            .journal
            .task_envelopes
            .iter()
            .filter_map(|(task_id, envelope)| {
                (&envelope.wave_id == id).then_some((envelope.ordinal, task_id.clone()))
            })
            .collect::<Vec<_>>();
        task_ids.sort_unstable_by_key(|(ordinal, _)| *ordinal);
        if task_ids.len() != spec.discovery_requests.len()
            || task_ids
                .iter()
                .enumerate()
                .any(|(ordinal, (actual, _))| usize::try_from(*actual) != Ok(ordinal))
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::Integrity,
                "discovery task roster is incomplete or reordered",
            ));
        }

        let mut definitions = BTreeMap::<String, (String, String, String)>::new();
        for (ordinal, task_id) in task_ids {
            let status = coordinator.journal.tasks.get(&task_id).ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "discovery task status is missing",
                )
            })?;
            if status.state != ResearchTaskState::ResultCommitted {
                return Err(distributed_error(
                    DistributedResearchErrorCode::Conflict,
                    "discovery task is not terminally committed",
                ));
            }
            let result = coordinator
                .journal
                .task_results
                .get(&task_id)
                .ok_or_else(|| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        "discovery result owner is missing",
                    )
                })?;
            let envelope = coordinator
                .journal
                .task_envelopes
                .get(&task_id)
                .ok_or_else(|| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        "discovery task envelope is missing",
                    )
                })?;
            if result.task_id != task_id
                || result.task_fingerprint != envelope.fingerprint
                || result.payload.sha256 != result.semantic_owner_sha256
                || result.payload.byte_len > spec.limits.max_result_bytes
            {
                return Err(distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "discovery result no longer matches its committed envelope",
                ));
            }
            let semantic_task_fingerprint =
                committed_mine_payload(coordinator, envelope)?.task_fingerprint;
            let length = usize::try_from(result.payload.byte_len).map_err(|_| {
                distributed_error(
                    DistributedResearchErrorCode::ResourceLimit,
                    "discovery result length exceeds host width",
                )
            })?;
            if length > spec.limits.max_task_allocation_bytes {
                return Err(distributed_error(
                    DistributedResearchErrorCode::ResourceLimit,
                    "discovery result exceeds its allocation cap",
                ));
            }
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(length).map_err(|_| {
                distributed_error(
                    DistributedResearchErrorCode::ResourceLimit,
                    "discovery result reservation failed",
                )
            })?;
            coordinator
                .transfer_store
                .open_blob(&result.payload)
                .map_err(distributed_persistence_error)?
                .read_to_end(&mut bytes)
                .map_err(|error| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        format!("discovery result read failed: {error}"),
                    )
                })?;
            let record = alfars_mine::MineRunRecord::decode_canonical(&bytes).map_err(|error| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    format!("discovery result replay failed: {error}"),
                )
            })?;
            alfars_mine::validate_distributed_mine_result(
                &committed_mine_payload(coordinator, envelope)?,
                &record,
            )
            .map_err(|error| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    format!("discovery result semantic owner is invalid: {error:?}"),
                )
            })?;
            let request = &spec.discovery_requests[usize::try_from(ordinal).map_err(|_| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "discovery task ordinal exceeds host width",
                )
            })?];
            if &record.request != request
                || record.request.test.is_some()
                || record.task_id != semantic_task_fingerprint
                || record.deterministic_fingerprint != result.semantic_owner_id
            {
                return Err(distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "discovery result request or owner identity drifted",
                ));
            }
            for (canonical_expression, score) in &record.recommendations {
                let expression = record
                    .candidates
                    .iter()
                    .filter(|candidate| {
                        candidate.canonical_expression == *canonical_expression
                            && candidate.validation.signed_score() == Some(*score)
                    })
                    .map(|candidate| candidate.expression.as_str())
                    .min()
                    .ok_or_else(|| {
                        distributed_error(
                            DistributedResearchErrorCode::Integrity,
                            "recommended Mine expression has no source-expression owner",
                        )
                    })?;
                insert_directed_definition(
                    &mut definitions,
                    expression,
                    &result.semantic_owner_id,
                    &spec.profile.market,
                )?;
            }
        }
        if definitions.is_empty() {
            return Err(distributed_error(
                DistributedResearchErrorCode::InvalidResult,
                "discovery produced no recommended factor definitions",
            ));
        }
        let directed =
            expand_directed_definitions(definitions, spec.limits.max_directed_candidates)?;
        let directed_count = directed.len();

        let mut next = coordinator.journal.clone();
        next.directed_candidates.insert(id.clone(), directed);
        let wave = next.waves.get_mut(id).ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::Integrity,
                "mining wave disappeared during discovery closure",
            )
        })?;
        if wave != &current {
            return Err(distributed_error(
                DistributedResearchErrorCode::Conflict,
                "mining wave changed during discovery closure",
            ));
        }
        wave.state = MiningWaveState::DiscoveryClosed;
        wave.directed_candidate_count = directed_count;
        wave.updated_at = at;
        let published = wave.clone();
        coordinator.persist_journal(&next)?;
        coordinator.journal = next;
        self.append_research_audit(
            lab,
            crate::coordination_audit::ResearchCoordinationAuditKind::WaveTransition,
            Some(published.id.clone()),
            None,
            None,
            None,
            None,
            vec![published.spec_id.as_str().to_string()],
            None,
        )?;
        Ok(published)
    }

    pub fn admit_mining_wave(
        &mut self,
        lab: &mut AlfarsLab,
        id: &MiningWaveId,
    ) -> Result<alfars_lab::FactorBatchReport, LabError> {
        let (current, spec, directed, manifest, dataset, existing_admission) = {
            let coordinator = &mut *self;
            let wave = coordinator.journal.waves.get(id).cloned().ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::NotFound,
                    "mining wave is not committed",
                )
            })?;
            let spec = coordinator
                .journal
                .specs
                .get(&wave.spec_id)
                .cloned()
                .ok_or_else(|| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        "mining wave specification is missing",
                    )
                })?;
            let directed = coordinator
                .journal
                .directed_candidates
                .get(id)
                .cloned()
                .unwrap_or_default();
            let manifest = coordinator
                .snapshots
                .get(&wave.data_snapshot_id)
                .cloned()
                .ok_or_else(|| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        "mining snapshot manifest is missing",
                    )
                })?;
            let dataset = coordinator
                .journal
                .snapshot_datasets
                .get(&wave.data_snapshot_id)
                .copied()
                .ok_or_else(|| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        "mining snapshot dataset binding is missing",
                    )
                })?;
            (
                wave,
                spec,
                directed,
                manifest,
                dataset,
                coordinator.journal.admissions.get(id).cloned(),
            )
        };

        if current.state == MiningWaveState::Published {
            let admission = existing_admission.ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "published mining wave has no admission record",
                )
            })?;
            if admission.state != MiningWaveAdmissionState::Committed
                || admission.warehouse_batch_id.as_ref() != current.warehouse_batch_id.as_ref()
            {
                return Err(distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "published mining wave admission record is incomplete",
                ));
            }
            return match lab.result(&admission.factor_task_id)? {
                alfars_lab::Report::FactorBatch(report)
                    if Some(&report.warehouse_batch_id) == current.warehouse_batch_id.as_ref()
                        && admission.report_fingerprint.as_deref()
                            == Some(
                                hash_canonical(b"alfars.mining-wave-factor-report\0", &report)?
                                    .as_str(),
                            ) =>
                {
                    Ok(report)
                }
                _ => Err(distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "published mining wave report does not replay exactly",
                )),
            };
        }
        if !matches!(
            current.state,
            MiningWaveState::DiscoveryClosed | MiningWaveState::Admitting
        ) || directed.len() != current.directed_candidate_count
            || directed.is_empty()
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::Conflict,
                "admit_mining_wave requires one complete DiscoveryClosed cohort",
            ));
        }
        if lab.factor_research_profile().ok().as_ref() != Some(&spec.profile)
            || current.profile_fingerprint != spec.profile.deterministic_fingerprint
            || current.research_scope_id != spec.research_scope_id
            || current.data_snapshot_id != spec.data_snapshot_id
            || manifest.id != spec.data_snapshot_id
            || manifest.market != spec.profile.market
            || manifest.range != spec.profile.window
            || manifest.cutoff
                != lab.epoch_cutoff().ok_or_else(|| {
                    distributed_error(
                        DistributedResearchErrorCode::ScopeMismatch,
                        "admission authority cutoff is absent",
                    )
                })?
            || manifest.generation != u64::from(lab.epoch_generation())
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::ScopeMismatch,
                "wave profile, scope, snapshot, or authority epoch drifted before admission",
            ));
        }
        let visibility =
            alfars_core::time::VisibilityCtx::Research(lab.research_ctx().ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::ScopeMismatch,
                    "admission requires an adjudicated research cutoff",
                )
            })?);
        let data_env = lab.data_env().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::CoordinatorUnavailable,
                "admission authority has no assembled Data environment",
            )
        })?;
        for member in &manifest.members {
            data_env
                .env
                .open_mining_data_member(
                    &visibility,
                    &manifest,
                    &member.relative_name,
                    spec.limits.max_task_allocation_bytes,
                )
                .map_err(|error| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        format!("snapshot-pinned admission member drifted: {error}"),
                    )
                })?;
        }

        let mut candidates = Vec::new();
        candidates.try_reserve_exact(directed.len()).map_err(|_| {
            distributed_error(
                DistributedResearchErrorCode::ResourceLimit,
                "factor admission candidate reservation failed",
            )
        })?;
        for candidate in &directed {
            let (definition_id, _) =
                alfars_lab::directed_definition(&candidate.expression, &spec.profile.market)?;
            if definition_id != candidate.definition_id {
                return Err(distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "directed candidate definition drifted before admission",
                ));
            }
            let direction = match candidate.direction {
                alfars_contracts::domain_ids::expr::FactorDirection::Long => "long",
                alfars_contracts::domain_ids::expr::FactorDirection::Reverse => "reverse",
            };
            candidates.push(alfars_lab::FactorCandidateSpec {
                name: format!("mined-{}-{direction}", candidate.definition_id),
                tags: vec!["distributed-mine".to_string(), "gp".to_string()],
                expression: candidate.expression.clone(),
                evidence: alfars_expr::legacy::registry::GateEvidence {
                    definition_doc: "CR-092 distributed Mine discovery".to_string(),
                    inspection_report: format!("mine-run:{}", candidate.source_owner_id),
                    code_id: alfars_core::provenance::git_hash().to_string(),
                    dependency_data: vec![dataset],
                    version: "distributed-mine-v1".to_string(),
                    author: spec.profile.actor.clone(),
                },
                market: spec.profile.market.clone(),
                universe: spec.profile.universe.clone(),
                direction: candidate.direction,
                supersedes: None,
                revision_reason: None,
            });
        }
        let request = lab.default_factor_batch_request(
            candidates,
            None,
            Some(format!("Distributed mining wave {id}")),
        )?;
        let task_request = alfars_lab::FactorBatchTaskRequest::TestCohort(Box::new(request));
        let request_fingerprint =
            hash_canonical(b"alfars.mining-wave-factor-batch\0", &task_request)?;
        let factor_task_id = alfars_lab::TaskId::new(format!("distributed-factor-batch-{id}"));
        let graph = alfars_lab::TaskGraph {
            tasks: vec![alfars_lab::TaskSpec {
                id: factor_task_id.clone(),
                kind: alfars_lab::TaskKind::FactorBatchRun,
                inputs: vec![serde_json::to_string(&task_request).map_err(|error| {
                    distributed_error(
                        DistributedResearchErrorCode::Internal,
                        format!("factor admission request encoding failed: {error}"),
                    )
                })?],
                outputs: vec![format!("factor-batch:{request_fingerprint}")],
                retry: alfars_lab::RetryPolicy {
                    error_class: alfars_lab::ErrorClass::NonRetryable,
                    max_attempts: 0,
                    backoff: Duration::from_micros(0),
                },
                depends_on: Vec::new(),
            }],
            edges: Vec::new(),
            version: "distributed-factor-batch-v1".to_string(),
            concurrency_rules: vec![alfars_lab::ConcurrencyRule {
                task_id: factor_task_id.clone(),
                resource: format!("factor-warehouse:{}", spec.research_namespace),
                exclusive: true,
                priority: None,
            }],
        };

        if current.state == MiningWaveState::DiscoveryClosed {
            let sequence = current.sequence.checked_add(1).ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Internal,
                    "mining admission sequence overflow",
                )
            })?;
            let record = MiningWaveAdmissionRecord {
                format_version: FORMAT_VERSION,
                wave_id: id.clone(),
                predecessor_sequence: current.sequence,
                sequence,
                factor_task_id: factor_task_id.clone(),
                request_fingerprint: request_fingerprint.clone(),
                state: MiningWaveAdmissionState::Prepared,
                warehouse_batch_id: None,
                report_fingerprint: None,
            };
            let at = lab.clock_now();
            let coordinator = &mut *self;
            let mut next = coordinator.journal.clone();
            next.admissions.insert(id.clone(), record);
            let wave = next.waves.get_mut(id).expect("wave loaded above");
            if wave != &current {
                return Err(distributed_error(
                    DistributedResearchErrorCode::Conflict,
                    "mining wave changed before admission preparation",
                ));
            }
            wave.state = MiningWaveState::Admitting;
            wave.updated_at = at;
            coordinator.persist_journal(&next)?;
            coordinator.journal = next;
        } else {
            let admission = existing_admission.ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "Admitting wave has no admission record",
                )
            })?;
            if admission.factor_task_id != factor_task_id
                || admission.request_fingerprint != request_fingerprint
                || admission.wave_id != *id
                || admission.warehouse_batch_id.is_some()
                || admission.report_fingerprint.is_some()
            {
                return Err(distributed_error(
                    DistributedResearchErrorCode::Conflict,
                    "admission replay differs from the prepared cohort",
                ));
            }
        }

        let graph_id = lab.enqueue_idempotent(&graph, factor_task_id.clone())?;
        {
            let coordinator = &mut *self;
            let mut next = coordinator.journal.clone();
            let admission = next.admissions.get_mut(id).expect("prepared above");
            if admission.state == MiningWaveAdmissionState::Prepared {
                admission.state = MiningWaveAdmissionState::Submitted;
                coordinator.persist_journal(&next)?;
                coordinator.journal = next;
            }
        }
        lab.execute_enqueued(&graph_id)?;
        let report = match lab.result(&graph_id)? {
            alfars_lab::Report::FactorBatch(report) => report,
            _ => {
                return Err(distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "factor admission task did not return a batch report",
                ));
            }
        };
        let report_fingerprint = hash_canonical(b"alfars.mining-wave-factor-report\0", &report)?;
        let at = lab.clock_now();
        let coordinator = &mut *self;
        let mut next = coordinator.journal.clone();
        let admission = next.admissions.get_mut(id).expect("prepared above");
        if admission.state != MiningWaveAdmissionState::Submitted
            || admission.factor_task_id != graph_id
            || admission.request_fingerprint != request_fingerprint
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::Conflict,
                "factor admission record changed before publication",
            ));
        }
        admission.state = MiningWaveAdmissionState::Committed;
        admission.warehouse_batch_id = Some(report.warehouse_batch_id.clone());
        admission.report_fingerprint = Some(report_fingerprint.clone());
        let wave = next.waves.get_mut(id).expect("wave loaded above");
        if wave.state != MiningWaveState::Admitting {
            return Err(distributed_error(
                DistributedResearchErrorCode::Conflict,
                "mining wave changed before admission publication",
            ));
        }
        wave.state = MiningWaveState::Published;
        wave.warehouse_batch_id = Some(report.warehouse_batch_id.clone());
        wave.updated_at = at;
        coordinator.persist_journal(&next)?;
        coordinator.journal = next;
        self.append_research_audit(
            lab,
            crate::coordination_audit::ResearchCoordinationAuditKind::AdmissionCommitted,
            Some(id.clone()),
            None,
            None,
            None,
            None,
            vec![
                report.warehouse_batch_id.as_str().to_string(),
                report_fingerprint,
            ],
            None,
        )?;
        Ok(report)
    }

    pub fn register_research_worker(
        &mut self,
        lab: &mut AlfarsLab,
        declaration: &ResearchWorkerDeclaration,
    ) -> Result<ResearchWorkerSession, LabError> {
        let node_name = normalized_node_name(&declaration.node_name).ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                "worker declaration has an invalid node name",
            )
        })?;
        if node_name != declaration.node_name
            || declaration.max_concurrent_tasks == 0
            || declaration.max_concurrent_tasks > MAX_LEASE_BATCH
            || declaration.max_task_allocation_bytes == 0
            || !valid_sha256(&declaration.build.cargo_lock_sha256)
            || !valid_sha256(&declaration.build.feature_fingerprint)
            || !valid_sha256(&declaration.build.binary_sha256)
            || !valid_git_hash(&declaration.build.code_git_hash)
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                "invalid worker declaration",
            ));
        }
        let at = lab.clock_now();
        let coordinator = &mut *self;
        if !coordinator.worker_policy.admits(declaration) {
            return Err(distributed_error(
                DistributedResearchErrorCode::UnsupportedCapability,
                "worker declaration is not admitted by the authority policy",
            ));
        }
        let credential_fingerprint =
            coordinator
                .credential_roster
                .get(&node_name)
                .ok_or_else(|| {
                    distributed_error(
                        DistributedResearchErrorCode::AuthenticationFailed,
                        "worker node is absent from the credential roster",
                    )
                })?;
        let worker_id = ResearchWorkerId::from_digest(hash_canonical_bytes(
            b"alfars.research-worker\0",
            &(node_name.as_str(), credential_fingerprint.as_str()),
        )?);
        if !coordinator.journal.sessions.contains_key(&worker_id)
            && coordinator.journal.sessions.len() >= MAX_AUTHORITY_WORKERS
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::ResourceLimit,
                "authority worker ceiling reached",
            ));
        }
        let mut next = coordinator.journal.clone();
        let previous = next.sessions.get(&worker_id).cloned();
        let mut released = 0usize;
        let mut released_tasks = Vec::new();
        if let Some(previous) = &previous {
            for (task_id, status) in &mut next.tasks {
                if status.worker_session_id.as_ref() == Some(&previous.session_id)
                    && matches!(
                        status.state,
                        ResearchTaskState::Leased | ResearchTaskState::Checkpointed
                    )
                {
                    status.state = ResearchTaskState::Ready;
                    status.worker_session_id = None;
                    released = released.checked_add(1).ok_or_else(|| {
                        distributed_error(
                            DistributedResearchErrorCode::Internal,
                            "released task count overflow",
                        )
                    })?;
                    released_tasks.push(task_id.clone());
                }
            }
            next.drain_receipts.insert(
                worker_id.clone(),
                ResearchWorkerDrainReceipt {
                    format_version: FORMAT_VERSION,
                    worker_id: worker_id.clone(),
                    session_id: previous.session_id.clone(),
                    state: ResearchWorkerState::Offline,
                    active_task_count: 0,
                    released_task_count: released,
                    at,
                },
            );
        }
        let ordinal = next
            .session_ordinals
            .get(&worker_id)
            .copied()
            .unwrap_or(0)
            .checked_add(1)
            .ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Internal,
                    "worker session ordinal overflow",
                )
            })?;
        next.session_ordinals.insert(worker_id.clone(), ordinal);
        let session_id = ResearchWorkerSessionId::from_digest(hash_canonical_bytes(
            b"alfars.research-worker-session\0",
            &(&worker_id, next.coordinator_generation, ordinal),
        )?);
        let session = ResearchWorkerSession {
            format_version: FORMAT_VERSION,
            worker_id: worker_id.clone(),
            node_name,
            session_id: session_id.clone(),
            coordinator_generation: next.coordinator_generation,
            state: ResearchWorkerState::Active,
            build: declaration.build.clone(),
            platform: declaration.platform.clone(),
            capabilities: declaration.capabilities.clone(),
            registered_at: at,
        };
        next.sessions.insert(worker_id.clone(), session.clone());
        coordinator.persist_journal(&next)?;
        coordinator.journal = next;
        let released_task_owner_ids = released_tasks
            .iter()
            .map(|task_id| task_id.as_str().to_string())
            .collect::<Vec<_>>();
        for task_id in &released_tasks {
            coordinator.monotonic_deadlines.remove(task_id);
        }
        if let Some(previous) = previous.as_ref() {
            coordinator.session_capacities.remove(&previous.session_id);
        }
        coordinator
            .session_capacities
            .insert(session_id, declaration.max_concurrent_tasks);
        if let Some(previous) = previous {
            self.append_research_audit(
                lab,
                crate::coordination_audit::ResearchCoordinationAuditKind::WorkerOffline,
                None,
                Some(worker_id.clone()),
                Some(previous.session_id),
                None,
                None,
                released_task_owner_ids,
                None,
            )?;
        }
        self.append_research_audit(
            lab,
            crate::coordination_audit::ResearchCoordinationAuditKind::WorkerRegistered,
            None,
            Some(session.worker_id.clone()),
            Some(session.session_id.clone()),
            None,
            None,
            vec![session.build.binary_sha256.clone()],
            None,
        )?;
        Ok(session)
    }

    pub fn lease_research_tasks(
        &mut self,
        lab: &mut AlfarsLab,
        session_id: &ResearchWorkerSessionId,
        maximum: usize,
    ) -> Result<ResearchWorkerLeaseResponse, LabError> {
        if maximum == 0 || maximum > MAX_LEASE_BATCH {
            return Err(distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                "lease maximum must be within 1..=4096",
            ));
        }
        let at = lab.clock_now();
        let coordinator = &mut *self;
        let now = coordinator.monotonic_now()?;
        let mut next = coordinator.journal.clone();
        let mut next_deadlines = coordinator.monotonic_deadlines.clone();
        let expired_tasks = coordinator.expired_tasks(now);
        let mut expired_audits = Vec::new();
        expired_audits
            .try_reserve_exact(expired_tasks.len())
            .map_err(|_| {
                distributed_error(
                    DistributedResearchErrorCode::ResourceLimit,
                    "expired-lease audit reservation failed",
                )
            })?;
        for task_id in expired_tasks {
            if let Some(status) = next.tasks.get(&task_id)
                && matches!(
                    status.state,
                    ResearchTaskState::Leased | ResearchTaskState::Checkpointed
                )
                && let Some(session_id) = status.worker_session_id.clone()
                && let Some(envelope) = next.task_envelopes.get(&task_id)
            {
                let worker_id = next.sessions.iter().find_map(|(worker_id, session)| {
                    (session.session_id == session_id).then_some(worker_id.clone())
                });
                expired_audits.push((
                    envelope.wave_id.clone(),
                    worker_id,
                    session_id,
                    task_id.clone(),
                    status.fencing_epoch,
                    envelope.fingerprint.clone(),
                ));
            }
            if let Some(status) = next.tasks.get_mut(&task_id)
                && matches!(
                    status.state,
                    ResearchTaskState::Leased | ResearchTaskState::Checkpointed
                )
            {
                status.state = ResearchTaskState::Ready;
                status.worker_session_id = None;
            }
            next_deadlines.remove(&task_id);
        }
        let (worker_id, session) = next
            .sessions
            .iter()
            .find(|(_, session)| &session.session_id == session_id)
            .map(|(worker_id, session)| (worker_id.clone(), session.clone()))
            .ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::StaleSession,
                    "worker session is not current",
                )
            })?;
        if session.coordinator_generation != next.coordinator_generation {
            return Err(distributed_error(
                DistributedResearchErrorCode::StaleGeneration,
                "worker session belongs to a stale coordinator generation",
            ));
        }
        let active_count = next
            .tasks
            .values()
            .filter(|status| {
                status.worker_session_id.as_ref() == Some(session_id)
                    && matches!(
                        status.state,
                        ResearchTaskState::Leased | ResearchTaskState::Checkpointed
                    )
            })
            .count();
        if session.state == ResearchWorkerState::Offline {
            let receipt = next
                .drain_receipts
                .get(&worker_id)
                .cloned()
                .ok_or_else(|| {
                    distributed_error(
                        DistributedResearchErrorCode::StaleSession,
                        "offline session has no durable drain receipt",
                    )
                })?;
            coordinator.persist_journal(&next)?;
            coordinator.journal = next;
            coordinator.monotonic_deadlines = next_deadlines;
            return Ok(ResearchWorkerLeaseResponse {
                format_version: FORMAT_VERSION,
                directive: ResearchWorkerLeaseDirective::Drain,
                leases: Vec::new(),
                drain_receipt: Some(receipt),
            });
        }
        if session.state == ResearchWorkerState::Draining {
            let receipt = if active_count == 0 {
                let receipt = ResearchWorkerDrainReceipt {
                    format_version: FORMAT_VERSION,
                    worker_id: worker_id.clone(),
                    session_id: session_id.clone(),
                    state: ResearchWorkerState::Offline,
                    active_task_count: 0,
                    released_task_count: 0,
                    at,
                };
                next.sessions
                    .get_mut(&worker_id)
                    .expect("session located above")
                    .state = ResearchWorkerState::Offline;
                next.drain_receipts
                    .insert(worker_id.clone(), receipt.clone());
                Some(receipt)
            } else {
                None
            };
            coordinator.persist_journal(&next)?;
            coordinator.journal = next;
            coordinator.monotonic_deadlines = next_deadlines;
            if let Some(receipt) = receipt.as_ref() {
                self.append_research_audit(
                    lab,
                    crate::coordination_audit::ResearchCoordinationAuditKind::WorkerOffline,
                    None,
                    Some(worker_id.clone()),
                    Some(receipt.session_id.clone()),
                    None,
                    None,
                    Vec::new(),
                    None,
                )?;
            }
            return Ok(ResearchWorkerLeaseResponse {
                format_version: FORMAT_VERSION,
                directive: ResearchWorkerLeaseDirective::Drain,
                leases: Vec::new(),
                drain_receipt: receipt,
            });
        }
        let capacity = coordinator
            .session_capacities
            .get(session_id)
            .copied()
            .ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "active worker session has no concurrency limit",
                )
            })?;
        #[cfg(test)]
        let take = if coordinator.benchmark_leasing_paused {
            0
        } else {
            maximum.min(capacity.saturating_sub(active_count))
        };
        #[cfg(not(test))]
        let take = maximum.min(capacity.saturating_sub(active_count));
        let mut leases = Vec::new();
        leases.try_reserve_exact(take).map_err(|_| {
            distributed_error(
                DistributedResearchErrorCode::ResourceLimit,
                "lease response reservation failed",
            )
        })?;
        let ready_ids = next
            .tasks
            .iter()
            .filter_map(|(task_id, status)| {
                (status.state == ResearchTaskState::Ready).then_some(task_id.clone())
            })
            .collect::<Vec<_>>();
        for task_id in ready_ids {
            if leases.len() == take {
                break;
            }
            #[cfg(test)]
            if coordinator
                .benchmark_task_assignments
                .get(&task_id)
                .is_some_and(|assigned| assigned != &worker_id)
            {
                continue;
            }
            let envelope = next.task_envelopes.get(&task_id).cloned().ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "ready task has no durable envelope",
                )
            })?;
            #[cfg(test)]
            if coordinator
                .benchmark_task_assignments
                .contains_key(&task_id)
                && !coordinator
                    .benchmark_active_waves
                    .contains(&envelope.wave_id)
            {
                continue;
            }
            let wave = next.waves.get(&envelope.wave_id).ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "ready task has no mining wave",
                )
            })?;
            if wave.state != MiningWaveState::Discovering {
                continue;
            }
            let spec = next.specs.get(&wave.spec_id).ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "ready task has no mining wave specification",
                )
            })?;
            let assignments = next
                .worker_wave_assignments
                .entry(envelope.wave_id.clone())
                .or_default();
            if !assignments.contains(&worker_id) && assignments.len() >= spec.limits.max_workers {
                continue;
            }
            assignments.insert(worker_id.clone());
            let status = next.tasks.get_mut(&task_id).expect("task located above");
            status.fencing_epoch = status.fencing_epoch.checked_add(1).ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Internal,
                    "task fencing epoch overflow",
                )
            })?;
            status.state = ResearchTaskState::Leased;
            status.worker_session_id = Some(session_id.clone());
            let deadline = now.checked_add(LEASE_TTL_MICROS).ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "task lease deadline overflow",
                )
            })?;
            next_deadlines.insert(task_id, deadline);
            let (lease_ttl, renew_after) = ResearchTaskLease::fixed_timing();
            leases.push(ResearchTaskLease {
                format_version: FORMAT_VERSION,
                envelope,
                worker_session_id: session_id.clone(),
                fencing_epoch: status.fencing_epoch,
                coordinator_generation: next.coordinator_generation,
                lease_ttl,
                renew_after,
            });
        }
        coordinator.persist_journal(&next)?;
        coordinator.journal = next;
        coordinator.monotonic_deadlines = next_deadlines;
        for (wave_id, worker_id, session_id, task_id, fence, fingerprint) in expired_audits {
            self.append_research_audit(
                lab,
                crate::coordination_audit::ResearchCoordinationAuditKind::LeaseExpired,
                Some(wave_id),
                worker_id,
                Some(session_id),
                Some(task_id),
                Some(fence),
                vec![fingerprint],
                Some(DistributedResearchErrorCode::LeaseExpired),
            )?;
        }
        for lease in &leases {
            let kind = if lease.fencing_epoch > 1 {
                crate::coordination_audit::ResearchCoordinationAuditKind::LeaseReassigned
            } else {
                crate::coordination_audit::ResearchCoordinationAuditKind::LeaseGranted
            };
            self.append_research_audit(
                lab,
                kind,
                Some(lease.envelope.wave_id.clone()),
                Some(worker_id.clone()),
                Some(lease.worker_session_id.clone()),
                Some(lease.envelope.task_id.clone()),
                Some(lease.fencing_epoch),
                vec![lease.envelope.fingerprint.clone()],
                None,
            )?;
        }
        Ok(ResearchWorkerLeaseResponse {
            format_version: FORMAT_VERSION,
            directive: ResearchWorkerLeaseDirective::Continue,
            leases,
            drain_receipt: None,
        })
    }

    pub fn renew_research_task(
        &mut self,
        lab: &mut AlfarsLab,
        lease: &ResearchTaskLease,
    ) -> Result<ResearchTaskRenewResponse, LabError> {
        let coordinator = &mut *self;
        let (now, _, state, _) = coordinator.validate_live_lease(lease)?;
        let directive = match state {
            ResearchWorkerState::Active => {
                let deadline = now.checked_add(LEASE_TTL_MICROS).ok_or_else(|| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        "renewed lease deadline overflow",
                    )
                })?;
                coordinator
                    .monotonic_deadlines
                    .insert(lease.envelope.task_id.clone(), deadline);
                ResearchWorkerLeaseDirective::Continue
            }
            ResearchWorkerState::Draining => ResearchWorkerLeaseDirective::Drain,
            ResearchWorkerState::Offline => {
                return Err(distributed_error(
                    DistributedResearchErrorCode::StaleSession,
                    "offline worker cannot renew a lease",
                ));
            }
        };
        let worker_id = coordinator
            .journal
            .sessions
            .iter()
            .find_map(|(worker_id, session)| {
                (session.session_id == lease.worker_session_id).then_some(worker_id.clone())
            });
        self.append_research_audit(
            lab,
            crate::coordination_audit::ResearchCoordinationAuditKind::LeaseRenewed,
            Some(lease.envelope.wave_id.clone()),
            worker_id,
            Some(lease.worker_session_id.clone()),
            Some(lease.envelope.task_id.clone()),
            Some(lease.fencing_epoch),
            vec![lease.envelope.fingerprint.clone()],
            None,
        )?;
        Ok(ResearchTaskRenewResponse {
            format_version: FORMAT_VERSION,
            directive,
            lease: lease.clone(),
        })
    }

    pub fn checkpoint_research_task(
        &mut self,
        lab: &mut AlfarsLab,
        lease: &ResearchTaskLease,
        checkpoint: &ResearchTaskCheckpoint,
    ) -> Result<ResearchTaskCheckpointReceipt, LabError> {
        let at = lab.clock_now();
        let coordinator = &mut *self;
        let (_, _, _, status) = coordinator.validate_live_lease(lease)?;
        if checkpoint.format_version != FORMAT_VERSION
            || checkpoint.task_id != lease.envelope.task_id
            || checkpoint.task_fingerprint != lease.envelope.fingerprint
            || checkpoint.payload.media_type != ResearchTransferMediaType::MineDiscoveryCheckpoint
            || checkpoint.payload.byte_len > lease.envelope.limits.max_checkpoint_bytes
            || checkpoint.payload.byte_len > lease.envelope.limits.max_transfer_blob_bytes
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                "checkpoint does not match the current lease",
            ));
        }
        let semantic_payload = committed_mine_payload(coordinator, &lease.envelope)?;
        let checkpoint_bytes = read_cached_blob(
            &coordinator.transfer_store,
            &checkpoint.payload,
            lease.envelope.limits.max_task_allocation_bytes,
        )?;
        let decoded_checkpoint = alfars_mine::DistributedMineCheckpoint::decode_canonical(
            &checkpoint_bytes,
        )
        .map_err(|error| {
            distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                format!("Mine checkpoint payload is invalid: {error:?}"),
            )
        })?;
        let expected_checkpoint = alfars_mine::DistributedMineCheckpoint::started(
            &semantic_payload,
        )
        .map_err(|error| {
            distributed_error(
                DistributedResearchErrorCode::Integrity,
                format!("committed Mine payload cannot derive its checkpoint: {error:?}"),
            )
        })?;
        if decoded_checkpoint != expected_checkpoint
            || decoded_checkpoint.sequence != checkpoint.sequence
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                "Mine checkpoint differs from its committed semantic payload",
            ));
        }
        if let Some(existing) = status.checkpoint {
            if existing.sequence == checkpoint.sequence
                && existing.payload_sha256 == checkpoint.payload.sha256
                && coordinator
                    .journal
                    .task_checkpoints
                    .get(&checkpoint.task_id)
                    == Some(checkpoint)
            {
                return Ok(existing);
            }
            if checkpoint.sequence <= existing.sequence {
                return Err(distributed_error(
                    DistributedResearchErrorCode::Conflict,
                    "checkpoint sequence is not strictly increasing",
                ));
            }
        }
        let checkpoint_id = ResearchTaskCheckpointId::from_digest(hash_canonical_bytes(
            b"alfars.research-task-checkpoint\0",
            &(
                &checkpoint.task_id,
                checkpoint.sequence,
                checkpoint.task_fingerprint.as_str(),
                checkpoint.payload.sha256.as_str(),
                &lease.worker_session_id,
                lease.fencing_epoch,
            ),
        )?);
        let receipt = ResearchTaskCheckpointReceipt {
            format_version: FORMAT_VERSION,
            checkpoint_id,
            task_id: checkpoint.task_id.clone(),
            worker_session_id: lease.worker_session_id.clone(),
            fencing_epoch: lease.fencing_epoch,
            sequence: checkpoint.sequence,
            payload_sha256: checkpoint.payload.sha256.clone(),
            committed_at: at,
        };
        let mut next = coordinator.journal.clone();
        let next_status = next
            .tasks
            .get_mut(&checkpoint.task_id)
            .expect("live lease status checked above");
        next_status.state = ResearchTaskState::Checkpointed;
        next_status.checkpoint = Some(receipt.clone());
        next.task_checkpoints
            .insert(checkpoint.task_id.clone(), checkpoint.clone());
        coordinator.persist_journal(&next)?;
        coordinator.journal = next;
        let worker_id = coordinator
            .journal
            .sessions
            .iter()
            .find_map(|(worker_id, session)| {
                (session.session_id == lease.worker_session_id).then_some(worker_id.clone())
            });
        self.append_research_audit(
            lab,
            crate::coordination_audit::ResearchCoordinationAuditKind::CheckpointCommitted,
            Some(lease.envelope.wave_id.clone()),
            worker_id,
            Some(lease.worker_session_id.clone()),
            Some(lease.envelope.task_id.clone()),
            Some(lease.fencing_epoch),
            vec![checkpoint.payload.sha256.clone()],
            None,
        )?;
        Ok(receipt)
    }

    pub fn commit_research_task(
        &mut self,
        lab: &mut AlfarsLab,
        lease: &ResearchTaskLease,
        result: &ResearchTaskResult,
    ) -> Result<ResearchTaskReceipt, LabError> {
        let at = lab.clock_now();
        let coordinator = &mut *self;
        if lease.coordinator_generation != coordinator.journal.coordinator_generation {
            return Err(distributed_error(
                DistributedResearchErrorCode::StaleGeneration,
                "result lease belongs to a stale coordinator generation",
            ));
        }
        let committed_envelope = coordinator
            .journal
            .task_envelopes
            .get(&lease.envelope.task_id)
            .cloned()
            .ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::NotFound,
                    "result task envelope is not committed",
                )
            })?;
        if lease.format_version != FORMAT_VERSION
            || ResearchTaskLease::fixed_timing() != (lease.lease_ttl, lease.renew_after)
            || committed_envelope != lease.envelope
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::Integrity,
                "result lease envelope differs from the committed authority owner",
            ));
        }
        let committed_status = coordinator
            .journal
            .tasks
            .get(&lease.envelope.task_id)
            .cloned()
            .ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::NotFound,
                    "result task is not committed",
                )
            })?;
        if committed_status.state == ResearchTaskState::ResultCommitted {
            let receipt = committed_status.result.ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "committed result has no receipt",
                )
            })?;
            if committed_status.worker_session_id.as_ref() != Some(&lease.worker_session_id) {
                return Err(distributed_error(
                    DistributedResearchErrorCode::StaleSession,
                    "terminal result replay belongs to a stale worker session",
                ));
            }
            if committed_status.fencing_epoch != lease.fencing_epoch {
                return Err(distributed_error(
                    DistributedResearchErrorCode::StaleFence,
                    "terminal result replay uses a stale fencing epoch",
                ));
            }
            if coordinator
                .journal
                .task_results
                .get(&lease.envelope.task_id)
                == Some(result)
            {
                let semantic_payload = committed_mine_payload(coordinator, &committed_envelope)?;
                let result_bytes = read_cached_blob(
                    &coordinator.transfer_store,
                    &result.payload,
                    committed_envelope.limits.max_task_allocation_bytes,
                )?;
                let record = alfars_mine::MineRunRecord::decode_canonical(&result_bytes).map_err(
                    |error| {
                        distributed_error(
                            DistributedResearchErrorCode::Integrity,
                            format!("committed Mine result replay failed: {error}"),
                        )
                    },
                )?;
                let semantic_valid =
                    alfars_mine::validate_distributed_mine_result(&semantic_payload, &record)
                        .is_ok();
                if !semantic_valid
                    || record.deterministic_fingerprint != result.semantic_owner_id
                    || format!("{:x}", Sha256::digest(&result_bytes))
                        != result.semantic_owner_sha256
                {
                    return Err(distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        "committed Mine result differs from its semantic payload owner",
                    ));
                }
                let worker_id =
                    coordinator
                        .journal
                        .sessions
                        .iter()
                        .find_map(|(worker_id, session)| {
                            (session.session_id == lease.worker_session_id)
                                .then_some(worker_id.clone())
                        });
                self.append_research_audit(
                    lab,
                    crate::coordination_audit::ResearchCoordinationAuditKind::ResultReplay,
                    Some(lease.envelope.wave_id.clone()),
                    worker_id,
                    Some(lease.worker_session_id.clone()),
                    Some(lease.envelope.task_id.clone()),
                    Some(lease.fencing_epoch),
                    vec![
                        result.semantic_owner_id.clone(),
                        result.semantic_owner_sha256.clone(),
                    ],
                    None,
                )?;
                return Ok(receipt);
            }
            let mut next = coordinator.journal.clone();
            let status = next
                .tasks
                .get_mut(&lease.envelope.task_id)
                .expect("status loaded above");
            status.state = ResearchTaskState::Nondeterministic;
            status.terminal_error = Some(DistributedResearchErrorCode::NondeterministicResult);
            if let Some(wave) = next.waves.get_mut(&lease.envelope.wave_id) {
                wave.state = MiningWaveState::Aborted;
                wave.terminal_error = Some(DistributedResearchErrorCode::NondeterministicResult);
                wave.updated_at = at;
            }
            coordinator.persist_journal(&next)?;
            coordinator.journal = next;
            let worker_id = coordinator
                .journal
                .sessions
                .iter()
                .find_map(|(worker_id, session)| {
                    (session.session_id == lease.worker_session_id).then_some(worker_id.clone())
                });
            self.append_research_audit(
                lab,
                crate::coordination_audit::ResearchCoordinationAuditKind::ResultNondeterministic,
                Some(lease.envelope.wave_id.clone()),
                worker_id,
                Some(lease.worker_session_id.clone()),
                Some(lease.envelope.task_id.clone()),
                Some(lease.fencing_epoch),
                vec![
                    result.semantic_owner_id.clone(),
                    result.semantic_owner_sha256.clone(),
                ],
                Some(DistributedResearchErrorCode::NondeterministicResult),
            )?;
            return Err(distributed_error(
                DistributedResearchErrorCode::NondeterministicResult,
                "same task produced different committed result bytes",
            ));
        }
        coordinator.validate_live_lease(lease)?;
        let result_shape_valid = result.format_version == FORMAT_VERSION
            && result.task_id == lease.envelope.task_id
            && result.task_fingerprint == lease.envelope.fingerprint
            && result.semantic_owner_kind == ResearchSemanticOwnerKind::MineRun
            && valid_sha256(&result.semantic_owner_id)
            && valid_sha256(&result.semantic_owner_sha256)
            && result.payload.media_type == ResearchTransferMediaType::MineDiscoveryResult
            && result.payload.sha256 == result.semantic_owner_sha256
            && result.payload.byte_len <= lease.envelope.limits.max_result_bytes
            && result.payload.byte_len <= lease.envelope.limits.max_transfer_blob_bytes;
        let decoded = if result_shape_valid {
            let mut file = coordinator
                .transfer_store
                .open_blob(&result.payload)
                .map_err(distributed_persistence_error)?;
            let length = usize::try_from(result.payload.byte_len).map_err(|_| {
                distributed_error(
                    DistributedResearchErrorCode::ResourceLimit,
                    "result length exceeds host width",
                )
            })?;
            if length > lease.envelope.limits.max_task_allocation_bytes {
                return Err(distributed_error(
                    DistributedResearchErrorCode::ResourceLimit,
                    "result exceeds the task allocation cap",
                ));
            }
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(length).map_err(|_| {
                distributed_error(
                    DistributedResearchErrorCode::ResourceLimit,
                    "result buffer reservation failed",
                )
            })?;
            file.read_to_end(&mut bytes).map_err(|error| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    format!("result blob read failed: {error}"),
                )
            })?;
            alfars_mine::MineRunRecord::decode_canonical(&bytes).ok()
        } else {
            None
        };
        let semantic_payload = if result_shape_valid {
            Some(committed_mine_payload(coordinator, &committed_envelope)?)
        } else {
            None
        };
        let owner_valid =
            decoded
                .as_ref()
                .zip(semantic_payload.as_ref())
                .is_some_and(|(record, payload)| {
                    alfars_mine::validate_distributed_mine_result(payload, record).is_ok()
                        && record.deterministic_fingerprint == result.semantic_owner_id
                        && record.request_fingerprint
                            == lease
                                .envelope
                                .input_owners
                                .iter()
                                .find(|owner| owner.kind == ResearchTaskInputKind::MineRun)
                                .map(|owner| owner.owner_id.as_str())
                                .unwrap_or("")
                });
        if !result_shape_valid || !owner_valid {
            let mut next = coordinator.journal.clone();
            let status = next
                .tasks
                .get_mut(&lease.envelope.task_id)
                .expect("live lease status checked above");
            status.state = ResearchTaskState::InvalidResult;
            status.terminal_error = Some(DistributedResearchErrorCode::InvalidResult);
            if let Some(wave) = next.waves.get_mut(&lease.envelope.wave_id) {
                wave.state = MiningWaveState::Aborted;
                wave.terminal_error = Some(DistributedResearchErrorCode::InvalidResult);
                wave.updated_at = at;
            }
            coordinator.persist_journal(&next)?;
            coordinator.journal = next;
            coordinator
                .monotonic_deadlines
                .remove(&lease.envelope.task_id);
            let worker_id = coordinator
                .journal
                .sessions
                .iter()
                .find_map(|(worker_id, session)| {
                    (session.session_id == lease.worker_session_id).then_some(worker_id.clone())
                });
            self.append_research_audit(
                lab,
                crate::coordination_audit::ResearchCoordinationAuditKind::ResultInvalid,
                Some(lease.envelope.wave_id.clone()),
                worker_id,
                Some(lease.worker_session_id.clone()),
                Some(lease.envelope.task_id.clone()),
                Some(lease.fencing_epoch),
                vec![
                    result.semantic_owner_id.clone(),
                    result.semantic_owner_sha256.clone(),
                ],
                Some(DistributedResearchErrorCode::InvalidResult),
            )?;
            return Err(distributed_error(
                DistributedResearchErrorCode::InvalidResult,
                "Mine result owner failed canonical validation",
            ));
        }
        let receipt_id = ResearchTaskReceiptId::from_digest(hash_canonical_bytes(
            b"alfars.research-task-result-receipt\0",
            &(
                &result.task_id,
                result.task_fingerprint.as_str(),
                result.semantic_owner_id.as_str(),
                result.semantic_owner_sha256.as_str(),
                &lease.worker_session_id,
                lease.fencing_epoch,
            ),
        )?);
        let receipt = ResearchTaskReceipt {
            format_version: FORMAT_VERSION,
            receipt_id,
            task_id: result.task_id.clone(),
            worker_session_id: lease.worker_session_id.clone(),
            fencing_epoch: lease.fencing_epoch,
            semantic_owner_id: result.semantic_owner_id.clone(),
            semantic_owner_sha256: result.semantic_owner_sha256.clone(),
            committed_at: at,
        };
        let mut next = coordinator.journal.clone();
        let status = next
            .tasks
            .get_mut(&lease.envelope.task_id)
            .expect("live lease status checked above");
        status.state = ResearchTaskState::ResultCommitted;
        status.result = Some(receipt.clone());
        next.task_results
            .insert(result.task_id.clone(), result.clone());
        let wave = next.waves.get_mut(&lease.envelope.wave_id).ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::Integrity,
                "result task has no mining wave",
            )
        })?;
        wave.discovery_completed_task_count = wave
            .discovery_completed_task_count
            .checked_add(1)
            .ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Internal,
                    "completed task count overflow",
                )
            })?;
        wave.updated_at = at;
        #[cfg(test)]
        let completes_performance_batch = coordinator
            .benchmark_task_assignments
            .contains_key(&lease.envelope.task_id)
            && coordinator.benchmark_task_assignments.len() == 32
            && coordinator
                .benchmark_task_assignments
                .keys()
                .all(|task_id| {
                    next.tasks
                        .get(task_id)
                        .is_some_and(|status| status.state == ResearchTaskState::ResultCommitted)
                });
        #[cfg(test)]
        if completes_performance_batch && coordinator.benchmark_final_receipt_tick_micros.is_some()
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::Integrity,
                "performance batch observed two final durable receipt transitions",
            ));
        }
        coordinator.persist_journal(&next)?;
        #[cfg(test)]
        let final_receipt_tick = if completes_performance_batch {
            Some(coordinator.monotonic_now())
        } else {
            None
        };
        coordinator.journal = next;
        #[cfg(test)]
        if let Some(tick) = final_receipt_tick {
            coordinator.benchmark_final_receipt_tick_micros = Some(tick?);
        }
        coordinator
            .monotonic_deadlines
            .remove(&lease.envelope.task_id);
        let worker_id = coordinator
            .journal
            .sessions
            .iter()
            .find_map(|(worker_id, session)| {
                (session.session_id == lease.worker_session_id).then_some(worker_id.clone())
            });
        self.append_research_audit(
            lab,
            crate::coordination_audit::ResearchCoordinationAuditKind::ResultCommitted,
            Some(lease.envelope.wave_id.clone()),
            worker_id,
            Some(lease.worker_session_id.clone()),
            Some(lease.envelope.task_id.clone()),
            Some(lease.fencing_epoch),
            vec![
                result.semantic_owner_id.clone(),
                result.semantic_owner_sha256.clone(),
            ],
            None,
        )?;
        Ok(receipt)
    }

    pub fn research_task_status(
        &self,
        lease: &ResearchTaskLease,
    ) -> Result<ResearchTaskStatus, LabError> {
        let coordinator = self;
        if lease.format_version != FORMAT_VERSION
            || lease.coordinator_generation != coordinator.journal.coordinator_generation
            || coordinator
                .journal
                .task_envelopes
                .get(&lease.envelope.task_id)
                != Some(&lease.envelope)
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::StaleGeneration,
                "task-status lease is not current",
            ));
        }
        let status = coordinator
            .journal
            .tasks
            .get(&lease.envelope.task_id)
            .cloned()
            .ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::NotFound,
                    "task status is not committed",
                )
            })?;
        if status.worker_session_id.as_ref() != Some(&lease.worker_session_id) {
            return Err(distributed_error(
                DistributedResearchErrorCode::StaleSession,
                "task-status session is stale",
            ));
        }
        if status.fencing_epoch != lease.fencing_epoch {
            return Err(distributed_error(
                DistributedResearchErrorCode::StaleFence,
                "task-status fence is stale",
            ));
        }
        Ok(status)
    }

    pub fn drain_research_worker(
        &mut self,
        lab: &mut AlfarsLab,
        worker_id: &ResearchWorkerId,
    ) -> Result<ResearchWorkerDrainReceipt, LabError> {
        let at = lab.clock_now();
        let coordinator = &mut *self;
        let mut next = coordinator.journal.clone();
        let session = next.sessions.get(worker_id).cloned().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::NotFound,
                "research worker is not registered",
            )
        })?;
        if session.state == ResearchWorkerState::Offline {
            return next.drain_receipts.get(worker_id).cloned().ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "offline worker has no durable drain receipt",
                )
            });
        }
        let active_task_count = next
            .tasks
            .values()
            .filter(|status| {
                status.worker_session_id.as_ref() == Some(&session.session_id)
                    && matches!(
                        status.state,
                        ResearchTaskState::Leased | ResearchTaskState::Checkpointed
                    )
            })
            .count();
        let state = if active_task_count == 0 {
            ResearchWorkerState::Offline
        } else {
            ResearchWorkerState::Draining
        };
        next.sessions
            .get_mut(worker_id)
            .expect("session located above")
            .state = state;
        let receipt = ResearchWorkerDrainReceipt {
            format_version: FORMAT_VERSION,
            worker_id: worker_id.clone(),
            session_id: session.session_id,
            state,
            active_task_count,
            released_task_count: 0,
            at,
        };
        next.drain_receipts
            .insert(worker_id.clone(), receipt.clone());
        coordinator.persist_journal(&next)?;
        coordinator.journal = next;
        let kind = if state == ResearchWorkerState::Offline {
            crate::coordination_audit::ResearchCoordinationAuditKind::WorkerOffline
        } else {
            crate::coordination_audit::ResearchCoordinationAuditKind::WorkerDraining
        };
        self.append_research_audit(
            lab,
            kind,
            None,
            Some(worker_id.clone()),
            Some(receipt.session_id.clone()),
            None,
            None,
            Vec::new(),
            None,
        )?;
        Ok(receipt)
    }

    pub fn research_workers(&self, maximum: usize) -> Result<Vec<ResearchWorkerSession>, LabError> {
        if !(1..=MAX_AUTHORITY_WORKERS).contains(&maximum) {
            return Err(distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                "worker query maximum must be within 1..=1024",
            ));
        }
        let coordinator = self;
        Ok(coordinator
            .journal
            .sessions
            .values()
            .take(maximum)
            .cloned()
            .collect())
    }
}

/// Ergonomic combined handle pairing an [`AlfarsLab`] with an optional
/// [`DistributedResearchCoordinator`] for pure-Rust callers and tests.
pub struct DistributedLab {
    pub lab: AlfarsLab,
    pub distributed_research: Option<DistributedResearchCoordinator>,
}

impl std::ops::Deref for DistributedLab {
    type Target = AlfarsLab;

    fn deref(&self) -> &Self::Target {
        &self.lab
    }
}

impl std::ops::DerefMut for DistributedLab {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.lab
    }
}

impl DistributedLab {
    pub fn from_parts(lab: AlfarsLab, coordinator: Option<DistributedResearchCoordinator>) -> Self {
        Self {
            lab,
            distributed_research: coordinator,
        }
    }

    pub fn from_distributed_config(
        clock: Box<dyn alfars_core::time::Clock>,
        launch: DistributedResearchLaunchConfig,
        data_env: alfars_data::AssembledDataEnv,
        factor_warehouse: alfars_warehouse::FactorWarehouseConfig,
        profile: FactorResearchProfile,
        audit: alfars_audit::AuditEngine,
    ) -> Result<Self, LabError> {
        let (lab, coordinator) =
            from_distributed_config(clock, launch, data_env, factor_warehouse, profile, audit)?;
        Ok(Self {
            lab,
            distributed_research: Some(coordinator),
        })
    }

    pub fn close(&mut self) -> Result<(), LabError> {
        if self
            .distributed_research
            .as_ref()
            .is_some_and(DistributedResearchCoordinator::is_running)
        {
            return Err(LabError::Internal(
                "stop the research coordinator before closing Lab".into(),
            ));
        }
        self.distributed_research = None;
        self.lab.close()
    }

    fn coordinator(&self) -> Result<&DistributedResearchCoordinator, LabError> {
        self.distributed_research.as_ref().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::CoordinatorUnavailable,
                "Lab was not opened from a distributed research config",
            )
        })
    }

    fn coordinator_mut(&mut self) -> Result<&mut DistributedResearchCoordinator, LabError> {
        self.distributed_research.as_mut().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::CoordinatorUnavailable,
                "Lab was not opened from a distributed research config",
            )
        })
    }

    pub fn start_research_coordinator(&mut self) -> Result<String, LabError> {
        let Self {
            lab,
            distributed_research,
        } = self;
        let coordinator = distributed_research.as_mut().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::CoordinatorUnavailable,
                "Lab was not opened from a distributed research config",
            )
        })?;
        coordinator.start_research_coordinator(lab)
    }

    pub fn research_listener_clone(&self) -> Result<TcpListener, LabError> {
        self.coordinator()?.research_listener_clone()
    }

    pub fn research_coordinator_endpoint(&self) -> Result<String, LabError> {
        self.coordinator()?.research_coordinator_endpoint()
    }

    pub fn stop_research_coordinator(&mut self) -> Result<(), LabError> {
        self.coordinator_mut()?.stop_research_coordinator()
    }

    pub fn create_mining_snapshot(
        &mut self,
        dataset: &str,
        profile: &FactorResearchProfile,
        limits: &DistributedTaskLimits,
    ) -> Result<(MiningDataSnapshotId, FactorResearchScopeId, Vec<u64>), LabError> {
        let Self {
            lab,
            distributed_research,
        } = self;
        let coordinator = distributed_research.as_mut().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::CoordinatorUnavailable,
                "Lab was not opened from a distributed research config",
            )
        })?;
        coordinator.create_mining_snapshot(lab, dataset, profile, limits)
    }

    pub fn create_mining_wave(&mut self, spec: &MiningWaveSpec) -> Result<MiningWave, LabError> {
        let Self {
            lab,
            distributed_research,
        } = self;
        let coordinator = distributed_research.as_mut().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::CoordinatorUnavailable,
                "Lab was not opened from a distributed research config",
            )
        })?;
        coordinator.create_mining_wave(lab, spec)
    }

    pub fn mining_wave(&self, id: &MiningWaveId) -> Result<MiningWave, LabError> {
        self.coordinator()?.mining_wave(id)
    }

    pub fn start_mining_discovery(&mut self, id: &MiningWaveId) -> Result<MiningWave, LabError> {
        let Self {
            lab,
            distributed_research,
        } = self;
        let coordinator = distributed_research.as_mut().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::CoordinatorUnavailable,
                "Lab was not opened from a distributed research config",
            )
        })?;
        coordinator.start_mining_discovery(lab, id)
    }

    pub fn close_mining_discovery(&mut self, id: &MiningWaveId) -> Result<MiningWave, LabError> {
        let Self {
            lab,
            distributed_research,
        } = self;
        let coordinator = distributed_research.as_mut().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::CoordinatorUnavailable,
                "Lab was not opened from a distributed research config",
            )
        })?;
        coordinator.close_mining_discovery(lab, id)
    }

    pub fn admit_mining_wave(
        &mut self,
        id: &MiningWaveId,
    ) -> Result<alfars_lab::FactorBatchReport, LabError> {
        let Self {
            lab,
            distributed_research,
        } = self;
        let coordinator = distributed_research.as_mut().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::CoordinatorUnavailable,
                "Lab was not opened from a distributed research config",
            )
        })?;
        coordinator.admit_mining_wave(lab, id)
    }

    pub fn register_research_worker(
        &mut self,
        declaration: &ResearchWorkerDeclaration,
    ) -> Result<ResearchWorkerSession, LabError> {
        let Self {
            lab,
            distributed_research,
        } = self;
        let coordinator = distributed_research.as_mut().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::CoordinatorUnavailable,
                "Lab was not opened from a distributed research config",
            )
        })?;
        coordinator.register_research_worker(lab, declaration)
    }

    pub fn lease_research_tasks(
        &mut self,
        session_id: &ResearchWorkerSessionId,
        maximum: usize,
    ) -> Result<ResearchWorkerLeaseResponse, LabError> {
        let Self {
            lab,
            distributed_research,
        } = self;
        let coordinator = distributed_research.as_mut().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::CoordinatorUnavailable,
                "Lab was not opened from a distributed research config",
            )
        })?;
        coordinator.lease_research_tasks(lab, session_id, maximum)
    }

    pub fn renew_research_task(
        &mut self,
        lease: &ResearchTaskLease,
    ) -> Result<ResearchTaskRenewResponse, LabError> {
        let Self {
            lab,
            distributed_research,
        } = self;
        let coordinator = distributed_research.as_mut().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::CoordinatorUnavailable,
                "Lab was not opened from a distributed research config",
            )
        })?;
        coordinator.renew_research_task(lab, lease)
    }

    pub fn checkpoint_research_task(
        &mut self,
        lease: &ResearchTaskLease,
        checkpoint: &ResearchTaskCheckpoint,
    ) -> Result<ResearchTaskCheckpointReceipt, LabError> {
        let Self {
            lab,
            distributed_research,
        } = self;
        let coordinator = distributed_research.as_mut().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::CoordinatorUnavailable,
                "Lab was not opened from a distributed research config",
            )
        })?;
        coordinator.checkpoint_research_task(lab, lease, checkpoint)
    }

    pub fn commit_research_task(
        &mut self,
        lease: &ResearchTaskLease,
        result: &ResearchTaskResult,
    ) -> Result<ResearchTaskReceipt, LabError> {
        let Self {
            lab,
            distributed_research,
        } = self;
        let coordinator = distributed_research.as_mut().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::CoordinatorUnavailable,
                "Lab was not opened from a distributed research config",
            )
        })?;
        coordinator.commit_research_task(lab, lease, result)
    }

    pub fn research_task_status(
        &self,
        lease: &ResearchTaskLease,
    ) -> Result<ResearchTaskStatus, LabError> {
        self.coordinator()?.research_task_status(lease)
    }

    pub fn drain_research_worker(
        &mut self,
        worker_id: &ResearchWorkerId,
    ) -> Result<ResearchWorkerDrainReceipt, LabError> {
        let Self {
            lab,
            distributed_research,
        } = self;
        let coordinator = distributed_research.as_mut().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::CoordinatorUnavailable,
                "Lab was not opened from a distributed research config",
            )
        })?;
        coordinator.drain_research_worker(lab, worker_id)
    }

    pub fn research_workers(&self, maximum: usize) -> Result<Vec<ResearchWorkerSession>, LabError> {
        self.coordinator()?.research_workers(maximum)
    }

    pub fn open_research_task_blob(
        &mut self,
        authorization: &ResearchBlobLeaseAuthorization,
        sha256: &str,
    ) -> Result<(ResearchTransferBlobDescriptor, std::fs::File), LabError> {
        self.coordinator_mut()?
            .open_research_task_blob(authorization, sha256)
    }

    pub fn admit_research_task_blob<R: Read>(
        &mut self,
        authorization: &ResearchBlobLeaseAuthorization,
        descriptor: &ResearchTransferBlobDescriptor,
        reader: &mut R,
    ) -> Result<ResearchBlobUploadReceipt, LabError> {
        self.coordinator_mut()?
            .admit_research_task_blob(authorization, descriptor, reader)
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn append_research_audit(
        &mut self,
        kind: crate::coordination_audit::ResearchCoordinationAuditKind,
        wave_id: Option<MiningWaveId>,
        worker_id: Option<ResearchWorkerId>,
        session_id: Option<ResearchWorkerSessionId>,
        task_id: Option<ResearchTaskId>,
        fencing_epoch: Option<u64>,
        owner_ids: Vec<String>,
        error: Option<DistributedResearchErrorCode>,
    ) -> Result<(), LabError> {
        let Self {
            lab,
            distributed_research,
        } = self;
        let coordinator = distributed_research.as_ref().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::CoordinatorUnavailable,
                "distributed audit requires an opened coordinator",
            )
        })?;
        coordinator.append_research_audit(
            lab,
            kind,
            wave_id,
            worker_id,
            session_id,
            task_id,
            fencing_epoch,
            owner_ids,
            error,
        )
    }

    #[cfg(test)]
    pub fn begin_benchmark_blob_transfer(
        &mut self,
        authorization: &ResearchBlobLeaseAuthorization,
        descriptor: &ResearchTransferBlobDescriptor,
    ) -> Result<(), LabError> {
        self.coordinator_mut()?
            .begin_benchmark_blob_transfer(authorization, descriptor)
    }

    #[cfg(test)]
    pub fn finish_benchmark_blob_transfer(
        &mut self,
        authorization: &ResearchBlobLeaseAuthorization,
        descriptor: &ResearchTransferBlobDescriptor,
    ) -> Result<(), LabError> {
        self.coordinator_mut()?
            .finish_benchmark_blob_transfer(authorization, descriptor)
    }

    #[cfg(test)]
    pub fn pause_completed_performance_mining_batch(&mut self) -> Result<u64, LabError> {
        self.coordinator_mut()?
            .pause_completed_performance_mining_batch()
    }

    #[cfg(test)]
    pub fn abandon_mining_wave_for_performance(
        &mut self,
        ids: &[MiningWaveId],
    ) -> Result<Vec<MiningWave>, LabError> {
        let Self {
            lab,
            distributed_research,
        } = self;
        let coordinator = distributed_research.as_mut().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::CoordinatorUnavailable,
                "Lab was not opened from a distributed research config",
            )
        })?;
        coordinator.abandon_mining_wave_for_performance(lab, ids)
    }
}

#[cfg(test)]
#[cfg(target_os = "linux")]
mod tests {
    use std::fs;
    use std::io::{self, Read};
    use std::os::unix::fs::PermissionsExt;
    use std::thread;
    use std::time::Duration as StdDuration;

    use super::*;
    use alfars_audit::{AuditEngine, SignerHandle};
    use alfars_core::ids::StorageHandle;
    use alfars_core::time::{Date, DateRange, FrozenClock, TradingDate};
    use alfars_lab::records::{ChronologicalFold, FactorDateRange};
    use alfars_mine::MineRunSourceDecl;
    use alfars_persistence::{PersistenceError, PersistenceStore};
    use alfars_warehouse::FactorWarehouseConfig;
    use alfars_warehouse::FalseDiscoveryRateMethod;

    struct CoordinatorFixture {
        coordinator: Option<DistributedResearchCoordinator>,
        warehouse: alfars_warehouse::FactorWarehouseStore,
        launch: DistributedResearchLaunchConfig,
        _warehouse_root: tempfile::TempDir,
        _journal_root: tempfile::TempDir,
        _transfer_root: tempfile::TempDir,
    }

    #[derive(Clone)]
    struct AuthenticExecutionEvidence {
        lease: ResearchTaskLease,
        result: ResearchTaskResult,
        result_bytes: Vec<u8>,
        manifest_bytes: Vec<u8>,
        payload_bytes: Vec<u8>,
        cache: ResearchTransferStore,
        _cache_root: std::sync::Arc<tempfile::TempDir>,
        member_count: usize,
    }

    fn authentic_execution() -> AuthenticExecutionEvidence {
        static EVIDENCE: std::sync::OnceLock<AuthenticExecutionEvidence> =
            std::sync::OnceLock::new();
        EVIDENCE
            .get_or_init(|| {
                let anchor = "distributed_mining_windows_worker_linux_authority_real_data";
                let fixture = alfars_data::testkit::tushare_daily_two_symbols_window(
                    anchor,
                    Date::from_civil(2024, 6, 12).unwrap(),
                    Date::from_civil(2024, 6, 19).unwrap(),
                    None,
                );
                let mut instrument_ids = fixture
                    .symbols
                    .iter()
                    .map(|symbol| {
                        alfars_data::storage::sources::stable_instrument_id(symbol).as_u64()
                    })
                    .collect::<Vec<_>>();
                instrument_ids.sort_unstable();
                instrument_ids.dedup();
                let date_images = vec![
                    MiningDateImage {
                        role: alfars_data::legacy::research::MiningDateImageRole::Train,
                        fold_ordinal: Some(0),
                        range: DateRange::new(
                            Date::from_civil(2024, 6, 12).unwrap(),
                            Date::from_civil(2024, 6, 13).unwrap(),
                        )
                        .unwrap(),
                    },
                    MiningDateImage {
                        role: alfars_data::legacy::research::MiningDateImageRole::Validation,
                        fold_ordinal: Some(0),
                        range: DateRange::new(
                            Date::from_civil(2024, 6, 14).unwrap(),
                            Date::from_civil(2024, 6, 17).unwrap(),
                        )
                        .unwrap(),
                    },
                    MiningDateImage {
                        role: alfars_data::legacy::research::MiningDateImageRole::FinalHoldout,
                        fold_ordinal: None,
                        range: DateRange::new(
                            Date::from_civil(2024, 6, 18).unwrap(),
                            Date::from_civil(2024, 6, 19).unwrap(),
                        )
                        .unwrap(),
                    },
                ];
                let research = alfars_core::time::ResearchCtx::new(
                    alfars_core::time::ResearchCutoff::Instant(fixture.as_of),
                    1,
                );
                let visibility = alfars_core::time::VisibilityCtx::Research(research);
                let task_cap = 1024usize * 1024 * 1024;
                let manifest = fixture
                    .env
                    .mining_data_snapshot(
                        &visibility,
                        &alfars_data::legacy::research::MiningDataSnapshotRequest {
                            format_version: FORMAT_VERSION,
                            dataset: fixture.table.1,
                            range: fixture.window,
                            cutoff: fixture.as_of,
                            generation: 1,
                            market: "CN".into(),
                            frequency: alfars_core::time::Frequency::D1,
                            universe_selection_fingerprint: "f".repeat(64),
                            instrument_ids: instrument_ids.clone(),
                            date_images: date_images.clone(),
                            max_manifest_members: 64,
                            max_manifest_bytes: 8 * 1024 * 1024,
                            max_snapshot_bytes: 1024 * 1024 * 1024,
                            max_task_allocation_bytes: task_cap,
                        },
                    )
                    .unwrap();
                let manifest_bytes = manifest.canonical_bytes().unwrap();
                let cache_root = std::sync::Arc::new(private_root());
                let maximum_blob = manifest
                    .members
                    .iter()
                    .map(|member| member.byte_len)
                    .chain(std::iter::once(manifest_bytes.len() as u64))
                    .max()
                    .unwrap()
                    .max(8 * 1024 * 1024);
                let cache = ResearchTransferStore::open(&ResearchTransferStoreConfig {
                    root: cache_root.path().to_path_buf(),
                    max_blob_bytes: maximum_blob,
                    max_total_bytes: manifest
                        .total_bytes
                        .checked_add(manifest_bytes.len() as u64)
                        .and_then(|bytes| bytes.checked_add(8 * 1024 * 1024))
                        .unwrap(),
                    max_blob_count: manifest.members.len() + 2,
                    buffer_bytes: 64 * 1024,
                    max_task_allocation_bytes: task_cap,
                })
                .unwrap();
                let manifest_descriptor = ResearchTransferBlobDescriptor {
                    format_version: FORMAT_VERSION,
                    sha256: format!("{:x}", Sha256::digest(&manifest_bytes)),
                    byte_len: manifest_bytes.len() as u64,
                    media_type: ResearchTransferMediaType::DataSnapshotManifest,
                };
                cache
                    .admit(&manifest_descriptor, &mut Cursor::new(&manifest_bytes))
                    .unwrap();
                for member in &manifest.members {
                    let mut reader = fixture
                        .env
                        .open_mining_data_member(
                            &visibility,
                            &manifest,
                            &member.relative_name,
                            task_cap,
                        )
                        .unwrap();
                    cache
                        .admit(
                            &ResearchTransferBlobDescriptor {
                                format_version: FORMAT_VERSION,
                                sha256: member.sha256.clone(),
                                byte_len: member.byte_len,
                                media_type: ResearchTransferMediaType::DataSnapshotMember,
                            },
                            &mut reader,
                        )
                        .unwrap();
                }
                let request = MineRunRequest {
                    objective: "rank_ic".into(),
                    universe: instrument_ids,
                    operators: vec!["add".into(), "sub".into(), "mul".into()],
                    fields: vec!["close".into(), "prev_close".into(), "volume".into()],
                    train: date_images[0].range,
                    validation: date_images[1].range,
                    test: None,
                    budget: 8,
                    max_task_allocation_bytes: task_cap as u64,
                    source: MineRunSourceDecl::Gp,
                };
                request.validate().unwrap();
                let request_fingerprint = request.deterministic_fingerprint().unwrap();
                let task_id = ResearchTaskId::from_digest(
                    hash_canonical_bytes(
                        b"alfars.authentic-distributed-test-task\0",
                        &(manifest.id.as_str(), request_fingerprint.as_str()),
                    )
                    .unwrap(),
                );
                let semantic_task_fingerprint = mine_semantic_task_fingerprint(
                    &manifest.id,
                    0,
                    &request_fingerprint,
                    17,
                    task_cap,
                )
                .unwrap();
                let payload = alfars_mine::DistributedMineDiscoveryPayload {
                    format_version: FORMAT_VERSION,
                    request: request.clone(),
                    request_ordinal: 0,
                    task_fingerprint: semantic_task_fingerprint,
                    deterministic_seed: 17,
                    max_task_allocation_bytes: task_cap,
                };
                let payload_bytes = payload.encode_canonical().unwrap();
                let payload_descriptor = ResearchTransferBlobDescriptor {
                    format_version: FORMAT_VERSION,
                    sha256: format!("{:x}", Sha256::digest(&payload_bytes)),
                    byte_len: payload_bytes.len() as u64,
                    media_type: ResearchTransferMediaType::MineDiscoveryPayload,
                };
                cache
                    .admit(&payload_descriptor, &mut Cursor::new(&payload_bytes))
                    .unwrap();
                let request_bytes = request.encode_canonical().unwrap();
                let mut envelope = ResearchTaskEnvelope {
                    format_version: FORMAT_VERSION,
                    task_id,
                    wave_id: MiningWaveId::parse("b".repeat(64)).unwrap(),
                    kind: ResearchTaskKind::DiscoveryFold,
                    ordinal: 0,
                    data_snapshot_id: manifest.id.clone(),
                    data_manifest: manifest_descriptor,
                    permitted_date_images: date_images[..2].to_vec(),
                    input_owners: vec![
                        ResearchTaskInputOwner {
                            kind: ResearchTaskInputKind::DataSnapshot,
                            owner_id: manifest.id.as_str().to_string(),
                            owner_sha256: format!("{:x}", Sha256::digest(&manifest_bytes)),
                        },
                        ResearchTaskInputOwner {
                            kind: ResearchTaskInputKind::MineRun,
                            owner_id: request_fingerprint,
                            owner_sha256: format!("{:x}", Sha256::digest(&request_bytes)),
                        },
                    ],
                    payload: payload_descriptor,
                    required_capability: ResearchWorkerCapability::CpuMineDataCacheV1,
                    deterministic_seed: 17,
                    limits: DistributedTaskLimits::new(
                        64,
                        8 * 1024 * 1024,
                        1024 * 1024 * 1024,
                        2,
                        2,
                        4,
                        64,
                        32,
                        8 * 1024 * 1024,
                        8 * 1024 * 1024,
                        256 * 1024 * 1024,
                        512 * 1024 * 1024,
                        2,
                        1,
                        task_cap,
                    )
                    .unwrap(),
                    fingerprint: String::new(),
                };
                envelope.fingerprint =
                    hash_canonical(b"alfars.research-task-envelope\0", &envelope).unwrap();
                let lease = ResearchTaskLease {
                    format_version: FORMAT_VERSION,
                    envelope,
                    worker_session_id: ResearchWorkerSessionId::parse("c".repeat(64)).unwrap(),
                    fencing_epoch: 1,
                    coordinator_generation: 1,
                    lease_ttl: Duration::from_micros(LEASE_TTL_MICROS),
                    renew_after: Duration::from_micros(RENEW_AFTER_MICROS),
                };
                let first = execute_cached_research_task(&lease, &cache, None).unwrap();
                let second =
                    execute_cached_research_task(&lease, &cache, Some(&first.checkpoint_bytes))
                        .unwrap();
                assert_eq!(first.result, second.result);
                assert_eq!(first.result_bytes, second.result_bytes);
                AuthenticExecutionEvidence {
                    lease,
                    result: first.result,
                    result_bytes: first.result_bytes,
                    manifest_bytes,
                    payload_bytes,
                    cache,
                    _cache_root: cache_root,
                    member_count: manifest.members.len(),
                }
            })
            .clone()
    }

    fn private_root() -> tempfile::TempDir {
        let root = tempfile::tempdir().unwrap();
        fs::set_permissions(root.path(), fs::Permissions::from_mode(0o700)).unwrap();
        root
    }

    fn test_limits() -> DistributedTaskLimits {
        DistributedTaskLimits::new(
            16,
            1024 * 1024,
            8 * 1024 * 1024,
            8,
            4,
            8,
            64,
            16,
            1024 * 1024,
            1024 * 1024,
            1024 * 1024,
            1024 * 1024,
            8,
            4,
            8 * 1024 * 1024,
        )
        .unwrap()
    }

    fn profile() -> FactorResearchProfile {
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
            family_alias: "distributed-test-family".into(),
            family_description: "Distributed research infrastructure lower bound".into(),
            market: "CN".into(),
            universe: "cap_top(64)".into(),
            fdr_method: FalseDiscoveryRateMethod::BenjaminiHochberg,
            fdr_alpha: 0.05,
            minimum_effect: 0.01,
            desired_power: 0.8,
            actor: "distributed-test".into(),
            window: DateRange::new(Date::from_days(1), Date::from_days(40)).unwrap(),
            folds: vec![fold(1, 10, 11, 15), fold(16, 25, 26, 30)],
            final_holdout: DateRange::new(Date::from_days(31), Date::from_days(40)).unwrap(),
            bins: 5,
            booksize: 1_000_000.0,
            capacity_booksize: 1_000_000.0,
            participation_cap: 0.05,
            max_task_allocation_bytes: 64 * 1024 * 1024,
            deterministic_fingerprint: String::new(),
        };
        let bytes = serde_json::to_vec(&profile).unwrap();
        let mut digest = Sha256::new();
        digest.update(b"alfars.factor-research-profile\0");
        digest.update((bytes.len() as u64).to_be_bytes());
        digest.update(bytes);
        profile.deterministic_fingerprint = format!("{:x}", digest.finalize());
        profile.validate().unwrap();
        profile
    }

    fn discovery_requests(profile: &FactorResearchProfile) -> Vec<MineRunRequest> {
        profile
            .folds
            .iter()
            .map(|fold| MineRunRequest {
                objective: "rank_ic".into(),
                universe: vec![1, 2, 3],
                operators: vec!["add".into(), "ts_mean".into()],
                fields: vec!["close".into(), "volume".into()],
                train: DateRange::new(fold.train.start.date(), fold.train.end.date()).unwrap(),
                validation: DateRange::new(
                    fold.validation.start.date(),
                    fold.validation.end.date(),
                )
                .unwrap(),
                test: None,
                budget: 20,
                max_task_allocation_bytes: 8 * 1024 * 1024,
                source: MineRunSourceDecl::Gp,
            })
            .collect()
    }

    fn wave_spec() -> MiningWaveSpec {
        let profile = profile();
        MiningWaveSpec::new(
            "distributed-test".into(),
            profile.clone(),
            alfars_contracts::domain_ids::expr::FactorResearchScopeId::parse("9".repeat(64))
                .unwrap(),
            MiningDataSnapshotId::parse("a".repeat(64)).unwrap(),
            discovery_requests(&profile),
            test_limits(),
        )
        .unwrap()
    }

    fn launch(journal_root: &Path, transfer_root: &Path) -> DistributedResearchLaunchConfig {
        DistributedResearchLaunchConfig {
            format_version: FORMAT_VERSION,
            listen: "127.0.0.1:0".into(),
            journal_schema: "distributed-research-v1".into(),
            journal_root: journal_root.to_path_buf(),
            journal_max_key_bytes: 256,
            journal_max_record_bytes: 8 * 1024 * 1024,
            journal_max_records: 256,
            journal_max_state_bytes: 64 * 1024 * 1024,
            journal_max_stale_tmp_entries: 16,
            journal_max_task_allocation_bytes: 128 * 1024 * 1024,
            transfer_root: transfer_root.to_path_buf(),
            transfer_max_blob_bytes: 8 * 1024 * 1024,
            transfer_max_total_bytes: 64 * 1024 * 1024,
            transfer_max_blob_count: 256,
            transfer_buffer_bytes: 4096,
            transfer_max_task_allocation_bytes: 64 * 1024 * 1024,
            credential_roster: vec![ResearchWorkerCredentialAdmission {
                node_name: "linux-one".into(),
                credential_sha256: "c".repeat(64),
            }],
            code_git_hash: "a".repeat(40),
            cargo_lock_sha256: "b".repeat(64),
            rustc_semver: "rustc 1.97.0".into(),
            feature_fingerprint: "d".repeat(64),
            allowed_binaries: vec![ResearchWorkerBinaryAdmission {
                operating_system: ResearchWorkerOperatingSystem::Linux,
                architecture: ResearchWorkerArchitecture::X86_64,
                pointer_width: 64,
                compute: ResearchWorkerCompute::Cpu,
                binary_sha256: "e".repeat(64),
            }],
        }
    }

    fn fixture() -> CoordinatorFixture {
        let warehouse_root = private_root();
        let journal_root = private_root();
        let transfer_root = private_root();
        let warehouse_config = FactorWarehouseConfig {
            format_version: alfars_warehouse::WAREHOUSE_FORMAT_VERSION,
            research_namespace: "distributed-test".into(),
            root: warehouse_root.path().to_path_buf(),
            max_artifact_bytes: 32 * 1024 * 1024,
            max_inline_metadata_bytes: 256 * 1024,
            max_batch_metadata_bytes: 1024 * 1024,
            max_batch_metadata_rows: 256,
            max_batch_candidates: 32,
            max_query_rows: 64,
            orphan_grace_micros: 1,
        };
        let warehouse = alfars_warehouse::FactorWarehouseStore::open(&warehouse_config)
            .expect("open test warehouse"); // policy: allow-expect
        warehouse.initialize().unwrap();
        let mut launch = launch(journal_root.path(), transfer_root.path());
        launch.validate().unwrap();
        let coordinator =
            DistributedResearchCoordinator::open(&launch, Timestamp::from_micros(10), &warehouse)
                .unwrap();
        CoordinatorFixture {
            coordinator: Some(coordinator),
            warehouse,
            launch,
            _warehouse_root: warehouse_root,
            _journal_root: journal_root,
            _transfer_root: transfer_root,
        }
    }

    fn descriptor(
        marker: u8,
        media_type: alfars_persistence::legacy::research_transfer::ResearchTransferMediaType,
    ) -> ResearchTransferBlobDescriptor {
        ResearchTransferBlobDescriptor {
            format_version: FORMAT_VERSION,
            sha256: format!("{marker:02x}").repeat(32),
            byte_len: 10,
            media_type,
        }
    }

    fn lease_fixture(
        coordinator: &mut DistributedResearchCoordinator,
    ) -> (ResearchTaskLease, ResearchBlobLeaseAuthorization) {
        let task_id = ResearchTaskId::parse("1".repeat(64)).unwrap();
        let worker_id = ResearchWorkerId::from_digest(
            hash_canonical_bytes(
                b"alfars.research-worker\0",
                &("linux-one", "c".repeat(64).as_str()),
            )
            .unwrap(),
        );
        let session_id = ResearchWorkerSessionId::parse("3".repeat(64)).unwrap();
        let envelope = ResearchTaskEnvelope {
            format_version: FORMAT_VERSION,
            task_id: task_id.clone(),
            wave_id: MiningWaveId::parse("4".repeat(64)).unwrap(),
            kind: ResearchTaskKind::DiscoveryFold,
            ordinal: 0,
            data_snapshot_id: MiningDataSnapshotId::parse("5".repeat(64)).unwrap(),
            data_manifest: descriptor(0x66, ResearchTransferMediaType::DataSnapshotManifest),
            permitted_date_images: Vec::new(),
            input_owners: Vec::new(),
            payload: descriptor(0x77, ResearchTransferMediaType::MineDiscoveryPayload),
            required_capability: ResearchWorkerCapability::CpuMineDataCacheV1,
            deterministic_seed: 1,
            limits: test_limits(),
            fingerprint: "8".repeat(64),
        };
        let session = ResearchWorkerSession {
            format_version: FORMAT_VERSION,
            worker_id: worker_id.clone(),
            node_name: "linux-one".into(),
            session_id: session_id.clone(),
            coordinator_generation: coordinator.journal.coordinator_generation,
            state: ResearchWorkerState::Active,
            build: ResearchWorkerBuild {
                code_git_hash: "a".repeat(40),
                cargo_lock_sha256: "b".repeat(64),
                rustc_semver: "rustc 1.97.0".into(),
                feature_fingerprint: "d".repeat(64),
                binary_sha256: "e".repeat(64),
            },
            platform: ResearchWorkerPlatform {
                operating_system: ResearchWorkerOperatingSystem::Linux,
                architecture: ResearchWorkerArchitecture::X86_64,
                pointer_width: 64,
                compute: ResearchWorkerCompute::Cpu,
            },
            capabilities: vec![ResearchWorkerCapability::CpuMineDataCacheV1],
            registered_at: Timestamp::from_micros(10),
        };
        coordinator
            .journal
            .task_envelopes
            .insert(task_id.clone(), envelope.clone());
        coordinator.journal.tasks.insert(
            task_id.clone(),
            ResearchTaskStatus {
                format_version: FORMAT_VERSION,
                task_id: task_id.clone(),
                state: ResearchTaskState::Leased,
                worker_session_id: Some(session_id.clone()),
                fencing_epoch: 7,
                checkpoint: None,
                result: None,
                terminal_error: None,
            },
        );
        coordinator.journal.sessions.insert(worker_id, session);
        coordinator
            .monotonic_deadlines
            .insert(task_id.clone(), u64::MAX);
        let lease = ResearchTaskLease {
            format_version: FORMAT_VERSION,
            envelope,
            worker_session_id: session_id.clone(),
            fencing_epoch: 7,
            coordinator_generation: coordinator.journal.coordinator_generation,
            lease_ttl: Duration::from_micros(LEASE_TTL_MICROS),
            renew_after: Duration::from_micros(RENEW_AFTER_MICROS),
        };
        let authorization = ResearchBlobLeaseAuthorization {
            format_version: FORMAT_VERSION,
            task_id,
            task_fingerprint: lease.envelope.fingerprint.clone(),
            worker_session_id: session_id,
            coordinator_generation: coordinator.journal.coordinator_generation,
            fencing_epoch: 7,
        };
        (lease, authorization)
    }

    fn worker_declaration() -> ResearchWorkerDeclaration {
        ResearchWorkerDeclaration {
            format_version: FORMAT_VERSION,
            node_name: "linux-one".into(),
            build: ResearchWorkerBuild {
                code_git_hash: "a".repeat(40),
                cargo_lock_sha256: "b".repeat(64),
                rustc_semver: "rustc 1.97.0".into(),
                feature_fingerprint: "d".repeat(64),
                binary_sha256: "e".repeat(64),
            },
            platform: ResearchWorkerPlatform {
                operating_system: ResearchWorkerOperatingSystem::Linux,
                architecture: ResearchWorkerArchitecture::X86_64,
                pointer_width: 64,
                compute: ResearchWorkerCompute::Cpu,
            },
            capabilities: vec![ResearchWorkerCapability::CpuMineDataCacheV1],
            max_concurrent_tasks: 1,
            max_task_allocation_bytes: 8 * 1024 * 1024,
        }
    }

    fn install_discovering_wave(
        coordinator: &mut DistributedResearchCoordinator,
        lease: &ResearchTaskLease,
    ) {
        let spec = wave_spec();
        coordinator
            .journal
            .specs
            .insert(spec.spec_id.clone(), spec.clone());
        coordinator.journal.waves.insert(
            lease.envelope.wave_id.clone(),
            MiningWave {
                format_version: FORMAT_VERSION,
                id: lease.envelope.wave_id.clone(),
                spec_id: spec.spec_id,
                sequence: 1,
                state: MiningWaveState::Discovering,
                coordinator_generation: coordinator.journal.coordinator_generation,
                profile_fingerprint: spec.profile.deterministic_fingerprint,
                research_scope_id: spec.research_scope_id,
                data_snapshot_id: lease.envelope.data_snapshot_id.clone(),
                discovery_task_count: 1,
                discovery_completed_task_count: 0,
                directed_candidate_count: 0,
                terminal_error: None,
                warehouse_batch_id: None,
                created_at: Timestamp::from_micros(10),
                updated_at: Timestamp::from_micros(10),
            },
        );
    }

    fn audit_path() -> Vec<alfars_audit::SignedAuditEvent> {
        let mut fixture = fixture();
        let mut coordinator = fixture.coordinator.take().unwrap();
        let evidence = authentic_execution();
        let (mut seed_lease, _) = lease_fixture(&mut coordinator);
        let operational_task_id = seed_lease.envelope.task_id.clone();
        let operational_wave_id = seed_lease.envelope.wave_id.clone();
        seed_lease.envelope = evidence.lease.envelope.clone();
        seed_lease.envelope.task_id = operational_task_id;
        seed_lease.envelope.wave_id = operational_wave_id;
        seed_lease.envelope.fingerprint = String::new();
        seed_lease.envelope.fingerprint =
            hash_canonical(b"alfars.research-task-envelope\0", &seed_lease.envelope).unwrap();
        coordinator.journal.task_envelopes.insert(
            seed_lease.envelope.task_id.clone(),
            seed_lease.envelope.clone(),
        );
        coordinator
            .transfer_store
            .admit(
                &seed_lease.envelope.payload,
                &mut Cursor::new(&evidence.payload_bytes),
            )
            .unwrap();
        install_discovering_wave(&mut coordinator, &seed_lease);
        let initial_session_id = seed_lease.worker_session_id.clone();
        let initial_status = coordinator
            .journal
            .tasks
            .get_mut(&seed_lease.envelope.task_id)
            .unwrap();
        initial_status.state = ResearchTaskState::Ready;
        initial_status.worker_session_id = None;
        initial_status.fencing_epoch = 0;
        coordinator.monotonic_deadlines.clear();
        coordinator
            .session_capacities
            .insert(initial_session_id.clone(), 1);
        let payload =
            alfars_mine::DistributedMineDiscoveryPayload::decode_canonical(&evidence.payload_bytes)
                .unwrap();
        let checkpoint_bytes = alfars_mine::DistributedMineCheckpoint::started(&payload)
            .unwrap()
            .encode_canonical()
            .unwrap();
        let checkpoint_descriptor = ResearchTransferBlobDescriptor {
            format_version: FORMAT_VERSION,
            sha256: format!("{:x}", Sha256::digest(&checkpoint_bytes)),
            byte_len: checkpoint_bytes.len() as u64,
            media_type: ResearchTransferMediaType::MineDiscoveryCheckpoint,
        };
        coordinator
            .transfer_store
            .admit(&checkpoint_descriptor, &mut Cursor::new(&checkpoint_bytes))
            .unwrap();
        coordinator.persist().unwrap();
        let old_worker = coordinator.journal.sessions.keys().next().unwrap().clone();
        let clock = FrozenClock::new(Timestamp::from_micros(20));
        let audit = AuditEngine::new(&clock, SignerHandle::new(), StorageHandle::new(13));
        let mut lab = DistributedLab::from_parts(
            AlfarsLab::new(
                Box::new(clock),
                PersistenceStore::new(StorageHandle::new(13), "distributed-test".into()),
                audit,
            ),
            None,
        );
        lab.distributed_research = Some(coordinator);
        lab.append_research_audit(
            crate::coordination_audit::ResearchCoordinationAuditKind::AuthorityOpened,
            None,
            None,
            None,
            None,
            None,
            Vec::new(),
            None,
        )
        .unwrap();
        let granted = lab
            .lease_research_tasks(&initial_session_id, 1)
            .unwrap()
            .leases
            .into_iter()
            .next()
            .unwrap();
        lab.checkpoint_research_task(
            &granted,
            &ResearchTaskCheckpoint {
                format_version: FORMAT_VERSION,
                task_id: granted.envelope.task_id.clone(),
                sequence: 1,
                task_fingerprint: granted.envelope.fingerprint.clone(),
                payload: checkpoint_descriptor,
            },
        )
        .unwrap();
        assert_eq!(
            lab.drain_research_worker(&old_worker).unwrap().state,
            ResearchWorkerState::Draining
        );
        let session = lab.register_research_worker(&worker_declaration()).unwrap();
        let response = lab.lease_research_tasks(&session.session_id, 1).unwrap();
        let resumed = response.leases.first().unwrap_or_else(|| {
            let coordinator = lab.distributed_research.as_ref().unwrap();
            panic!(
                "drained checkpoint was not reassigned: response={response:?}, status={:?}, wave={:?}, session={session:?}, assignments={:?}",
                coordinator
                    .journal
                    .tasks
                    .get(&seed_lease.envelope.task_id),
                coordinator
                    .journal
                    .waves
                    .get(&seed_lease.envelope.wave_id),
                coordinator
                    .journal
                    .worker_wave_assignments
                    .get(&seed_lease.envelope.wave_id),
            )
        });
        lab.renew_research_task(resumed).unwrap();
        lab.audit_engine()
            .query(&alfars_audit::AuditQuery::default())
            .events
    }

    fn assert_code(error: LabError, expected: DistributedResearchErrorCode) {
        assert!(matches!(
            error,
            LabError::DistributedResearch { code, .. } if code == expected
        ));
    }

    #[test]
    fn distributed_mining_coordinator_restart_exact() {
        let mut fixture = fixture();
        let first = fixture.coordinator.take().unwrap();
        let first_generation = first.journal.coordinator_generation;
        let authority_id = first.authority.binding().authority_id.clone();
        drop(first);
        let second = DistributedResearchCoordinator::open(
            &fixture.launch,
            Timestamp::from_micros(20),
            &fixture.warehouse,
        )
        .unwrap();
        assert_eq!(second.journal.coordinator_generation, first_generation + 1);
        assert_eq!(second.authority.binding().authority_id, authority_id);
    }

    #[test]
    fn distributed_mining_stale_fence_rejected() {
        let mut fixture = fixture();
        let coordinator = fixture.coordinator.as_mut().unwrap();
        let (mut lease, _) = lease_fixture(coordinator);
        lease.fencing_epoch -= 1;
        let error = coordinator.validate_live_lease(&lease).unwrap_err();
        assert_code(error, DistributedResearchErrorCode::StaleFence);
    }

    #[test]
    fn distributed_mining_monotonic_lease_clock_exact() {
        let mut fixture = fixture();
        let coordinator = fixture.coordinator.as_mut().unwrap();
        let (lease, _) = lease_fixture(coordinator);
        assert_eq!(
            (lease.lease_ttl, lease.renew_after),
            ResearchTaskLease::fixed_timing()
        );
        coordinator.last_monotonic_tick = u64::MAX;
        let error = coordinator.validate_live_lease(&lease).unwrap_err();
        assert_code(error, DistributedResearchErrorCode::Integrity);
    }

    struct SlowReader {
        bytes: io::Cursor<Vec<u8>>,
        delayed: bool,
    }

    impl Read for SlowReader {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            if !self.delayed {
                self.delayed = true;
                thread::sleep(StdDuration::from_millis(150));
            }
            self.bytes.read(buffer)
        }
    }

    #[test]
    fn distributed_mining_blob_lease_stage_authorization_exact() {
        let mut fixture = fixture();
        let mut coordinator = fixture.coordinator.take().unwrap();
        let (_, authorization) = lease_fixture(&mut coordinator);
        let deadline = coordinator.monotonic_now().unwrap() + 100_000;
        coordinator
            .monotonic_deadlines
            .insert(authorization.task_id.clone(), deadline);
        let bytes = b"checkpoint".to_vec();
        let upload = ResearchTransferBlobDescriptor {
            format_version: FORMAT_VERSION,
            sha256: format!("{:x}", Sha256::digest(&bytes)),
            byte_len: bytes.len() as u64,
            media_type: ResearchTransferMediaType::MineDiscoveryCheckpoint,
        };
        let clock = FrozenClock::new(Timestamp::from_micros(10));
        let audit = AuditEngine::new(&clock, SignerHandle::new(), StorageHandle::new(9));
        let mut lab = DistributedLab::from_parts(
            AlfarsLab::new(
                Box::new(clock),
                PersistenceStore::new(StorageHandle::new(9), "distributed-test".into()),
                audit,
            ),
            None,
        );
        lab.distributed_research = Some(coordinator);
        let mut reader = SlowReader {
            bytes: io::Cursor::new(bytes),
            delayed: false,
        };
        let error = lab
            .admit_research_task_blob(&authorization, &upload, &mut reader)
            .unwrap_err();
        assert_code(error, DistributedResearchErrorCode::LeaseExpired);
        let transfer = &lab.distributed_research.as_ref().unwrap().transfer_store;
        assert!(matches!(
            transfer.open_blob(&upload),
            Err(PersistenceError::NotFound)
        ));
    }

    #[test]
    fn distributed_mining_benchmark_blob_transfer_completion_exact() {
        let mut fixture = fixture();
        let mut coordinator = fixture.coordinator.take().unwrap();
        let (lease, authorization) = lease_fixture(&mut coordinator);
        let descriptor = lease.envelope.payload.clone();
        let worker_id = coordinator.journal.sessions.keys().next().cloned().unwrap();
        let clock = FrozenClock::new(Timestamp::from_micros(10));
        let audit = AuditEngine::new(&clock, SignerHandle::new(), StorageHandle::new(9));
        let mut lab = DistributedLab::from_parts(
            AlfarsLab::new(
                Box::new(clock),
                PersistenceStore::new(StorageHandle::new(9), "distributed-test".into()),
                audit,
            ),
            None,
        );
        lab.distributed_research = Some(coordinator);

        lab.begin_benchmark_blob_transfer(&authorization, &descriptor)
            .unwrap();
        assert_eq!(
            lab.distributed_research
                .as_ref()
                .unwrap()
                .benchmark_blob_transfers_inflight
                .len(),
            1
        );
        let error = lab
            .begin_benchmark_blob_transfer(&authorization, &descriptor)
            .unwrap_err();
        assert_code(error, DistributedResearchErrorCode::Conflict);
        let mut mismatched = descriptor.clone();
        mismatched.byte_len = mismatched.byte_len.checked_add(1).unwrap();
        let error = lab
            .finish_benchmark_blob_transfer(&authorization, &mismatched)
            .unwrap_err();
        assert_code(error, DistributedResearchErrorCode::Integrity);
        assert_eq!(
            lab.distributed_research
                .as_ref()
                .unwrap()
                .benchmark_blob_transfers_inflight
                .len(),
            1
        );
        lab.finish_benchmark_blob_transfer(&authorization, &descriptor)
            .unwrap();
        let coordinator = lab.distributed_research.as_ref().unwrap();
        assert!(coordinator.benchmark_blob_transfers_inflight.is_empty());
        assert_eq!(coordinator.benchmark_blob_transfers.len(), 1);
        let completed = coordinator.benchmark_blob_transfers[0].clone();
        assert_eq!(completed.task_id, authorization.task_id);
        assert_eq!(completed.worker_id, worker_id);
        assert_eq!(completed.sha256, descriptor.sha256);
        assert_eq!(completed.byte_len, descriptor.byte_len);
        assert!(completed.completed_tick_micros >= completed.started_tick_micros);

        let error = lab
            .finish_benchmark_blob_transfer(&authorization, &descriptor)
            .unwrap_err();
        assert_code(error, DistributedResearchErrorCode::Integrity);
        assert_eq!(
            lab.distributed_research
                .as_ref()
                .unwrap()
                .benchmark_blob_transfers,
            [completed]
        );
    }

    #[test]
    fn distributed_mining_storage_boundaries_exact() {
        let root = private_root();
        let mut declaration = launch(root.path(), root.path());
        assert_code(
            declaration.validate().unwrap_err(),
            DistributedResearchErrorCode::InvalidRequest,
        );
        let journal = private_root();
        let transfer = private_root();
        let mut declaration = launch(journal.path(), transfer.path());
        declaration.transfer_buffer_bytes = 4095;
        assert!(declaration.validate().is_err());
    }

    #[test]
    fn distributed_mining_worker_compatibility_and_ingress_caps_exact() {
        let journal = private_root();
        let transfer = private_root();
        let mut declaration = launch(journal.path(), transfer.path());
        declaration.validate().unwrap();
        let policy = ResearchWorkerCompatibilityPolicy::from_launch(&declaration).unwrap();
        let mut worker = ResearchWorkerDeclaration {
            format_version: FORMAT_VERSION,
            node_name: "linux-one".into(),
            build: ResearchWorkerBuild {
                code_git_hash: declaration.code_git_hash.clone(),
                cargo_lock_sha256: declaration.cargo_lock_sha256.clone(),
                rustc_semver: declaration.rustc_semver.clone(),
                feature_fingerprint: declaration.feature_fingerprint.clone(),
                binary_sha256: "e".repeat(64),
            },
            platform: ResearchWorkerPlatform {
                operating_system: ResearchWorkerOperatingSystem::Linux,
                architecture: ResearchWorkerArchitecture::X86_64,
                pointer_width: 64,
                compute: ResearchWorkerCompute::Cpu,
            },
            capabilities: vec![ResearchWorkerCapability::CpuMineDataCacheV1],
            max_concurrent_tasks: 1,
            max_task_allocation_bytes: 1024 * 1024,
        };
        assert!(policy.admits(&worker));
        worker.build.binary_sha256 = "f".repeat(64);
        assert!(!policy.admits(&worker));
        let mut caps = test_limits();
        caps.max_json_depth = MAX_JSON_DEPTH + 1;
        assert_code(
            caps.validate().unwrap_err(),
            DistributedResearchErrorCode::ResourceLimit,
        );
    }

    #[test]
    fn distributed_mining_launch_configs_exact() {
        let journal = private_root();
        let transfer = private_root();
        let mut declaration = launch(journal.path(), transfer.path());
        declaration
            .credential_roster
            .push(ResearchWorkerCredentialAdmission {
                node_name: "LINUX-TWO".into(),
                credential_sha256: "f".repeat(64),
            });
        declaration.validate().unwrap();
        assert_eq!(declaration.credential_roster[1].node_name, "linux-two");
        declaration.listen = "0.0.0.0:1".into();
        assert_code(
            declaration.validate().unwrap_err(),
            DistributedResearchErrorCode::InvalidRequest,
        );
    }

    #[test]
    fn distributed_mining_multifold_request_roster_exact() {
        let spec = wave_spec();
        assert_eq!(spec.discovery_requests.len(), spec.profile.folds.len());
        assert_eq!(spec.discovery_requests.len(), 2);
        for (request, fold) in spec.discovery_requests.iter().zip(&spec.profile.folds) {
            assert_eq!(request.train.start, fold.train.start.date());
            assert_eq!(request.train.end, fold.train.end.date());
            assert_eq!(request.validation.start, fold.validation.start.date());
            assert_eq!(request.validation.end, fold.validation.end.date());
            assert!(request.test.is_none());
        }
    }

    #[test]
    fn distributed_mining_wave_mixed_scope_rejected() {
        let profile = profile();
        let mut requests = discovery_requests(&profile);
        requests[1].universe.push(4);
        let error = MiningWaveSpec::new(
            "distributed-test".into(),
            profile,
            alfars_contracts::domain_ids::expr::FactorResearchScopeId::parse("9".repeat(64))
                .unwrap(),
            MiningDataSnapshotId::parse("a".repeat(64)).unwrap(),
            requests,
            test_limits(),
        )
        .unwrap_err();
        assert_code(error, DistributedResearchErrorCode::InvalidRequest);
    }

    #[test]
    fn distributed_mining_family_n_exact_across_workers() {
        let mut definitions = BTreeMap::new();
        insert_directed_definition(&mut definitions, "cs_rank(close)", &"f".repeat(64), "CN")
            .unwrap();
        insert_directed_definition(&mut definitions, "cs_rank(close)", &"e".repeat(64), "CN")
            .unwrap();
        let directed = expand_directed_definitions(definitions, 8).unwrap();
        assert_eq!(directed.len(), 2);
        assert!(
            directed
                .iter()
                .all(|candidate| candidate.source_owner_id == "e".repeat(64))
        );
        assert_ne!(directed[0].direction, directed[1].direction);
    }

    #[test]
    fn distributed_mining_similarity_does_not_reduce_n() {
        let mut definitions = BTreeMap::new();
        insert_directed_definition(&mut definitions, "cs_rank(close)", &"d".repeat(64), "CN")
            .unwrap();
        insert_directed_definition(&mut definitions, "cs_rank(open)", &"e".repeat(64), "CN")
            .unwrap();
        let directed = expand_directed_definitions(definitions, 8).unwrap();
        assert_eq!(directed.len(), 4);
        assert_eq!(
            directed
                .iter()
                .map(|candidate| candidate.definition_id.as_str())
                .collect::<BTreeSet<_>>()
                .len(),
            2
        );
    }

    #[test]
    fn distributed_mining_barriered_wave_atomic_publication() {
        let mut fixture = fixture();
        let spec = wave_spec();
        let wave = MiningWave {
            format_version: FORMAT_VERSION,
            id: MiningWaveId::parse("b".repeat(64)).unwrap(),
            spec_id: spec.spec_id.clone(),
            sequence: 1,
            state: MiningWaveState::Discovering,
            coordinator_generation: fixture
                .coordinator
                .as_ref()
                .unwrap()
                .journal
                .coordinator_generation,
            profile_fingerprint: spec.profile.deterministic_fingerprint.clone(),
            research_scope_id: spec.research_scope_id.clone(),
            data_snapshot_id: spec.data_snapshot_id.clone(),
            discovery_task_count: 2,
            discovery_completed_task_count: 1,
            directed_candidate_count: 0,
            terminal_error: None,
            warehouse_batch_id: None,
            created_at: Timestamp::from_micros(10),
            updated_at: Timestamp::from_micros(10),
        };
        let mut coordinator = fixture.coordinator.take().unwrap();
        coordinator.journal.specs.insert(spec.spec_id.clone(), spec);
        coordinator
            .journal
            .waves
            .insert(wave.id.clone(), wave.clone());
        coordinator.persist().unwrap();
        let before = serde_json::to_vec(&coordinator.journal).unwrap();
        let clock = FrozenClock::new(Timestamp::from_micros(20));
        let audit = AuditEngine::new(&clock, SignerHandle::new(), StorageHandle::new(10));
        let mut lab = DistributedLab::from_parts(
            AlfarsLab::new(
                Box::new(clock),
                PersistenceStore::new(StorageHandle::new(10), "distributed-test".into()),
                audit,
            ),
            None,
        );
        lab.distributed_research = Some(coordinator);
        let error = lab.close_mining_discovery(&wave.id).unwrap_err();
        assert_code(error, DistributedResearchErrorCode::Conflict);
        let after =
            serde_json::to_vec(&lab.distributed_research.as_ref().unwrap().journal).unwrap();
        assert_eq!(after, before);
    }

    #[test]
    fn distributed_mining_coordinator_offline_pauses_publication() {
        let mut fixture = fixture();
        let spec = wave_spec();
        let wave = MiningWave {
            format_version: FORMAT_VERSION,
            id: MiningWaveId::parse("c".repeat(64)).unwrap(),
            spec_id: spec.spec_id.clone(),
            sequence: 1,
            state: MiningWaveState::Draft,
            coordinator_generation: fixture
                .coordinator
                .as_ref()
                .unwrap()
                .journal
                .coordinator_generation,
            profile_fingerprint: spec.profile.deterministic_fingerprint.clone(),
            research_scope_id: spec.research_scope_id.clone(),
            data_snapshot_id: spec.data_snapshot_id.clone(),
            discovery_task_count: 2,
            discovery_completed_task_count: 0,
            directed_candidate_count: 0,
            terminal_error: None,
            warehouse_batch_id: None,
            created_at: Timestamp::from_micros(10),
            updated_at: Timestamp::from_micros(10),
        };
        let mut first = fixture.coordinator.take().unwrap();
        first.journal.specs.insert(spec.spec_id.clone(), spec);
        first.journal.waves.insert(wave.id.clone(), wave.clone());
        first.persist().unwrap();
        drop(first);
        assert!(matches!(
            fixture.warehouse.committed_view(),
            Err(PersistenceError::NotFound)
        ));
        let reopened = DistributedResearchCoordinator::open(
            &fixture.launch,
            Timestamp::from_micros(30),
            &fixture.warehouse,
        )
        .unwrap();
        assert_eq!(
            reopened.journal.waves.get(&wave.id).unwrap().state,
            MiningWaveState::Draft
        );
        assert!(matches!(
            fixture.warehouse.committed_view(),
            Err(PersistenceError::NotFound)
        ));
    }

    #[test]
    fn distributed_mining_data_snapshot_manifest_exact() {
        let evidence = authentic_execution();
        let manifest = alfars_data::legacy::research::MiningDataSnapshotManifest::decode_canonical(
            &evidence.manifest_bytes,
            evidence.lease.envelope.limits.max_manifest_bytes,
            evidence.lease.envelope.limits.max_task_allocation_bytes,
        )
        .unwrap();
        assert_eq!(manifest.id, evidence.lease.envelope.data_snapshot_id);
        assert_eq!(manifest.generation, 1);
        assert_eq!(manifest.market, "CN");
        assert_eq!(manifest.frequency, alfars_core::time::Frequency::D1);
        assert_eq!(manifest.date_images.len(), 3);
        assert_eq!(manifest.members.len(), evidence.member_count);
        assert!(
            manifest
                .members
                .iter()
                .all(|member| !member.relative_name.starts_with('/')
                    && !member.relative_name.contains("..")
                    && member.byte_len > 0
                    && valid_sha256(&member.sha256))
        );
        let canonical = manifest.canonical_bytes().unwrap();
        assert_eq!(canonical, evidence.manifest_bytes);
        let text = std::str::from_utf8(&canonical).unwrap();
        assert!(!text.contains("ALFARS_TEST_TUSHARE_ROOT"));
        assert!(!text.contains("/home/"));
    }

    #[test]
    fn distributed_mining_cache_member_admission_exact() {
        let evidence = authentic_execution();
        let root = private_root();
        let cache = ResearchTransferStore::open(&ResearchTransferStoreConfig {
            root: root.path().to_path_buf(),
            max_blob_bytes: 1024 * 1024 * 1024,
            max_total_bytes: 2 * 1024 * 1024 * 1024,
            max_blob_count: evidence.member_count + 2,
            buffer_bytes: 64 * 1024,
            max_task_allocation_bytes: 1024 * 1024 * 1024,
        })
        .unwrap();
        cache
            .admit(
                &evidence.lease.envelope.data_manifest,
                &mut Cursor::new(&evidence.manifest_bytes),
            )
            .unwrap();
        cache
            .admit(
                &evidence.lease.envelope.payload,
                &mut Cursor::new(&evidence.payload_bytes),
            )
            .unwrap();
        let error = match execute_cached_research_task(&evidence.lease, &cache, None) {
            Ok(_) => panic!("missing snapshot members were accepted"),
            Err(error) => error,
        };
        assert_code(error, DistributedResearchErrorCode::Integrity);

        let mut foreign_manifest = evidence.lease.clone();
        foreign_manifest.envelope.data_manifest.sha256 = "f".repeat(64);
        let error = match execute_cached_research_task(&foreign_manifest, &evidence.cache, None) {
            Ok(_) => panic!("foreign manifest digest was accepted"),
            Err(error) => error,
        };
        assert!(
            matches!(
                &error,
                LabError::DistributedResearch {
                    code: DistributedResearchErrorCode::NotFound
                        | DistributedResearchErrorCode::Integrity,
                    ..
                }
            ),
            "unexpected foreign-manifest error: {error:?}"
        );
    }

    #[test]
    fn distributed_mining_stage_visibility_fail_closed() {
        let evidence = authentic_execution();
        let manifest = alfars_data::legacy::research::MiningDataSnapshotManifest::decode_canonical(
            &evidence.manifest_bytes,
            evidence.lease.envelope.limits.max_manifest_bytes,
            evidence.lease.envelope.limits.max_task_allocation_bytes,
        )
        .unwrap();
        let holdout = manifest
            .date_images
            .iter()
            .find(|image| {
                image.role == alfars_data::legacy::research::MiningDateImageRole::FinalHoldout
            })
            .unwrap()
            .clone();
        let mut leaked = evidence.lease.clone();
        leaked.envelope.permitted_date_images.push(holdout);
        let error = match execute_cached_research_task(&leaked, &evidence.cache, None) {
            Ok(_) => panic!("final holdout was exposed to the discovery worker"),
            Err(error) => error,
        };
        assert_code(error, DistributedResearchErrorCode::InvalidResult);
    }

    #[test]
    fn distributed_mining_two_node_serial_parity_real_data() {
        let evidence = authentic_execution();
        let mut other_node = evidence.lease.clone();
        other_node.worker_session_id = ResearchWorkerSessionId::parse("e".repeat(64)).unwrap();
        other_node.fencing_epoch = 19;
        other_node.coordinator_generation = 7;
        let execution = execute_cached_research_task(&other_node, &evidence.cache, None).unwrap();
        assert_eq!(execution.result_bytes, evidence.result_bytes);
        assert_eq!(execution.result, evidence.result);
    }

    #[test]
    fn distributed_mining_single_task_per_fold_serial_exact() {
        let spec = wave_spec();
        assert_eq!(spec.discovery_requests.len(), spec.profile.folds.len());
        assert_eq!(spec.discovery_requests.len(), 2);
        let total_budget = spec
            .discovery_requests
            .iter()
            .try_fold(0u64, |total, request| total.checked_add(request.budget))
            .unwrap();
        assert_eq!(total_budget, 40);
        assert!(spec.discovery_requests.iter().all(|request| {
            request.test.is_none()
                && request.budget == 20
                && request.source == MineRunSourceDecl::Gp
        }));
    }

    #[test]
    fn distributed_mining_worker_has_no_admission_capability() {
        assert!(serde_json::from_str::<ResearchWorkerCapability>("\"factor_admission\"").is_err());
        assert!(serde_json::from_str::<ResearchSemanticOwnerKind>("\"factor_batch\"").is_err());
        let evidence = authentic_execution();
        assert_eq!(
            evidence.result.semantic_owner_kind,
            ResearchSemanticOwnerKind::MineRun
        );
    }

    #[test]
    fn distributed_mining_worker_drain_resume_bitwise() {
        let events = audit_path();
        let research = crate::coordination_audit::replay_research_coordination(&events).unwrap();
        assert!(research.iter().any(|event| {
            event.kind
                == crate::coordination_audit::ResearchCoordinationAuditKind::CheckpointCommitted
        }));
        assert!(research.iter().any(|event| {
            event.kind == crate::coordination_audit::ResearchCoordinationAuditKind::WorkerDraining
        }));
        let reassigned = research
            .iter()
            .find(|event| {
                event.kind
                    == crate::coordination_audit::ResearchCoordinationAuditKind::LeaseReassigned
            })
            .unwrap();
        assert_eq!(reassigned.fencing_epoch, Some(2));
        assert!(research.iter().any(|event| {
            event.kind == crate::coordination_audit::ResearchCoordinationAuditKind::WorkerOffline
        }));
        assert!(research.iter().any(|event| {
            event.kind == crate::coordination_audit::ResearchCoordinationAuditKind::LeaseRenewed
                && event.task_id == reassigned.task_id
                && event.fencing_epoch == reassigned.fencing_epoch
        }));
    }

    #[test]
    fn distributed_mining_audit_transition_complete() {
        let events = audit_path();
        let replay = crate::coordination_audit::replay_research_coordination(&events).unwrap();
        let kinds = replay
            .iter()
            .map(|event| event.kind)
            .collect::<BTreeSet<_>>();
        for expected in [
            crate::coordination_audit::ResearchCoordinationAuditKind::AuthorityOpened,
            crate::coordination_audit::ResearchCoordinationAuditKind::CheckpointCommitted,
            crate::coordination_audit::ResearchCoordinationAuditKind::WorkerDraining,
            crate::coordination_audit::ResearchCoordinationAuditKind::WorkerOffline,
            crate::coordination_audit::ResearchCoordinationAuditKind::WorkerRegistered,
            crate::coordination_audit::ResearchCoordinationAuditKind::LeaseGranted,
            crate::coordination_audit::ResearchCoordinationAuditKind::LeaseReassigned,
            crate::coordination_audit::ResearchCoordinationAuditKind::LeaseRenewed,
        ] {
            assert!(
                kinds.contains(&expected),
                "missing audit kind: {expected:?}"
            );
        }
        assert!(replay.iter().all(|event| {
            event.format_version == FORMAT_VERSION
                && event.coordinator_generation > 0
                && event.owner_ids.windows(2).all(|pair| pair[0] < pair[1])
        }));
    }

    #[test]
    fn distributed_mining_audit_replay_exact() {
        let events = audit_path();
        let replay = crate::coordination_audit::replay_research_coordination(&events).unwrap();
        assert_eq!(replay.len(), events.len());

        let mut missing = events.clone();
        missing.remove(1);
        assert!(crate::coordination_audit::replay_research_coordination(&missing).is_err());

        let mut duplicated = events.clone();
        duplicated.insert(1, events[0].clone());
        assert!(crate::coordination_audit::replay_research_coordination(&duplicated).is_err());

        let mut reordered = events.clone();
        reordered.swap(1, 2);
        assert!(crate::coordination_audit::replay_research_coordination(&reordered).is_err());

        let mut conflicting = events.clone();
        let last = conflicting.last().unwrap().clone();
        conflicting.push(last);
        assert!(crate::coordination_audit::replay_research_coordination(&conflicting).is_err());
    }

    #[test]
    fn distributed_mining_wave_freeze_before_holdout_exact() {
        let mut fixture = fixture();
        let spec = wave_spec();
        let mut definitions = BTreeMap::new();
        insert_directed_definition(&mut definitions, "cs_rank(close)", &"d".repeat(64), "CN")
            .unwrap();
        let directed = expand_directed_definitions(definitions, 8).unwrap();
        let wave = MiningWave {
            format_version: FORMAT_VERSION,
            id: MiningWaveId::parse("d".repeat(64)).unwrap(),
            spec_id: spec.spec_id.clone(),
            sequence: 1,
            state: MiningWaveState::DiscoveryClosed,
            coordinator_generation: fixture
                .coordinator
                .as_ref()
                .unwrap()
                .journal
                .coordinator_generation,
            profile_fingerprint: spec.profile.deterministic_fingerprint.clone(),
            research_scope_id: spec.research_scope_id.clone(),
            data_snapshot_id: spec.data_snapshot_id.clone(),
            discovery_task_count: spec.discovery_requests.len(),
            discovery_completed_task_count: spec.discovery_requests.len(),
            directed_candidate_count: directed.len(),
            terminal_error: None,
            warehouse_batch_id: None,
            created_at: Timestamp::from_micros(10),
            updated_at: Timestamp::from_micros(10),
        };
        let mut coordinator = fixture.coordinator.take().unwrap();
        coordinator.journal.specs.insert(spec.spec_id.clone(), spec);
        coordinator
            .journal
            .directed_candidates
            .insert(wave.id.clone(), directed.clone());
        coordinator
            .journal
            .waves
            .insert(wave.id.clone(), wave.clone());
        coordinator.persist().unwrap();
        let clock = FrozenClock::new(Timestamp::from_micros(20));
        let audit = AuditEngine::new(&clock, SignerHandle::new(), StorageHandle::new(12));
        let mut lab = DistributedLab::from_parts(
            AlfarsLab::new(
                Box::new(clock),
                PersistenceStore::new(StorageHandle::new(12), "distributed-test".into()),
                audit,
            ),
            None,
        );
        lab.distributed_research = Some(coordinator);
        assert_eq!(lab.close_mining_discovery(&wave.id).unwrap(), wave);
        assert_eq!(
            lab.distributed_research
                .as_ref()
                .unwrap()
                .journal
                .directed_candidates
                .get(&wave.id),
            Some(&directed)
        );
    }

    #[test]
    fn distributed_mining_result_replay_lost_ack_nondeterminism_exact() {
        let evidence = authentic_execution();
        let mut fixture = fixture();
        let mut coordinator = fixture.coordinator.take().unwrap();
        let lease = ResearchTaskLease {
            coordinator_generation: coordinator.journal.coordinator_generation,
            ..evidence.lease.clone()
        };
        coordinator
            .transfer_store
            .admit(
                &lease.envelope.payload,
                &mut Cursor::new(&evidence.payload_bytes),
            )
            .unwrap();
        coordinator
            .transfer_store
            .admit(
                &evidence.result.payload,
                &mut Cursor::new(&evidence.result_bytes),
            )
            .unwrap();
        let worker_id = ResearchWorkerId::parse("d".repeat(64)).unwrap();
        let benchmark_worker_id = worker_id.clone();
        coordinator.journal.sessions.insert(
            worker_id.clone(),
            ResearchWorkerSession {
                format_version: FORMAT_VERSION,
                worker_id,
                node_name: "linux-one".into(),
                session_id: lease.worker_session_id.clone(),
                coordinator_generation: coordinator.journal.coordinator_generation,
                state: ResearchWorkerState::Active,
                build: ResearchWorkerBuild {
                    code_git_hash: "a".repeat(40),
                    cargo_lock_sha256: "b".repeat(64),
                    rustc_semver: "rustc 1.97.0".into(),
                    feature_fingerprint: "d".repeat(64),
                    binary_sha256: "e".repeat(64),
                },
                platform: ResearchWorkerPlatform {
                    operating_system: ResearchWorkerOperatingSystem::Linux,
                    architecture: ResearchWorkerArchitecture::X86_64,
                    pointer_width: 64,
                    compute: ResearchWorkerCompute::Cpu,
                },
                capabilities: vec![ResearchWorkerCapability::CpuMineDataCacheV1],
                registered_at: Timestamp::from_micros(10),
            },
        );
        coordinator
            .journal
            .task_envelopes
            .insert(lease.envelope.task_id.clone(), lease.envelope.clone());
        coordinator.journal.tasks.insert(
            lease.envelope.task_id.clone(),
            ResearchTaskStatus {
                format_version: FORMAT_VERSION,
                task_id: lease.envelope.task_id.clone(),
                state: ResearchTaskState::Leased,
                worker_session_id: Some(lease.worker_session_id.clone()),
                fencing_epoch: lease.fencing_epoch,
                checkpoint: None,
                result: None,
                terminal_error: None,
            },
        );
        coordinator.journal.waves.insert(
            lease.envelope.wave_id.clone(),
            MiningWave {
                format_version: FORMAT_VERSION,
                id: lease.envelope.wave_id.clone(),
                spec_id: MiningWaveSpecId::parse("e".repeat(64)).unwrap(),
                sequence: 1,
                state: MiningWaveState::Discovering,
                coordinator_generation: coordinator.journal.coordinator_generation,
                profile_fingerprint: "f".repeat(64),
                research_scope_id:
                    alfars_contracts::domain_ids::expr::FactorResearchScopeId::parse("9".repeat(64))
                        .unwrap(),
                data_snapshot_id: lease.envelope.data_snapshot_id.clone(),
                discovery_task_count: 1,
                discovery_completed_task_count: 0,
                directed_candidate_count: 0,
                terminal_error: None,
                warehouse_batch_id: None,
                created_at: Timestamp::from_micros(10),
                updated_at: Timestamp::from_micros(10),
            },
        );
        coordinator
            .monotonic_deadlines
            .insert(lease.envelope.task_id.clone(), u64::MAX);
        coordinator.benchmark_leasing_paused = false;
        coordinator
            .benchmark_task_assignments
            .insert(lease.envelope.task_id.clone(), benchmark_worker_id.clone());
        coordinator
            .benchmark_active_waves
            .insert(lease.envelope.wave_id.clone());
        let mut protocol_ordinal = 1_u64;
        while coordinator.benchmark_task_assignments.len() < 32 {
            let task_id = ResearchTaskId::parse(format!("{protocol_ordinal:064x}")).unwrap();
            let wave_id = MiningWaveId::parse(format!("{:064x}", protocol_ordinal + 64)).unwrap();
            protocol_ordinal += 1;
            if task_id == lease.envelope.task_id || wave_id == lease.envelope.wave_id {
                continue;
            }
            coordinator.journal.tasks.insert(
                task_id.clone(),
                ResearchTaskStatus {
                    format_version: FORMAT_VERSION,
                    task_id: task_id.clone(),
                    state: ResearchTaskState::ResultCommitted,
                    worker_session_id: Some(lease.worker_session_id.clone()),
                    fencing_epoch: 1,
                    checkpoint: None,
                    result: None,
                    terminal_error: None,
                },
            );
            coordinator
                .benchmark_task_assignments
                .insert(task_id, benchmark_worker_id.clone());
            coordinator.benchmark_active_waves.insert(wave_id);
        }
        assert_eq!(coordinator.benchmark_active_waves.len(), 32);
        let clock = FrozenClock::new(Timestamp::from_micros(20));
        let audit = AuditEngine::new(&clock, SignerHandle::new(), StorageHandle::new(11));
        let mut lab = DistributedLab::from_parts(
            AlfarsLab::new(
                Box::new(clock),
                PersistenceStore::new(StorageHandle::new(11), "distributed-test".into()),
                audit,
            ),
            None,
        );
        lab.distributed_research = Some(coordinator);
        let first = lab.commit_research_task(&lease, &evidence.result).unwrap();
        let final_tick_before_replay = lab
            .distributed_research
            .as_ref()
            .unwrap()
            .benchmark_final_receipt_tick_micros
            .expect("final durable benchmark result stores its exact monotonic tick");
        let replay = lab.commit_research_task(&lease, &evidence.result).unwrap();
        assert_eq!(replay, first);
        assert_eq!(
            lab.pause_completed_performance_mining_batch().unwrap(),
            final_tick_before_replay,
            "lost-ack replay returns the stored final transition tick without resampling"
        );
        let committed_before_stale =
            serde_json::to_vec(&lab.distributed_research.as_ref().unwrap().journal).unwrap();
        let mut stale_session = lease.clone();
        stale_session.worker_session_id = ResearchWorkerSessionId::parse("a".repeat(64)).unwrap();
        let error = lab
            .commit_research_task(&stale_session, &evidence.result)
            .unwrap_err();
        assert_code(error, DistributedResearchErrorCode::StaleSession);
        assert_eq!(
            serde_json::to_vec(&lab.distributed_research.as_ref().unwrap().journal).unwrap(),
            committed_before_stale
        );
        let mut stale_fence = lease.clone();
        stale_fence.fencing_epoch = stale_fence.fencing_epoch.checked_add(1).unwrap();
        let error = lab
            .commit_research_task(&stale_fence, &evidence.result)
            .unwrap_err();
        assert_code(error, DistributedResearchErrorCode::StaleFence);
        assert_eq!(
            serde_json::to_vec(&lab.distributed_research.as_ref().unwrap().journal).unwrap(),
            committed_before_stale
        );
        let mut conflicting = evidence.result.clone();
        conflicting.semantic_owner_id = "f".repeat(64);
        let error = lab.commit_research_task(&lease, &conflicting).unwrap_err();
        assert_code(error, DistributedResearchErrorCode::NondeterministicResult);
        assert_eq!(
            lab.distributed_research
                .as_ref()
                .unwrap()
                .journal
                .tasks
                .get(&lease.envelope.task_id)
                .unwrap()
                .state,
            ResearchTaskState::Nondeterministic
        );
    }

    #[test]
    fn distributed_mining_semantic_owner_ignores_operational_ids_real_data() {
        let evidence = authentic_execution();
        let semantic_payload =
            alfars_mine::DistributedMineDiscoveryPayload::decode_canonical(&evidence.payload_bytes)
                .unwrap();
        let semantic_record =
            alfars_mine::MineRunRecord::decode_canonical(&evidence.result_bytes).unwrap();
        let mut nested_operational = semantic_record.clone();
        nested_operational.provenance.task_id = evidence.lease.envelope.task_id.to_string();
        nested_operational = nested_operational.seal().unwrap();
        assert!(
            alfars_mine::validate_distributed_mine_result(&semantic_payload, &nested_operational)
                .is_err()
        );
        let mut foreign_perturbation = semantic_record.clone();
        foreign_perturbation.perturbation.robustness_threshold = Some(0.5);
        foreign_perturbation = foreign_perturbation.seal().unwrap();
        assert!(
            alfars_mine::validate_distributed_mine_result(&semantic_payload, &foreign_perturbation)
                .is_err()
        );
        let mut foreign_timestamp = semantic_record.clone();
        foreign_timestamp.provenance.at =
            Timestamp::from_micros(foreign_timestamp.cutoff_micros.checked_add(1).unwrap());
        foreign_timestamp = foreign_timestamp.seal().unwrap();
        assert!(
            alfars_mine::validate_distributed_mine_result(&semantic_payload, &foreign_timestamp)
                .is_err()
        );
        if !semantic_record.candidates.is_empty() {
            let mut foreign_request = semantic_record.clone();
            foreign_request.candidates[0].provenance.request_id = format!(
                "gp-{}-{}-0",
                evidence.lease.envelope.task_id, foreign_request.candidates[0].generation
            );
            foreign_request.provenance.entries = foreign_request
                .candidates
                .iter()
                .map(|candidate| candidate.provenance.clone())
                .collect();
            foreign_request = foreign_request.seal().unwrap();
            assert!(
                alfars_mine::validate_distributed_mine_result(&semantic_payload, &foreign_request)
                    .is_err()
            );
        }
        let mut first = evidence.lease.clone();
        first.envelope.task_id = ResearchTaskId::parse("1".repeat(64)).unwrap();
        first.envelope.wave_id = MiningWaveId::parse("2".repeat(64)).unwrap();
        first.envelope.fingerprint = String::new();
        first.envelope.fingerprint =
            hash_canonical(b"alfars.research-task-envelope\0", &first.envelope).unwrap();

        let mut second = first.clone();
        second.envelope.task_id = ResearchTaskId::parse("3".repeat(64)).unwrap();
        second.envelope.wave_id = MiningWaveId::parse("4".repeat(64)).unwrap();
        second.envelope.fingerprint = String::new();
        second.envelope.fingerprint =
            hash_canonical(b"alfars.research-task-envelope\0", &second.envelope).unwrap();

        let first_execution = execute_cached_research_task(&first, &evidence.cache, None).unwrap();
        let second_execution =
            execute_cached_research_task(&second, &evidence.cache, None).unwrap();
        assert_ne!(first.envelope.task_id, second.envelope.task_id);
        assert_ne!(first.envelope.wave_id, second.envelope.wave_id);
        assert_ne!(first.envelope.fingerprint, second.envelope.fingerprint);
        assert_eq!(
            first_execution.checkpoint_bytes,
            second_execution.checkpoint_bytes
        );
        assert_eq!(
            first_execution.checkpoint.payload,
            second_execution.checkpoint.payload
        );
        assert_ne!(
            first_execution.checkpoint.task_id,
            second_execution.checkpoint.task_id
        );
        assert_ne!(
            first_execution.checkpoint.task_fingerprint,
            second_execution.checkpoint.task_fingerprint
        );
        assert_eq!(first_execution.result_bytes, second_execution.result_bytes);
        assert_eq!(
            first_execution.result.semantic_owner_id,
            second_execution.result.semantic_owner_id
        );
        assert_eq!(
            first_execution.result.semantic_owner_sha256,
            second_execution.result.semantic_owner_sha256
        );
        assert_ne!(
            first_execution.result.task_id,
            second_execution.result.task_id
        );

        let mut fixture = fixture();
        let mut coordinator = fixture.coordinator.take().unwrap();
        for (descriptor, bytes) in [
            (&first.envelope.payload, evidence.payload_bytes.as_slice()),
            (
                &first_execution.result.payload,
                first_execution.result_bytes.as_slice(),
            ),
        ] {
            coordinator
                .transfer_store
                .admit(descriptor, &mut Cursor::new(bytes))
                .unwrap();
        }
        let declaration = worker_declaration();
        let worker_id = ResearchWorkerId::parse("5".repeat(64)).unwrap();
        coordinator.journal.sessions.insert(
            worker_id.clone(),
            ResearchWorkerSession {
                format_version: FORMAT_VERSION,
                worker_id,
                node_name: "linux-one".into(),
                session_id: first.worker_session_id.clone(),
                coordinator_generation: coordinator.journal.coordinator_generation,
                state: ResearchWorkerState::Active,
                build: declaration.build,
                platform: declaration.platform,
                capabilities: declaration.capabilities,
                registered_at: Timestamp::from_micros(10),
            },
        );
        for (sequence, lease) in [(1, &first), (2, &second)] {
            coordinator
                .journal
                .task_envelopes
                .insert(lease.envelope.task_id.clone(), lease.envelope.clone());
            coordinator.journal.tasks.insert(
                lease.envelope.task_id.clone(),
                ResearchTaskStatus {
                    format_version: FORMAT_VERSION,
                    task_id: lease.envelope.task_id.clone(),
                    state: ResearchTaskState::Leased,
                    worker_session_id: Some(lease.worker_session_id.clone()),
                    fencing_epoch: lease.fencing_epoch,
                    checkpoint: None,
                    result: None,
                    terminal_error: None,
                },
            );
            coordinator.journal.waves.insert(
                lease.envelope.wave_id.clone(),
                MiningWave {
                    format_version: FORMAT_VERSION,
                    id: lease.envelope.wave_id.clone(),
                    spec_id: MiningWaveSpecId::parse("6".repeat(64)).unwrap(),
                    sequence,
                    state: MiningWaveState::Discovering,
                    coordinator_generation: coordinator.journal.coordinator_generation,
                    profile_fingerprint: "7".repeat(64),
                    research_scope_id:
                        alfars_contracts::domain_ids::expr::FactorResearchScopeId::parse(
                            "8".repeat(64),
                        )
                        .unwrap(),
                    data_snapshot_id: lease.envelope.data_snapshot_id.clone(),
                    discovery_task_count: 1,
                    discovery_completed_task_count: 0,
                    directed_candidate_count: 0,
                    terminal_error: None,
                    warehouse_batch_id: None,
                    created_at: Timestamp::from_micros(10),
                    updated_at: Timestamp::from_micros(10),
                },
            );
            coordinator
                .monotonic_deadlines
                .insert(lease.envelope.task_id.clone(), u64::MAX);
        }
        let clock = FrozenClock::new(Timestamp::from_micros(20));
        let audit = AuditEngine::new(&clock, SignerHandle::new(), StorageHandle::new(14));
        let mut lab = DistributedLab::from_parts(
            AlfarsLab::new(
                Box::new(clock),
                PersistenceStore::new(StorageHandle::new(14), "distributed-test".into()),
                audit,
            ),
            None,
        );
        lab.distributed_research = Some(coordinator);
        let first_receipt = lab
            .commit_research_task(&first, &first_execution.result)
            .unwrap();
        let second_receipt = lab
            .commit_research_task(&second, &second_execution.result)
            .unwrap();
        assert_ne!(first_receipt.task_id, second_receipt.task_id);
        assert_ne!(first_receipt.receipt_id, second_receipt.receipt_id);
        assert_eq!(
            first_receipt.semantic_owner_id,
            second_receipt.semantic_owner_id
        );
        assert_eq!(
            first_receipt.semantic_owner_sha256,
            second_receipt.semantic_owner_sha256
        );
    }

    #[test]
    fn distributed_mining_performance_abandon_atomic_replay_exact() {
        let mut fixture = fixture();
        let mut coordinator = fixture.coordinator.take().unwrap();
        let mut one_fold_profile = profile();
        one_fold_profile.folds.truncate(1);
        one_fold_profile.deterministic_fingerprint.clear();
        let bytes = serde_json::to_vec(&one_fold_profile).unwrap();
        let mut digest = Sha256::new();
        digest.update(b"alfars.factor-research-profile\0");
        digest.update((bytes.len() as u64).to_be_bytes());
        digest.update(bytes);
        one_fold_profile.deterministic_fingerprint = format!("{:x}", digest.finalize());
        one_fold_profile.validate().unwrap();

        let request = discovery_requests(&one_fold_profile)
            .into_iter()
            .next()
            .unwrap();
        let mut wave_ids = Vec::new();
        wave_ids.try_reserve_exact(32).unwrap();
        for ordinal in 0u64..32 {
            let spec = MiningWaveSpec::new(
                format!("golden-4-batch/{ordinal:02}"),
                one_fold_profile.clone(),
                alfars_contracts::domain_ids::expr::FactorResearchScopeId::parse("9".repeat(64))
                    .unwrap(),
                MiningDataSnapshotId::parse("a".repeat(64)).unwrap(),
                vec![request.clone()],
                test_limits(),
            )
            .unwrap();
            let wave_id = MiningWaveId::parse(format!("{:064x}", ordinal + 1)).unwrap();
            let task_id = ResearchTaskId::parse(format!("{:064x}", ordinal + 101)).unwrap();
            let receipt_id =
                ResearchTaskReceiptId::parse(format!("{:064x}", ordinal + 201)).unwrap();
            let result_owner = format!("{:064x}", ordinal + 301);
            let payload = descriptor(
                u8::try_from(ordinal + 1).unwrap(),
                ResearchTransferMediaType::MineDiscoveryResult,
            );
            let envelope = ResearchTaskEnvelope {
                format_version: FORMAT_VERSION,
                task_id: task_id.clone(),
                wave_id: wave_id.clone(),
                kind: ResearchTaskKind::DiscoveryFold,
                ordinal: 0,
                data_snapshot_id: spec.data_snapshot_id.clone(),
                data_manifest: descriptor(0x66, ResearchTransferMediaType::DataSnapshotManifest),
                permitted_date_images: Vec::new(),
                input_owners: Vec::new(),
                payload: descriptor(0x77, ResearchTransferMediaType::MineDiscoveryPayload),
                required_capability: ResearchWorkerCapability::CpuMineDataCacheV1,
                deterministic_seed: 17,
                limits: spec.limits.clone(),
                fingerprint: format!("{:064x}", ordinal + 401),
            };
            let receipt = ResearchTaskReceipt {
                format_version: FORMAT_VERSION,
                receipt_id,
                task_id: task_id.clone(),
                worker_session_id: ResearchWorkerSessionId::parse("c".repeat(64)).unwrap(),
                fencing_epoch: 1,
                semantic_owner_id: result_owner.clone(),
                semantic_owner_sha256: payload.sha256.clone(),
                committed_at: Timestamp::from_micros(10),
            };
            coordinator
                .journal
                .specs
                .insert(spec.spec_id.clone(), spec.clone());
            coordinator.journal.waves.insert(
                wave_id.clone(),
                MiningWave {
                    format_version: FORMAT_VERSION,
                    id: wave_id.clone(),
                    spec_id: spec.spec_id,
                    sequence: ordinal + 1,
                    state: MiningWaveState::Discovering,
                    coordinator_generation: coordinator.journal.coordinator_generation,
                    profile_fingerprint: one_fold_profile.deterministic_fingerprint.clone(),
                    research_scope_id: spec.research_scope_id,
                    data_snapshot_id: spec.data_snapshot_id,
                    discovery_task_count: 1,
                    discovery_completed_task_count: 1,
                    directed_candidate_count: 0,
                    terminal_error: None,
                    warehouse_batch_id: None,
                    created_at: Timestamp::from_micros(10),
                    updated_at: Timestamp::from_micros(10),
                },
            );
            coordinator
                .journal
                .task_envelopes
                .insert(task_id.clone(), envelope.clone());
            coordinator.journal.tasks.insert(
                task_id.clone(),
                ResearchTaskStatus {
                    format_version: FORMAT_VERSION,
                    task_id: task_id.clone(),
                    state: ResearchTaskState::ResultCommitted,
                    worker_session_id: Some(
                        ResearchWorkerSessionId::parse("c".repeat(64)).unwrap(),
                    ),
                    fencing_epoch: 1,
                    checkpoint: None,
                    result: Some(receipt),
                    terminal_error: None,
                },
            );
            coordinator.journal.task_results.insert(
                task_id.clone(),
                ResearchTaskResult {
                    format_version: FORMAT_VERSION,
                    task_id,
                    task_fingerprint: envelope.fingerprint,
                    semantic_owner_kind: ResearchSemanticOwnerKind::MineRun,
                    semantic_owner_id: result_owner,
                    semantic_owner_sha256: payload.sha256.clone(),
                    payload,
                },
            );
            wave_ids.push(wave_id);
        }
        coordinator.journal.next_wave_sequence = 33;
        coordinator.persist().unwrap();
        let clock = FrozenClock::new(Timestamp::from_micros(20));
        let audit = AuditEngine::new(&clock, SignerHandle::new(), StorageHandle::new(20));
        let mut lab = DistributedLab::from_parts(
            AlfarsLab::new(
                Box::new(clock),
                PersistenceStore::new(StorageHandle::new(20), "distributed-test".into()),
                audit,
            ),
            None,
        );
        lab.distributed_research = Some(coordinator);

        let before = lab
            .distributed_research
            .as_ref()
            .unwrap()
            .journal
            .waves
            .clone();
        let mut invalid = wave_ids.clone();
        invalid.swap(0, 1);
        assert_code(
            lab.abandon_mining_wave_for_performance(&invalid)
                .unwrap_err(),
            DistributedResearchErrorCode::InvalidRequest,
        );
        assert_eq!(
            lab.distributed_research.as_ref().unwrap().journal.waves,
            before
        );

        let abandoned = lab.abandon_mining_wave_for_performance(&wave_ids).unwrap();
        assert_eq!(abandoned.len(), 32);
        assert!(abandoned.iter().all(|wave| {
            wave.state == MiningWaveState::Aborted
                && wave.terminal_error.is_none()
                && wave.warehouse_batch_id.is_none()
        }));
        let replay = lab.abandon_mining_wave_for_performance(&wave_ids).unwrap();
        assert_eq!(replay, abandoned);
        let journal = &lab.distributed_research.as_ref().unwrap().journal;
        assert_eq!(journal.performance_abandons.len(), 1);
        assert!(journal.admissions.is_empty());
        assert!(journal.directed_candidates.is_empty());
        assert!(journal.tasks.values().all(|status| {
            status.state == ResearchTaskState::ResultCommitted && status.result.is_some()
        }));
    }

    #[test]
    fn distributed_mining_linux_role_switch_to_strat() {
        let mut fixture = fixture();
        let authority = fixture.coordinator.take().unwrap();
        let binding = authority.authority.binding().clone();
        drop(authority);
        let journal = ResearchLocalPersistenceStore::open(
            &fixture.launch.journal_config(),
            fixture.launch.journal_schema.clone(),
        )
        .unwrap();
        let transfer = ResearchTransferStore::open(&fixture.launch.transfer_config()).unwrap();
        let reopened = FactorWarehouseCoordinatorAuthority::open(
            &fixture.warehouse,
            &binding,
            &journal,
            &transfer,
        )
        .unwrap();
        drop(reopened);
        let family =
            alfars_warehouse::WarehouseForeignId::parse("f".repeat(64)).expect("valid family id"); // policy: allow-expect
        fixture
            .warehouse
            .claim_namespace(
                &family,
                &alfars_warehouse::ArtifactWriteContext {
                    attempted_at_micros: 1,
                    code_git_hash: "role-switch".into(),
                },
            )
            .unwrap();
    }

    #[test]
    fn distributed_mining_retained_factor_warehouse_admission_exact() {
        let evidence = authentic_execution();
        let mine_record = alfars_mine::MineRunRecord::decode_canonical(&evidence.result_bytes)
            .expect("authentic distributed Mine owner");
        let (canonical_expression, score) = mine_record
            .recommendations
            .first()
            .expect("authentic distributed Mine must recommend one retained expression");
        let expression = mine_record
            .candidates
            .iter()
            .filter(|candidate| {
                candidate.canonical_expression == *canonical_expression
                    && candidate.validation.signed_score() == Some(*score)
            })
            .map(|candidate| candidate.expression.clone())
            .min()
            .expect("authentic distributed Mine must recommend one retained expression");

        let mut fixture = alfars_lab::real_opt_fixture::real_opt_fixture();
        let warehouse = fixture
            .lab
            .factor_warehouse_store()
            .expect("accepted real FactorWarehouse")
            .clone();
        let journal_root = private_root();
        let transfer_root = private_root();
        let mut declaration = launch(journal_root.path(), transfer_root.path());
        declaration.journal_max_record_bytes = 4 * 1024 * 1024 * 1024;
        declaration.journal_max_records = 20_000;
        declaration.journal_max_state_bytes = 64 * 1024 * 1024 * 1024;
        declaration.journal_max_task_allocation_bytes = 4 * 1024 * 1024 * 1024;
        declaration.transfer_max_blob_bytes = 2 * 1024 * 1024 * 1024;
        declaration.transfer_max_total_bytes = 64 * 1024 * 1024 * 1024;
        declaration.transfer_max_blob_count = 20_000;
        declaration.transfer_buffer_bytes = 64 * 1024;
        declaration.transfer_max_task_allocation_bytes = 2 * 1024 * 1024 * 1024;
        declaration.validate().unwrap();
        let mut coordinator = DistributedResearchCoordinator::open(
            &declaration,
            Timestamp::from_civil_utc(2026, 8, 27, 23, 59, 59, 999_999).unwrap(),
            &warehouse,
        )
        .unwrap();
        fixture
            .lab
            .set_scheduler_checkpoint_store(Some(coordinator.journal_store.clone()));
        fixture
            .lab
            .universe_define("hs300_rust_opt", "hs300", Vec::new(), None)
            .expect("persist the accepted real universe in the coordinator journal");

        let profile = fixture.lab.factor_research_profile().unwrap();
        let limits = DistributedTaskLimits::new(
            20_000,
            64 * 1024 * 1024,
            64 * 1024 * 1024 * 1024,
            profile.folds.len(),
            2,
            4,
            16,
            64,
            64 * 1024 * 1024,
            64 * 1024 * 1024,
            512 * 1024 * 1024,
            2 * 1024 * 1024 * 1024,
            profile.folds.len(),
            1,
            2 * 1024 * 1024 * 1024,
        )
        .unwrap();
        let (snapshot_id, scope_id, universe) = coordinator
            .create_mining_snapshot(&mut fixture.lab, "stock_1d", &profile, &limits)
            .expect("authentic authority snapshot");
        let requests = profile
            .folds
            .iter()
            .map(|fold| MineRunRequest {
                objective: "rank_ic".into(),
                universe: universe.clone(),
                operators: vec!["add".into(), "sub".into(), "mul".into()],
                fields: vec!["close".into(), "prev_close".into(), "volume".into()],
                train: DateRange::new(fold.train.start.date(), fold.train.end.date()).unwrap(),
                validation: DateRange::new(
                    fold.validation.start.date(),
                    fold.validation.end.date(),
                )
                .unwrap(),
                test: None,
                budget: 8,
                max_task_allocation_bytes: profile.max_task_allocation_bytes,
                source: MineRunSourceDecl::Gp,
            })
            .collect::<Vec<_>>();
        let spec = MiningWaveSpec::new(
            warehouse.config().research_namespace.clone(),
            profile.clone(),
            scope_id,
            snapshot_id,
            requests,
            limits,
        )
        .unwrap();
        let wave = coordinator
            .create_mining_wave(&mut fixture.lab, &spec)
            .unwrap();
        let mut definitions = BTreeMap::new();
        insert_directed_definition(
            &mut definitions,
            &expression,
            &mine_record.deterministic_fingerprint,
            &profile.market,
        )
        .unwrap();
        let directed = expand_directed_definitions(definitions, 16).unwrap();
        assert_eq!(directed.len(), 2);
        {
            let committed = coordinator.journal.waves.get_mut(&wave.id).unwrap();
            committed.state = MiningWaveState::DiscoveryClosed;
            committed.discovery_completed_task_count = committed.discovery_task_count;
            committed.directed_candidate_count = directed.len();
            coordinator
                .journal
                .directed_candidates
                .insert(wave.id.clone(), directed);
            coordinator.persist().unwrap();
        }
        let report = coordinator
            .admit_mining_wave(&mut fixture.lab, &wave.id)
            .expect("retained FactorBatchTaskRequest::TestCohort admission");
        assert_eq!(report.entries.len(), 2);
        let published = coordinator.mining_wave(&wave.id).unwrap();
        assert_eq!(published.state, MiningWaveState::Published);
        assert_eq!(
            published.warehouse_batch_id.as_ref(),
            Some(&report.warehouse_batch_id)
        );
        assert_eq!(
            coordinator
                .admit_mining_wave(&mut fixture.lab, &wave.id)
                .unwrap(),
            report
        );
    }
}
