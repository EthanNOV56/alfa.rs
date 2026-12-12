//! Canonical distributed wave, task, worker, lease, checkpoint, and receipt DTOs
//! (Depth-1 module, ADR-021).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use alfars_contracts::domain_ids::distributed::{
    DistributedResearchErrorCode, MiningWaveId, MiningWaveSpecId, ResearchTaskCheckpointId,
    ResearchTaskId, ResearchTaskReceiptId, ResearchWorkerId, ResearchWorkerSessionId,
};
use alfars_contracts::domain_ids::expr::{FactorDirection, FactorResearchScopeId};
use alfars_core::time::{Duration, Timestamp};
use alfars_data::storage::sources::tushare::mining_snapshot::{
    MiningDataSnapshotId, MiningDateImage,
};
use alfars_lab::{FactorResearchProfile, LabError, derive_canonical_factor_definition_id};
use alfars_mine::MineRunRequest;
use alfars_warehouse::WarehouseBatchId;

use crate::error::{
    FORMAT_VERSION, distributed_error, hash_canonical, hash_canonical_bytes, valid_sha256,
};
use crate::transfer::ResearchTransferBlobDescriptor;

pub(crate) const MAX_AUTHORITY_WORKERS: usize = 1_024;
pub(crate) const MAX_COLLECTION_ITEMS: usize = 1_000_000;
pub(crate) const MAX_JSON_DEPTH: usize = 128;
pub(crate) const MAX_LEASE_BATCH: usize = 4_096;
pub(crate) const MAX_MANIFEST_BYTES: u64 = 536_870_912;
pub(crate) const MAX_OWNER_BYTES: u64 = 68_719_476_736;
pub(crate) const MAX_SNAPSHOT_BYTES: u64 = 70_368_744_177_664;
pub(crate) const LEASE_TTL_MICROS: u64 = 300_000_000;
pub(crate) const RENEW_AFTER_MICROS: u64 = 100_000_000;

pub(crate) fn valid_git_hash(value: &str) -> bool {
    value.len() == 40
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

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
    #[allow(
        clippy::too_many_arguments,
        reason = "preserves the exact 15-bound closed v1 distributed task limits constructor"
    )]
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

/// Clean core summary DTO returned by [`DistributedResearchCoordinator::admit_mining_wave_summary`],
/// projecting wave admission outcomes across Rust and Python surfaces.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MiningWaveAdmissionSummary {
    pub family_id: String,
    pub policy_id: String,
    pub trigger: String,
    pub cohort_id: Option<String>,
    pub warehouse_batch_id: String,
    pub entry_count: usize,
    pub lifecycle_update_count: usize,
    pub multiple_testing_fingerprint: String,
    pub similarity_fingerprint: Option<String>,
    pub decision_event_ids: Vec<String>,
    pub source_batch_digest: String,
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
    /// Parses raw lowercase SHA-256 `research_scope_id` and `data_snapshot_id` strings
    /// and constructs a validated, content-addressed `MiningWaveSpec`.
    pub fn from_raw_ids(
        research_namespace: String,
        profile: FactorResearchProfile,
        research_scope_id: impl Into<String>,
        data_snapshot_id: impl Into<String>,
        discovery_requests: Vec<MineRunRequest>,
        limits: DistributedTaskLimits,
    ) -> Result<Self, LabError> {
        let research_scope_id =
            FactorResearchScopeId::parse(research_scope_id.into()).map_err(|error| {
                distributed_error(
                    DistributedResearchErrorCode::InvalidRequest,
                    format!("invalid research scope: {error:?}"),
                )
            })?;
        let data_snapshot_id =
            MiningDataSnapshotId::parse(data_snapshot_id.into()).map_err(|error| {
                distributed_error(
                    DistributedResearchErrorCode::InvalidRequest,
                    error.to_string(),
                )
            })?;
        Self::new(
            research_namespace,
            profile,
            research_scope_id,
            data_snapshot_id,
            discovery_requests,
            limits,
        )
    }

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
        let Some(first) = self.discovery_requests.first() else {
            return Err(distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                "invalid mining wave specification",
            ));
        };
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

impl MiningWaveState {
    /// Returns the wire-canonical `snake_case` state string matching serde serialization.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Draft => "draft",
            Self::Discovering => "discovering",
            Self::DiscoveryClosed => "discovery_closed",
            Self::Admitting => "admitting",
            Self::Published => "published",
            Self::Aborted => "aborted",
        }
    }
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
pub(crate) enum ResearchTaskKind {
    DiscoveryFold,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchWorkerOperatingSystem {
    Linux,
    Windows,
}

impl ResearchWorkerOperatingSystem {
    /// Returns the wire-canonical `snake_case` operating system string matching serde serialization.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Linux => "linux",
            Self::Windows => "windows",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchWorkerArchitecture {
    X86_64,
}

impl ResearchWorkerArchitecture {
    /// Returns the wire-canonical `snake_case` architecture string matching serde serialization.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::X86_64 => "x86_64",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchWorkerCompute {
    Cpu,
}

impl ResearchWorkerCompute {
    /// Returns the wire-canonical `snake_case` compute string matching serde serialization.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchWorkerCapability {
    CpuMineDataCacheV1,
}

impl ResearchWorkerCapability {
    /// Returns the wire-canonical `snake_case` capability string matching serde serialization.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CpuMineDataCacheV1 => "cpu_mine_data_cache_v1",
        }
    }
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
pub(crate) struct ResearchWorkerBinaryAdmission {
    pub(crate) operating_system: ResearchWorkerOperatingSystem,
    pub(crate) architecture: ResearchWorkerArchitecture,
    pub(crate) pointer_width: u8,
    pub(crate) compute: ResearchWorkerCompute,
    pub(crate) binary_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ResearchWorkerCompatibilityPolicy {
    pub(crate) format_version: u16,
    pub(crate) code_git_hash: String,
    pub(crate) cargo_lock_sha256: String,
    pub(crate) rustc_semver: String,
    pub(crate) feature_fingerprint: String,
    pub(crate) allowed_binaries: Vec<ResearchWorkerBinaryAdmission>,
    pub(crate) deterministic_fingerprint: String,
}

impl ResearchWorkerCompatibilityPolicy {
    pub(crate) fn identity(&self) -> Result<String, LabError> {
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

    pub(crate) fn validate(&self) -> Result<(), LabError> {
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

    pub(crate) fn admits(&self, declaration: &ResearchWorkerDeclaration) -> bool {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ResearchTaskInputKind {
    DataSnapshot,
    MineRun,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ResearchTaskInputOwner {
    pub(crate) kind: ResearchTaskInputKind,
    pub(crate) owner_id: String,
    pub(crate) owner_sha256: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ResearchSemanticOwnerKind {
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
pub(crate) struct ResearchWorkerDeclaration {
    pub(crate) format_version: u16,
    pub(crate) node_name: String,
    pub(crate) build: ResearchWorkerBuild,
    pub(crate) platform: ResearchWorkerPlatform,
    pub(crate) capabilities: Vec<ResearchWorkerCapability>,
    pub(crate) max_concurrent_tasks: usize,
    pub(crate) max_task_allocation_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchWorkerState {
    Active,
    Draining,
    Offline,
}

impl ResearchWorkerState {
    /// Returns the wire-canonical `snake_case` worker state string matching serde serialization.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Draining => "draining",
            Self::Offline => "offline",
        }
    }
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
pub(crate) struct ResearchTaskEnvelope {
    pub(crate) format_version: u16,
    pub(crate) task_id: ResearchTaskId,
    pub(crate) wave_id: MiningWaveId,
    pub(crate) kind: ResearchTaskKind,
    pub(crate) ordinal: u32,
    pub(crate) data_snapshot_id: MiningDataSnapshotId,
    pub(crate) data_manifest: ResearchTransferBlobDescriptor,
    pub(crate) permitted_date_images: Vec<MiningDateImage>,
    pub(crate) input_owners: Vec<ResearchTaskInputOwner>,
    pub(crate) payload: ResearchTransferBlobDescriptor,
    pub(crate) required_capability: ResearchWorkerCapability,
    pub(crate) deterministic_seed: u64,
    pub(crate) limits: DistributedTaskLimits,
    pub(crate) fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ResearchTaskLease {
    pub(crate) format_version: u16,
    pub(crate) envelope: ResearchTaskEnvelope,
    pub(crate) worker_session_id: ResearchWorkerSessionId,
    pub(crate) fencing_epoch: u64,
    pub(crate) coordinator_generation: u64,
    pub(crate) lease_ttl: Duration,
    pub(crate) renew_after: Duration,
}

impl ResearchTaskLease {
    pub(crate) fn fixed_timing() -> (Duration, Duration) {
        (
            Duration::from_micros(LEASE_TTL_MICROS),
            Duration::from_micros(RENEW_AFTER_MICROS),
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ResearchTaskCheckpoint {
    pub(crate) format_version: u16,
    pub(crate) task_id: ResearchTaskId,
    pub(crate) sequence: u64,
    pub(crate) task_fingerprint: String,
    pub(crate) payload: ResearchTransferBlobDescriptor,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ResearchTaskResult {
    pub(crate) format_version: u16,
    pub(crate) task_id: ResearchTaskId,
    pub(crate) task_fingerprint: String,
    pub(crate) semantic_owner_kind: ResearchSemanticOwnerKind,
    pub(crate) semantic_owner_id: String,
    pub(crate) semantic_owner_sha256: String,
    pub(crate) payload: ResearchTransferBlobDescriptor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum MiningWaveAdmissionState {
    Prepared,
    Submitted,
    Committed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MiningWaveAdmissionRecord {
    pub(crate) format_version: u16,
    pub(crate) wave_id: MiningWaveId,
    pub(crate) predecessor_sequence: u64,
    pub(crate) sequence: u64,
    pub(crate) factor_task_id: String,
    pub(crate) request_fingerprint: String,
    pub(crate) state: MiningWaveAdmissionState,
    pub(crate) warehouse_batch_id: Option<WarehouseBatchId>,
    pub(crate) report_fingerprint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) summary: Option<MiningWaveAdmissionSummary>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DirectedMineCandidate {
    pub(crate) definition_id: String,
    pub(crate) expression: String,
    pub(crate) direction: FactorDirection,
    pub(crate) source_owner_id: String,
}

pub(crate) fn directed_definition(
    expression: &str,
    market: &str,
) -> Result<(String, String), LabError> {
    derive_canonical_factor_definition_id(expression, market)
}

pub(crate) fn insert_directed_definition(
    definitions: &mut BTreeMap<String, (String, String, String)>,
    expression: &str,
    source_owner_id: &str,
    market: &str,
) -> Result<(), LabError> {
    let (definition_id, canonical_expression) = directed_definition(expression, market)?;
    match definitions.entry(definition_id) {
        std::collections::btree_map::Entry::Vacant(entry) => {
            entry.insert((
                expression.to_string(),
                canonical_expression,
                source_owner_id.to_string(),
            ));
        }
        std::collections::btree_map::Entry::Occupied(mut entry) => {
            let (existing_expression, existing_canonical, existing_source) = entry.get_mut();
            if existing_canonical != &canonical_expression {
                return Err(distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "one factor definition maps to different canonical expressions",
                ));
            }
            if (source_owner_id, expression)
                < (existing_source.as_str(), existing_expression.as_str())
            {
                *existing_expression = expression.to_string();
                *existing_source = source_owner_id.to_string();
            }
        }
    }
    Ok(())
}

pub(crate) fn expand_directed_definitions(
    definitions: BTreeMap<String, (String, String, String)>,
    maximum: usize,
) -> Result<Vec<DirectedMineCandidate>, LabError> {
    let limit_err = |detail: &'static str| {
        distributed_error(DistributedResearchErrorCode::ResourceLimit, detail)
    };
    let directed_count = definitions
        .len()
        .checked_mul(2)
        .ok_or_else(|| limit_err("directed candidate count overflow"))?;
    if directed_count > maximum {
        return Err(limit_err("directed candidate cohort exceeds its cap"));
    }
    let mut directed = Vec::new();
    directed
        .try_reserve_exact(directed_count)
        .map_err(|_| limit_err("directed candidate cohort reservation failed"))?;
    for (definition_id, (expression, _, source_owner_id)) in definitions {
        for direction in [FactorDirection::Long, FactorDirection::Reverse] {
            directed.push(DirectedMineCandidate {
                definition_id: definition_id.clone(),
                expression: expression.clone(),
                direction,
                source_owner_id: source_owner_id.clone(),
            });
        }
    }
    Ok(directed)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ResearchTaskReceipt {
    pub(crate) format_version: u16,
    pub(crate) receipt_id: ResearchTaskReceiptId,
    pub(crate) task_id: ResearchTaskId,
    pub(crate) worker_session_id: ResearchWorkerSessionId,
    pub(crate) fencing_epoch: u64,
    pub(crate) semantic_owner_id: String,
    pub(crate) semantic_owner_sha256: String,
    pub(crate) committed_at: Timestamp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ResearchTaskState {
    Ready,
    Leased,
    Checkpointed,
    ResultCommitted,
    Nondeterministic,
    InvalidResult,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ResearchTaskCheckpointReceipt {
    pub(crate) format_version: u16,
    pub(crate) checkpoint_id: ResearchTaskCheckpointId,
    pub(crate) task_id: ResearchTaskId,
    pub(crate) worker_session_id: ResearchWorkerSessionId,
    pub(crate) fencing_epoch: u64,
    pub(crate) sequence: u64,
    pub(crate) payload_sha256: String,
    pub(crate) committed_at: Timestamp,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ResearchTaskStatus {
    pub(crate) format_version: u16,
    pub(crate) task_id: ResearchTaskId,
    pub(crate) state: ResearchTaskState,
    pub(crate) worker_session_id: Option<ResearchWorkerSessionId>,
    pub(crate) fencing_epoch: u64,
    pub(crate) checkpoint: Option<ResearchTaskCheckpointReceipt>,
    pub(crate) result: Option<ResearchTaskReceipt>,
    pub(crate) terminal_error: Option<DistributedResearchErrorCode>,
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
pub(crate) enum ResearchWorkerLeaseDirective {
    Continue,
    Drain,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ResearchWorkerLeaseRequest {
    pub(crate) format_version: u16,
    pub(crate) session_id: ResearchWorkerSessionId,
    pub(crate) maximum: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ResearchWorkerLeaseResponse {
    pub(crate) format_version: u16,
    pub(crate) directive: ResearchWorkerLeaseDirective,
    pub(crate) leases: Vec<ResearchTaskLease>,
    pub(crate) drain_receipt: Option<ResearchWorkerDrainReceipt>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ResearchTaskRenewResponse {
    pub(crate) format_version: u16,
    pub(crate) directive: ResearchWorkerLeaseDirective,
    pub(crate) lease: ResearchTaskLease,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ResearchTaskCheckpointRequest {
    pub(crate) format_version: u16,
    pub(crate) lease: ResearchTaskLease,
    pub(crate) checkpoint: ResearchTaskCheckpoint,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ResearchTaskCommitRequest {
    pub(crate) format_version: u16,
    pub(crate) lease: ResearchTaskLease,
    pub(crate) result: ResearchTaskResult,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DistributedResearchErrorBody {
    pub(crate) format_version: u16,
    pub(crate) code: DistributedResearchErrorCode,
    pub(crate) detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ResearchBlobLeaseAuthorization {
    pub(crate) format_version: u16,
    pub(crate) task_id: ResearchTaskId,
    pub(crate) task_fingerprint: String,
    pub(crate) worker_session_id: ResearchWorkerSessionId,
    pub(crate) coordinator_generation: u64,
    pub(crate) fencing_epoch: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ResearchBlobUploadReceipt {
    pub(crate) format_version: u16,
    pub(crate) authorization: ResearchBlobLeaseAuthorization,
    pub(crate) descriptor: ResearchTransferBlobDescriptor,
}
