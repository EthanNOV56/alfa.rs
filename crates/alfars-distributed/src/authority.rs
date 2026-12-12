//! Distributed coordinator journal schema and exclusive single-authority lease
//! binding (Depth-2b module, ADR-021).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use alfars_contracts::domain_ids::distributed::{
    MiningWaveId, MiningWaveSpecId, ResearchTaskId, ResearchWorkerId,
};
use alfars_data::legacy::research::MiningDataSnapshotId;
#[cfg(target_os = "linux")]
use alfars_lab::LabError;
use alfars_lab::legacy::local_mine_legacy::DirectedMineCandidate;
#[cfg(target_os = "linux")]
use alfars_persistence::{
    Checkpoint, CheckpointStore, PersistenceError, ResearchLocalPersistenceStore,
};

#[cfg(target_os = "linux")]
use crate::error::{FORMAT_VERSION, distributed_error, distributed_persistence_error};
use crate::transfer::{ResearchCoordinatorAuthorityBinding, ResearchTransferBlobDescriptor};
#[cfg(target_os = "linux")]
use crate::transfer::{ResearchCoordinatorAuthorityBindingInput, ResearchTransferStore};
use crate::types::{
    MiningWave, MiningWaveAdmissionRecord, MiningWaveSpec, ResearchTaskCheckpoint,
    ResearchTaskEnvelope, ResearchTaskResult, ResearchTaskStatus, ResearchWorkerDrainReceipt,
    ResearchWorkerSession,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DistributedResearchJournal {
    pub(crate) format_version: u16,
    pub(crate) coordinator_generation: u64,
    pub(crate) next_wave_sequence: u64,
    pub(crate) next_session_ordinal: u64,
    pub(crate) specs: BTreeMap<MiningWaveSpecId, MiningWaveSpec>,
    pub(crate) waves: BTreeMap<MiningWaveId, MiningWave>,
    pub(crate) snapshot_descriptors: BTreeMap<MiningDataSnapshotId, ResearchTransferBlobDescriptor>,
    #[serde(default)]
    pub(crate) snapshot_datasets: BTreeMap<MiningDataSnapshotId, alfars_core::ids::DatasetHandle>,
    pub(crate) task_envelopes: BTreeMap<ResearchTaskId, ResearchTaskEnvelope>,
    #[serde(default)]
    pub(crate) task_checkpoints: BTreeMap<ResearchTaskId, ResearchTaskCheckpoint>,
    #[serde(default)]
    pub(crate) task_results: BTreeMap<ResearchTaskId, ResearchTaskResult>,
    #[serde(default)]
    pub(crate) directed_candidates: BTreeMap<MiningWaveId, Vec<DirectedMineCandidate>>,
    #[serde(default)]
    pub(crate) admissions: BTreeMap<MiningWaveId, MiningWaveAdmissionRecord>,
    pub(crate) tasks: BTreeMap<ResearchTaskId, ResearchTaskStatus>,
    pub(crate) sessions: BTreeMap<ResearchWorkerId, ResearchWorkerSession>,
    pub(crate) session_ordinals: BTreeMap<ResearchWorkerId, u64>,
    pub(crate) drain_receipts: BTreeMap<ResearchWorkerId, ResearchWorkerDrainReceipt>,
    pub(crate) worker_wave_assignments: BTreeMap<MiningWaveId, BTreeSet<ResearchWorkerId>>,
}

impl DistributedResearchJournal {
    #[cfg(target_os = "linux")]
    pub(crate) fn empty() -> Self {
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
            tasks: BTreeMap::new(),
            sessions: BTreeMap::new(),
            session_ordinals: BTreeMap::new(),
            drain_receipts: BTreeMap::new(),
            worker_wave_assignments: BTreeMap::new(),
        }
    }
}

/// Distributed single-coordinator exclusive authority lease binding a
/// `ResearchRw` [`alfars_warehouse::FactorWarehouseStore`] to its local journal
/// and transfer store (relocated from `alfars-warehouse` in ADR-018 Stage 1a).
pub(crate) struct FactorWarehouseCoordinatorAuthority {
    _lease: alfars_warehouse::WarehouseAuthorityLease,
    binding: ResearchCoordinatorAuthorityBinding,
}

impl FactorWarehouseCoordinatorAuthority {
    #[cfg(target_os = "linux")]
    pub(crate) fn open(
        warehouse: &alfars_warehouse::FactorWarehouseStore,
        binding: &ResearchCoordinatorAuthorityBinding,
        journal: &ResearchLocalPersistenceStore,
        transfer: &ResearchTransferStore,
    ) -> Result<Self, LabError> {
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
            return Err(distributed_error(
                alfars_contracts::domain_ids::distributed::DistributedResearchErrorCode::AuthorityBindingMismatch,
                "binding roots or warehouse identity differ",
            ));
        }
        let bytes = serde_json::to_vec(binding).map_err(|error| {
            distributed_error(
                alfars_contracts::domain_ids::distributed::DistributedResearchErrorCode::Internal,
                format!("authority binding encode failed: {error}"),
            )
        })?;
        let checkpoints = CheckpointStore::from_research_local(journal);
        let owner_key = Checkpoint::new("distributed-research.authority-binding.v1");
        let journal_exists = std::cell::Cell::new(false);
        let lease = warehouse
            .open_authority_lease(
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
            )
            .map_err(distributed_persistence_error)?;
        Ok(Self {
            _lease: lease,
            binding: binding.clone(),
        })
    }

    pub(crate) fn binding(&self) -> &ResearchCoordinatorAuthorityBinding {
        &self.binding
    }
}
