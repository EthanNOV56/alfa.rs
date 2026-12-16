//! Coordinator authority lifecycle, journal persistence, lease/blob fencing,
//! and coordination audit emission (Depth-3 submodule, ADR-021).

#[cfg(target_os = "linux")]
use std::collections::BTreeMap;
#[cfg(test)]
use std::io::Read;
use std::net::TcpListener;
#[cfg(target_os = "linux")]
use std::time::Instant;

use alfars_contracts::domain_ids::distributed::{
    DistributedResearchErrorCode, ResearchTaskId, ResearchWorkerId, ResearchWorkerSessionId,
};
#[cfg(target_os = "linux")]
use alfars_core::time::Timestamp;
#[cfg(target_os = "linux")]
use alfars_data::storage::sources::tushare::mining_snapshot::MiningDataSnapshotManifest;
use alfars_lab::{AlfarsLab, FactorResearchProfile, LabError};
#[cfg(target_os = "linux")]
use alfars_persistence::ResearchLocalPersistenceStore;
use alfars_persistence::{Checkpoint, CheckpointStore};

#[cfg(target_os = "linux")]
use crate::authority::{CredentialRoster, FactorWarehouseCoordinatorAuthority};
use crate::authority::{DistributedResearchJournal, PendingCoordinationAudit};
#[cfg(target_os = "linux")]
use crate::config::DistributedResearchLaunchConfig;
use crate::coordination_audit::ResearchCoordinationAuditKind;
use crate::coordinator::DistributedResearchCoordinator;
#[cfg(target_os = "linux")]
use crate::error::hash_canonical;
use crate::error::{
    FORMAT_VERSION, distributed_error, distributed_persistence_error, valid_sha256,
};
#[cfg(target_os = "linux")]
use crate::transfer::{
    ResearchCoordinatorAuthorityBinding, ResearchCoordinatorAuthorityBindingInput,
};
use crate::transfer::{
    ResearchTransferBlobDescriptor, ResearchTransferMediaType, ResearchTransferStore,
};
#[cfg(target_os = "linux")]
use crate::types::ResearchWorkerDrainReceipt;
use crate::types::{
    MiningWaveState, ResearchBlobLeaseAuthorization, ResearchBlobUploadReceipt,
    ResearchTaskEnvelope, ResearchTaskLease, ResearchTaskState, ResearchTaskStatus,
    ResearchWorkerState,
};

impl DistributedResearchCoordinator {
    #[cfg(target_os = "linux")]
    pub(crate) fn open(
        launch: &DistributedResearchLaunchConfig,
        opened_at: Timestamp,
        warehouse: &alfars_warehouse::FactorWarehouseStore,
    ) -> Result<Self, LabError> {
        let journal_store = ResearchLocalPersistenceStore::open(
            &launch.journal_config(),
            launch.journal_schema.clone(),
        )
        .map_err(distributed_persistence_error)?;
        let transfer_store = ResearchTransferStore::open(&launch.transfer_config())?;
        let worker_policy = launch.worker_policy()?;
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
            })?;
        let authority = FactorWarehouseCoordinatorAuthority::open(
            warehouse,
            &binding,
            &journal_store,
            &transfer_store,
        )?;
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
            let bytes = transfer_store
                .read_blob_exact(descriptor, launch.journal_max_task_allocation_bytes)?;
            let manifest = MiningDataSnapshotManifest::decode_canonical(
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
        let credential_roster = CredentialRoster::from_admissions(&launch.credential_roster)?;
        Ok(Self {
            journal,
            journal_store,
            transfer_store,
            snapshots,
            worker_policy,
            credential_roster,
            listen: launch.listen.clone(),
            running: false,
            listener: None,
            monotonic_deadlines: BTreeMap::new(),
            monotonic_origin: Instant::now(),
            last_monotonic_tick: 0,
            session_capacities: BTreeMap::new(),
            authority,
        })
    }

    /// Return the validated clean core [`FactorResearchProfile`] bound to this
    /// coordinator's research authority session.
    pub fn research_profile(&self, lab: &AlfarsLab) -> Result<FactorResearchProfile, LabError> {
        self.authority.binding().validate()?;
        let profile = lab.factor_research_profile()?;
        profile.validate()?;
        Ok(profile)
    }

    pub(crate) fn persist_journal(
        &self,
        journal: &DistributedResearchJournal,
    ) -> Result<(), LabError> {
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

    pub(crate) fn monotonic_now(&mut self) -> Result<u64, LabError> {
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

    pub(crate) fn expired_tasks(&self, now: u64) -> Vec<ResearchTaskId> {
        self.monotonic_deadlines
            .iter()
            .filter_map(|(task_id, deadline)| (now >= *deadline).then_some(task_id.clone()))
            .collect()
    }

    pub(crate) fn validate_live_lease(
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

    pub fn is_running(&self) -> bool {
        self.running
    }

    pub(crate) fn authenticate_research_credential(
        &self,
        credential_sha256: &[u8; 32],
    ) -> Result<String, LabError> {
        self.credential_roster.authenticate(credential_sha256)
    }

    pub(crate) fn research_session_node(
        &self,
        session_id: &ResearchWorkerSessionId,
    ) -> Result<String, LabError> {
        self.journal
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

    pub(crate) fn validate_blob_authorization(
        &mut self,
        authorization: &ResearchBlobLeaseAuthorization,
    ) -> Result<ResearchTaskEnvelope, LabError> {
        if authorization.format_version != FORMAT_VERSION
            || authorization.coordinator_generation != self.journal.coordinator_generation
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::StaleGeneration,
                "blob authorization belongs to a stale coordinator generation",
            ));
        }
        let envelope = self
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
        let status = self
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
        let now = self.monotonic_now()?;
        if self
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

    pub(crate) fn open_research_task_blob(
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
        let descriptor = if envelope.data_manifest.sha256 == sha256 {
            envelope.data_manifest.clone()
        } else if envelope.payload.sha256 == sha256 {
            envelope.payload.clone()
        } else {
            let manifest = self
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
        let file = self.transfer_store.open_blob(&descriptor)?;
        Ok((descriptor, file))
    }

    pub(crate) fn prepare_blob_upload(
        &mut self,
        authorization: &ResearchBlobLeaseAuthorization,
        descriptor: &ResearchTransferBlobDescriptor,
    ) -> Result<ResearchTransferStore, LabError> {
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
        descriptor.validate(self.transfer_store.max_blob_bytes())?;
        Ok(self.transfer_store.clone())
    }

    pub(crate) fn commit_blob_upload(
        &mut self,
        authorization: &ResearchBlobLeaseAuthorization,
        descriptor: &ResearchTransferBlobDescriptor,
        staged: alfars_persistence::blob::StagedBlob,
    ) -> Result<ResearchBlobUploadReceipt, LabError> {
        self.validate_blob_authorization(authorization)?;
        ResearchTransferStore::publish_staged(staged, descriptor)?;
        Ok(ResearchBlobUploadReceipt {
            format_version: FORMAT_VERSION,
            authorization: authorization.clone(),
            descriptor: descriptor.clone(),
        })
    }

    #[cfg(test)]
    pub(crate) fn admit_research_task_blob<R: Read>(
        &mut self,
        authorization: &ResearchBlobLeaseAuthorization,
        descriptor: &ResearchTransferBlobDescriptor,
        reader: &mut R,
    ) -> Result<ResearchBlobUploadReceipt, LabError> {
        let store = self.prepare_blob_upload(authorization, descriptor)?;
        let staged = store.stage(descriptor, reader)?;
        self.commit_blob_upload(authorization, descriptor, staged)
    }

    pub(crate) fn append_single_audit(
        &self,
        lab: &mut AlfarsLab,
        pending: PendingCoordinationAudit,
    ) -> Result<(), LabError> {
        let prepared = pending.prepare(
            self.authority.binding().authority_id.clone(),
            self.journal.coordinator_generation,
        )?;
        let payload = prepared.into_audit_payload();
        lab.audit_engine_mut()
            .append(
                &alfars_audit::AuditEventKind::ResearchCoordination,
                "distributed-coordinator",
                &payload,
            )
            .map(|_| ())
            .map_err(|audit_error| {
                distributed_error(
                    DistributedResearchErrorCode::Internal,
                    format!("distributed coordination audit append failed: {audit_error}"),
                )
            })
    }

    pub(crate) fn commit_journal_and_audits(
        &mut self,
        lab: &mut AlfarsLab,
        next: DistributedResearchJournal,
        audits: Vec<PendingCoordinationAudit>,
    ) -> Result<(), LabError> {
        let authority_id = self.authority.binding().authority_id.clone();
        let mut prepared = Vec::new();
        prepared.try_reserve_exact(audits.len()).map_err(|_| {
            distributed_error(
                DistributedResearchErrorCode::ResourceLimit,
                "coordination audit preparation reservation failed",
            )
        })?;
        for pending in audits {
            prepared.push(pending.prepare(authority_id.clone(), next.coordinator_generation)?);
        }
        let next_bytes = serde_json::to_vec(&next).map_err(|error| {
            distributed_error(
                DistributedResearchErrorCode::Internal,
                format!("distributed journal encode failed: {error}"),
            )
        })?;
        let rollback_bytes = if prepared.is_empty() {
            None
        } else {
            Some(serde_json::to_vec(&self.journal).map_err(|error| {
                distributed_error(
                    DistributedResearchErrorCode::Internal,
                    format!("distributed rollback journal encode failed: {error}"),
                )
            })?)
        };
        let checkpoints = CheckpointStore::from_research_local(&self.journal_store);
        let key = Checkpoint::new("distributed-research.journal.v1");
        checkpoints
            .save(&key, &next_bytes)
            .map_err(distributed_persistence_error)?;
        for entry in prepared {
            let payload = entry.into_audit_payload();
            if let Err(audit_error) = lab.audit_engine_mut().append(
                &alfars_audit::AuditEventKind::ResearchCoordination,
                "distributed-coordinator",
                &payload,
            ) {
                if let Some(previous_bytes) = rollback_bytes.as_deref()
                    && let Err(rollback_error) = checkpoints.save(&key, previous_bytes)
                {
                    return Err(distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        format!(
                            "distributed coordination audit append failed ({audit_error}) and journal rollback failed ({rollback_error})"
                        ),
                    ));
                }
                return Err(distributed_error(
                    DistributedResearchErrorCode::Internal,
                    format!("distributed coordination audit append failed: {audit_error}"),
                ));
            }
        }
        self.journal = next;
        Ok(())
    }

    pub fn start_research_coordinator(&mut self, lab: &mut AlfarsLab) -> Result<String, LabError> {
        self.authority.binding().validate()?;
        if self.running {
            return Ok(self.listen.clone());
        }
        let prepared = PendingCoordinationAudit {
            kind: ResearchCoordinationAuditKind::AuthorityOpened,
            wave_id: None,
            worker_id: None,
            session_id: None,
            task_id: None,
            fencing_epoch: None,
            owner_ids: Vec::new(),
            error: None,
        }
        .prepare(
            self.authority.binding().authority_id.clone(),
            self.journal.coordinator_generation,
        )?;
        let listener = TcpListener::bind(&self.listen).map_err(|error| {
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
        let bound_listen = listener
            .local_addr()
            .map_err(|error| {
                distributed_error(
                    DistributedResearchErrorCode::Internal,
                    format!("coordinator listener identity failed: {error}"),
                )
            })?
            .to_string();
        let payload = prepared.into_audit_payload();
        lab.audit_engine_mut()
            .append(
                &alfars_audit::AuditEventKind::ResearchCoordination,
                "distributed-coordinator",
                &payload,
            )
            .map_err(|audit_error| {
                distributed_error(
                    DistributedResearchErrorCode::Internal,
                    format!("distributed coordination audit append failed: {audit_error}"),
                )
            })?;
        self.listen = bound_listen.clone();
        self.listener = Some(listener);
        self.running = true;
        Ok(bound_listen)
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
        if self.journal.waves.values().any(|wave| {
            !matches!(
                wave.state,
                MiningWaveState::Published | MiningWaveState::Aborted
            )
        }) || self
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
        self.listener = None;
        self.running = false;
        Ok(())
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn force_close_listener(&mut self) {
        self.listener = None;
        self.running = false;
    }
}
