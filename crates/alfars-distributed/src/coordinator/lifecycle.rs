//! Coordinator authority lifecycle, journal persistence, lease/blob fencing,
//! and coordination audit emission (Depth-3 submodule, ADR-021).

use std::collections::BTreeMap;
use std::io::Read;
use std::net::TcpListener;
use std::time::Instant;

use alfars_contracts::domain_ids::distributed::{
    DistributedResearchErrorCode, MiningWaveId, ResearchTaskId, ResearchWorkerId,
    ResearchWorkerSessionId,
};
use alfars_core::time::Timestamp;
use alfars_lab::{AlfarsLab, LabError};
use alfars_persistence::{Checkpoint, CheckpointStore, ResearchLocalPersistenceStore};

use crate::authority::{DistributedResearchJournal, FactorWarehouseCoordinatorAuthority};
use crate::config::DistributedResearchLaunchConfig;
use crate::coordination_audit::{
    MAX_RESEARCH_AUDIT_BYTES, RESEARCH_COORDINATION_AUDIT_SCHEMA, ResearchCoordinationAudit,
    ResearchCoordinationAuditKind,
};
use crate::coordinator::DistributedResearchCoordinator;
use crate::error::{
    FORMAT_VERSION, distributed_error, distributed_persistence_error, hash_canonical, valid_sha256,
};
use crate::transfer::{
    ResearchCoordinatorAuthorityBinding, ResearchCoordinatorAuthorityBindingInput,
    ResearchTransferBlobDescriptor, ResearchTransferMediaType, ResearchTransferStore,
};
use crate::types::{
    MiningWaveState, ResearchBlobLeaseAuthorization, ResearchBlobUploadReceipt,
    ResearchTaskEnvelope, ResearchTaskLease, ResearchTaskState, ResearchTaskStatus,
    ResearchWorkerDrainReceipt, ResearchWorkerState,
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
            let mut file = transfer_store.open_blob(descriptor)?;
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
            authority,
        })
    }

    pub(crate) fn persist(&self) -> Result<(), LabError> {
        self.persist_journal(&self.journal)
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
        credential_sha256: &str,
    ) -> Result<String, LabError> {
        self.credential_roster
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

    pub(crate) fn admit_research_task_blob<R: Read>(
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
        let staged = self.transfer_store.stage(descriptor, reader)?;
        self.validate_blob_authorization(authorization)?;
        ResearchTransferStore::publish_staged(staged, descriptor)?;
        Ok(ResearchBlobUploadReceipt {
            format_version: FORMAT_VERSION,
            authorization: authorization.clone(),
            descriptor: descriptor.clone(),
        })
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal coordination audit helper consolidated into PendingCoordinationAudit in Stage 1b"
    )]
    pub(crate) fn append_research_audit(
        &self,
        lab: &mut AlfarsLab,
        kind: ResearchCoordinationAuditKind,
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
        let payload = ResearchCoordinationAudit {
            format_version: FORMAT_VERSION,
            kind,
            authority_id: self.authority.binding().authority_id.clone(),
            coordinator_generation: self.journal.coordinator_generation,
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
            MAX_RESEARCH_AUDIT_BYTES,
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
                    schema: RESEARCH_COORDINATION_AUDIT_SCHEMA.to_string(),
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
            self.authority.binding().validate()?;
            if self.running {
                (self.listen.clone(), false)
            } else {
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
                self.listen = listener
                    .local_addr()
                    .map_err(|error| {
                        distributed_error(
                            DistributedResearchErrorCode::Internal,
                            format!("coordinator listener identity failed: {error}"),
                        )
                    })?
                    .to_string();
                self.listener = Some(listener);
                self.running = true;
                (self.listen.clone(), true)
            }
        };
        if opened {
            self.append_research_audit(
                lab,
                ResearchCoordinationAuditKind::AuthorityOpened,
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
