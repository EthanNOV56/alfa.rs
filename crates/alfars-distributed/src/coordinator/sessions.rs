//! Worker session registration, task leasing, renewal, checkpointing, result commit,
//! status queries, and worker draining (Depth-3 submodule, ADR-021).

use std::io::Read;

use alfars_contracts::domain_ids::distributed::{
    DistributedResearchErrorCode, ResearchTaskCheckpointId, ResearchTaskReceiptId,
    ResearchWorkerId, ResearchWorkerSessionId,
};
use alfars_lab::{AlfarsLab, LabError};

use crate::config::normalized_node_name;
use crate::coordination_audit::ResearchCoordinationAuditKind;
use crate::coordinator::DistributedResearchCoordinator;
use crate::error::{
    FORMAT_VERSION, distributed_error, hash_canonical_bytes, sha256_hex_bytes, valid_sha256,
};
use crate::task_exec::{committed_mine_payload, read_cached_blob};
use crate::transfer::ResearchTransferMediaType;
use crate::types::{
    LEASE_TTL_MICROS, MAX_AUTHORITY_WORKERS, MAX_LEASE_BATCH, MiningWaveState,
    ResearchSemanticOwnerKind, ResearchTaskCheckpoint, ResearchTaskCheckpointReceipt,
    ResearchTaskInputKind, ResearchTaskLease, ResearchTaskReceipt, ResearchTaskRenewResponse,
    ResearchTaskResult, ResearchTaskState, ResearchTaskStatus, ResearchWorkerDeclaration,
    ResearchWorkerDrainReceipt, ResearchWorkerLeaseDirective, ResearchWorkerLeaseResponse,
    ResearchWorkerSession, ResearchWorkerState, valid_git_hash,
};

impl DistributedResearchCoordinator {
    pub(crate) fn register_research_worker(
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
        if !self.worker_policy.admits(declaration) {
            return Err(distributed_error(
                DistributedResearchErrorCode::UnsupportedCapability,
                "worker declaration is not admitted by the authority policy",
            ));
        }
        let credential_fingerprint = self.credential_roster.get(&node_name).ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::AuthenticationFailed,
                "worker node is absent from the credential roster",
            )
        })?;
        let worker_id = ResearchWorkerId::from_digest(hash_canonical_bytes(
            b"alfars.research-worker\0",
            &(node_name.as_str(), credential_fingerprint.as_str()),
        )?);
        if !self.journal.sessions.contains_key(&worker_id)
            && self.journal.sessions.len() >= MAX_AUTHORITY_WORKERS
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::ResourceLimit,
                "authority worker ceiling reached",
            ));
        }
        let mut next = self.journal.clone();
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
        self.persist_journal(&next)?;
        self.journal = next;
        let released_task_owner_ids = released_tasks
            .iter()
            .map(|task_id| task_id.as_str().to_string())
            .collect::<Vec<_>>();
        for task_id in &released_tasks {
            self.monotonic_deadlines.remove(task_id);
        }
        if let Some(previous) = previous.as_ref() {
            self.session_capacities.remove(&previous.session_id);
        }
        self.session_capacities
            .insert(session_id, declaration.max_concurrent_tasks);
        if let Some(previous) = previous {
            self.append_research_audit(
                lab,
                ResearchCoordinationAuditKind::WorkerOffline,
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
            ResearchCoordinationAuditKind::WorkerRegistered,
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

    pub(crate) fn lease_research_tasks(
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
        let now = self.monotonic_now()?;
        let mut next = self.journal.clone();
        let mut next_deadlines = self.monotonic_deadlines.clone();
        let expired_tasks = self.expired_tasks(now);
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
            self.persist_journal(&next)?;
            self.journal = next;
            self.monotonic_deadlines = next_deadlines;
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
                    .ok_or_else(|| {
                        distributed_error(
                            DistributedResearchErrorCode::Integrity,
                            "draining worker session disappeared during drain completion",
                        )
                    })?
                    .state = ResearchWorkerState::Offline;
                next.drain_receipts
                    .insert(worker_id.clone(), receipt.clone());
                Some(receipt)
            } else {
                None
            };
            self.persist_journal(&next)?;
            self.journal = next;
            self.monotonic_deadlines = next_deadlines;
            if let Some(receipt) = receipt.as_ref() {
                self.append_research_audit(
                    lab,
                    ResearchCoordinationAuditKind::WorkerOffline,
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
        let capacity = self
            .session_capacities
            .get(session_id)
            .copied()
            .ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "active worker session has no concurrency limit",
                )
            })?;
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
            let envelope = next.task_envelopes.get(&task_id).cloned().ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "ready task has no durable envelope",
                )
            })?;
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
            let status = next.tasks.get_mut(&task_id).ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "ready task disappeared during lease assignment",
                )
            })?;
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
        self.persist_journal(&next)?;
        self.journal = next;
        self.monotonic_deadlines = next_deadlines;
        for (wave_id, worker_id, session_id, task_id, fence, fingerprint) in expired_audits {
            self.append_research_audit(
                lab,
                ResearchCoordinationAuditKind::LeaseExpired,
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
                ResearchCoordinationAuditKind::LeaseReassigned
            } else {
                ResearchCoordinationAuditKind::LeaseGranted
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

    pub(crate) fn renew_research_task(
        &mut self,
        lab: &mut AlfarsLab,
        lease: &ResearchTaskLease,
    ) -> Result<ResearchTaskRenewResponse, LabError> {
        let (now, _, state, _) = self.validate_live_lease(lease)?;
        let directive = match state {
            ResearchWorkerState::Active => {
                let deadline = now.checked_add(LEASE_TTL_MICROS).ok_or_else(|| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        "renewed lease deadline overflow",
                    )
                })?;
                self.monotonic_deadlines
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
        let worker_id = self
            .journal
            .sessions
            .iter()
            .find_map(|(worker_id, session)| {
                (session.session_id == lease.worker_session_id).then_some(worker_id.clone())
            });
        self.append_research_audit(
            lab,
            ResearchCoordinationAuditKind::LeaseRenewed,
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

    pub(crate) fn checkpoint_research_task(
        &mut self,
        lab: &mut AlfarsLab,
        lease: &ResearchTaskLease,
        checkpoint: &ResearchTaskCheckpoint,
    ) -> Result<ResearchTaskCheckpointReceipt, LabError> {
        let at = lab.clock_now();
        let (_, _, _, status) = self.validate_live_lease(lease)?;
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
        let semantic_payload = committed_mine_payload(&self.transfer_store, &lease.envelope)?;
        let checkpoint_bytes = read_cached_blob(
            &self.transfer_store,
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
                && self.journal.task_checkpoints.get(&checkpoint.task_id) == Some(checkpoint)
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
        let mut next = self.journal.clone();
        let next_status = next.tasks.get_mut(&checkpoint.task_id).ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::Integrity,
                "checkpoint task status disappeared during commit",
            )
        })?;
        next_status.state = ResearchTaskState::Checkpointed;
        next_status.checkpoint = Some(receipt.clone());
        next.task_checkpoints
            .insert(checkpoint.task_id.clone(), checkpoint.clone());
        self.persist_journal(&next)?;
        self.journal = next;
        let worker_id = self
            .journal
            .sessions
            .iter()
            .find_map(|(worker_id, session)| {
                (session.session_id == lease.worker_session_id).then_some(worker_id.clone())
            });
        self.append_research_audit(
            lab,
            ResearchCoordinationAuditKind::CheckpointCommitted,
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

    pub(crate) fn commit_research_task(
        &mut self,
        lab: &mut AlfarsLab,
        lease: &ResearchTaskLease,
        result: &ResearchTaskResult,
    ) -> Result<ResearchTaskReceipt, LabError> {
        let at = lab.clock_now();
        if lease.coordinator_generation != self.journal.coordinator_generation {
            return Err(distributed_error(
                DistributedResearchErrorCode::StaleGeneration,
                "result lease belongs to a stale coordinator generation",
            ));
        }
        let committed_envelope = self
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
        let committed_status = self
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
            if self.journal.task_results.get(&lease.envelope.task_id) == Some(result) {
                let semantic_payload =
                    committed_mine_payload(&self.transfer_store, &committed_envelope)?;
                let result_bytes = read_cached_blob(
                    &self.transfer_store,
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
                    || sha256_hex_bytes(&result_bytes)? != result.semantic_owner_sha256
                {
                    return Err(distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        "committed Mine result differs from its semantic payload owner",
                    ));
                }
                let worker_id = self
                    .journal
                    .sessions
                    .iter()
                    .find_map(|(worker_id, session)| {
                        (session.session_id == lease.worker_session_id).then_some(worker_id.clone())
                    });
                self.append_research_audit(
                    lab,
                    ResearchCoordinationAuditKind::ResultReplay,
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
            let mut next = self.journal.clone();
            let status = next.tasks.get_mut(&lease.envelope.task_id).ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "committed task status disappeared during nondeterminism abort",
                )
            })?;
            status.state = ResearchTaskState::Nondeterministic;
            status.terminal_error = Some(DistributedResearchErrorCode::NondeterministicResult);
            if let Some(wave) = next.waves.get_mut(&lease.envelope.wave_id) {
                wave.state = MiningWaveState::Aborted;
                wave.terminal_error = Some(DistributedResearchErrorCode::NondeterministicResult);
                wave.updated_at = at;
            }
            self.persist_journal(&next)?;
            self.journal = next;
            let worker_id = self
                .journal
                .sessions
                .iter()
                .find_map(|(worker_id, session)| {
                    (session.session_id == lease.worker_session_id).then_some(worker_id.clone())
                });
            self.append_research_audit(
                lab,
                ResearchCoordinationAuditKind::ResultNondeterministic,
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
        self.validate_live_lease(lease)?;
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
            let mut file = self.transfer_store.open_blob(&result.payload)?;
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
            Some(committed_mine_payload(
                &self.transfer_store,
                &committed_envelope,
            )?)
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
            let mut next = self.journal.clone();
            let status = next.tasks.get_mut(&lease.envelope.task_id).ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "live task status disappeared during invalid-result abort",
                )
            })?;
            status.state = ResearchTaskState::InvalidResult;
            status.terminal_error = Some(DistributedResearchErrorCode::InvalidResult);
            if let Some(wave) = next.waves.get_mut(&lease.envelope.wave_id) {
                wave.state = MiningWaveState::Aborted;
                wave.terminal_error = Some(DistributedResearchErrorCode::InvalidResult);
                wave.updated_at = at;
            }
            self.persist_journal(&next)?;
            self.journal = next;
            self.monotonic_deadlines.remove(&lease.envelope.task_id);
            let worker_id = self
                .journal
                .sessions
                .iter()
                .find_map(|(worker_id, session)| {
                    (session.session_id == lease.worker_session_id).then_some(worker_id.clone())
                });
            self.append_research_audit(
                lab,
                ResearchCoordinationAuditKind::ResultInvalid,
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
        let mut next = self.journal.clone();
        let status = next.tasks.get_mut(&lease.envelope.task_id).ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::Integrity,
                "live task status disappeared during result commit",
            )
        })?;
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
        self.persist_journal(&next)?;
        self.journal = next;
        self.monotonic_deadlines.remove(&lease.envelope.task_id);
        let worker_id = self
            .journal
            .sessions
            .iter()
            .find_map(|(worker_id, session)| {
                (session.session_id == lease.worker_session_id).then_some(worker_id.clone())
            });
        self.append_research_audit(
            lab,
            ResearchCoordinationAuditKind::ResultCommitted,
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

    pub(crate) fn research_task_status(
        &self,
        lease: &ResearchTaskLease,
    ) -> Result<ResearchTaskStatus, LabError> {
        if lease.format_version != FORMAT_VERSION
            || lease.coordinator_generation != self.journal.coordinator_generation
            || self.journal.task_envelopes.get(&lease.envelope.task_id) != Some(&lease.envelope)
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::StaleGeneration,
                "task-status lease is not current",
            ));
        }
        let status = self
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
        let mut next = self.journal.clone();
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
            .ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "worker session disappeared during drain transition",
                )
            })?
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
        self.persist_journal(&next)?;
        self.journal = next;
        let kind = if state == ResearchWorkerState::Offline {
            ResearchCoordinationAuditKind::WorkerOffline
        } else {
            ResearchCoordinationAuditKind::WorkerDraining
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
        Ok(self
            .journal
            .sessions
            .values()
            .take(maximum)
            .cloned()
            .collect())
    }
}
