//! Mining wave lifecycle: create, start discovery, close discovery, and governed
//! factor-warehouse admission (Depth-3 submodule, ADR-021).

use std::collections::BTreeMap;
use std::io::Cursor;

use alfars_contracts::domain_ids::distributed::{
    DistributedResearchErrorCode, MiningWaveId, ResearchTaskId,
};
use alfars_contracts::domain_ids::expr::FactorDirection;
use alfars_data::storage::sources::tushare::mining_snapshot::MiningDateImageRole;
use alfars_lab::{
    AlfarsLab, DeclarativeBatchOptions, DeclarativeCandidateInput, DeclarativeWarehouseConfig,
    FactorRole, LabError, run_declarative_test_batch,
};
use alfars_mine::{MineRunSourceDecl, derive_gp_seed};
use alfars_warehouse::{FalseDiscoveryRateMethod, WarehouseBatchId};

use crate::authority::PendingCoordinationAudit;
use crate::coordination_audit::ResearchCoordinationAuditKind;
use crate::coordinator::DistributedResearchCoordinator;
use crate::error::{
    FORMAT_VERSION, distributed_error, hash_canonical, hash_canonical_bytes, sha256_hex_bytes,
};
use crate::task_exec::{committed_mine_payload, mine_semantic_task_fingerprint};
use crate::transfer::{ResearchTransferBlobDescriptor, ResearchTransferMediaType};
use crate::types::{
    MiningWave, MiningWaveAdmissionRecord, MiningWaveAdmissionState, MiningWaveAdmissionSummary,
    MiningWaveSpec, MiningWaveState, ResearchTaskEnvelope, ResearchTaskInputKind,
    ResearchTaskInputOwner, ResearchTaskKind, ResearchTaskState, ResearchTaskStatus,
    ResearchWorkerCapability, directed_definition, expand_directed_definitions,
    insert_directed_definition,
};

impl DistributedResearchCoordinator {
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
        if !self.snapshots.contains_key(&spec.data_snapshot_id) {
            return Err(distributed_error(
                DistributedResearchErrorCode::NotFound,
                "wave references an unknown mining snapshot",
            ));
        }
        if let Some(existing) = self
            .journal
            .waves
            .values()
            .find(|wave| wave.spec_id == spec.spec_id)
        {
            return Ok(existing.clone());
        }
        let mut next = self.journal.clone();
        let sequence = next.next_wave_sequence;
        next.next_wave_sequence = sequence.checked_add(1).ok_or_else(|| {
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
            coordinator_generation: next.coordinator_generation,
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
        next.specs.insert(spec.spec_id.clone(), spec.clone());
        next.waves.insert(id, wave.clone());
        self.commit_journal_and_audits(
            lab,
            next,
            vec![PendingCoordinationAudit {
                kind: ResearchCoordinationAuditKind::WaveTransition,
                wave_id: Some(wave.id.clone()),
                worker_id: None,
                session_id: None,
                task_id: None,
                fencing_epoch: None,
                owner_ids: vec![wave.spec_id.as_str().to_string()],
                error: None,
            }],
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
            let wave = self.journal.waves.get(id).cloned().ok_or_else(|| {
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
            let spec = self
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
            let manifest = self
                .snapshots
                .get(&wave.data_snapshot_id)
                .cloned()
                .ok_or_else(|| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        "mining snapshot manifest is missing",
                    )
                })?;
            let descriptor = self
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
            if request.test.is_some() {
                return Err(distributed_error(
                    DistributedResearchErrorCode::InvalidRequest,
                    "distributed Mine discovery cannot receive a test window",
                ));
            }
            if !matches!(request.source, MineRunSourceDecl::Gp) {
                return Err(distributed_error(
                    DistributedResearchErrorCode::UnsupportedCapability,
                    "distributed discovery workers execute the retained CPU GP source only",
                ));
            }
            request.validate_operators().map_err(|reason| {
                distributed_error(DistributedResearchErrorCode::InvalidRequest, reason)
            })?;
            let permitted_date_images = manifest
                .date_images
                .iter()
                .filter(|image| image.fold_ordinal == Some(ordinal_u32))
                .cloned()
                .collect::<Vec<_>>();
            if permitted_date_images.len() != 2
                || !permitted_date_images
                    .iter()
                    .any(|image| image.role == MiningDateImageRole::Train)
                || !permitted_date_images
                    .iter()
                    .any(|image| image.role == MiningDateImageRole::Validation)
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
            let train_phase = portable
                .portable_phase(MiningDateImageRole::Train, request.train, &request.fields)
                .map_err(|error| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        format!("portable mining train phase validation failed: {error}"),
                    )
                })?;
            let validation_phase = portable
                .portable_phase(
                    MiningDateImageRole::Validation,
                    request.validation,
                    &request.fields,
                )
                .map_err(|error| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        format!("portable mining validation phase validation failed: {error}"),
                    )
                })?;
            let request_bytes = request.encode_canonical().map_err(|detail| {
                distributed_error(DistributedResearchErrorCode::InvalidRequest, detail)
            })?;
            let request_fingerprint = request.deterministic_fingerprint().map_err(|detail| {
                distributed_error(DistributedResearchErrorCode::InvalidRequest, detail)
            })?;
            let seed = derive_gp_seed(
                &request_fingerprint,
                &train_phase.input_fingerprint,
                &validation_phase.input_fingerprint,
                train_phase.cutoff_micros,
                train_phase.generation,
            )
            .map_err(|error| {
                distributed_error(
                    DistributedResearchErrorCode::Internal,
                    format!("distributed Mine GP seed derivation failed: {error:?}"),
                )
            })?;
            let request_sha256 = sha256_hex_bytes(&request_bytes)?;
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
                sha256: sha256_hex_bytes(&payload_bytes)?,
                byte_len: payload_len,
                media_type: ResearchTransferMediaType::MineDiscoveryPayload,
            };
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
        for (_, _, descriptor, bytes) in &prepared {
            self.transfer_store
                .admit(descriptor, &mut Cursor::new(bytes.as_slice()))?;
        }
        let mut next = self.journal.clone();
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
        self.commit_journal_and_audits(
            lab,
            next,
            vec![PendingCoordinationAudit {
                kind: ResearchCoordinationAuditKind::WaveTransition,
                wave_id: Some(published.id.clone()),
                worker_id: None,
                session_id: None,
                task_id: None,
                fencing_epoch: None,
                owner_ids: vec![published.spec_id.as_str().to_string()],
                error: None,
            }],
        )?;
        Ok(published)
    }

    pub fn close_mining_discovery(
        &mut self,
        lab: &mut AlfarsLab,
        id: &MiningWaveId,
    ) -> Result<MiningWave, LabError> {
        let at = lab.clock_now();
        let current = self.journal.waves.get(id).cloned().ok_or_else(|| {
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
        let spec = self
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
        let mut task_ids = self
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
            let status = self.journal.tasks.get(&task_id).ok_or_else(|| {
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
            let result = self.journal.task_results.get(&task_id).ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "discovery result owner is missing",
                )
            })?;
            let envelope = self.journal.task_envelopes.get(&task_id).ok_or_else(|| {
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
            let semantic_payload = committed_mine_payload(&self.transfer_store, envelope)?;
            let semantic_task_fingerprint = semantic_payload.task_fingerprint.clone();
            let bytes = self
                .transfer_store
                .read_blob_exact(&result.payload, spec.limits.max_task_allocation_bytes)?;
            let record = alfars_mine::MineRunRecord::decode_canonical(&bytes).map_err(|error| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    format!("discovery result replay failed: {error}"),
                )
            })?;
            alfars_mine::validate_distributed_mine_result(&semantic_payload, &record).map_err(
                |error| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        format!("discovery result semantic owner is invalid: {error:?}"),
                    )
                },
            )?;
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
            for (_, expression, _) in alfars_mine::resolve_recommended_expressions(
                &record.candidates,
                &record.recommendations,
            )
            .map_err(|_| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "recommended Mine expression has no source-expression owner",
                )
            })? {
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

        let mut next = self.journal.clone();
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
        self.commit_journal_and_audits(
            lab,
            next,
            vec![PendingCoordinationAudit {
                kind: ResearchCoordinationAuditKind::WaveTransition,
                wave_id: Some(published.id.clone()),
                worker_id: None,
                session_id: None,
                task_id: None,
                fencing_epoch: None,
                owner_ids: vec![published.spec_id.as_str().to_string()],
                error: None,
            }],
        )?;
        Ok(published)
    }

    /// Admit a closed discovery wave through declarative factor-batch evaluation
    /// and warehouse governance, projecting the outcome into a clean core
    /// [`MiningWaveAdmissionSummary`].
    pub fn admit_mining_wave_summary(
        &mut self,
        lab: &mut AlfarsLab,
        id: &MiningWaveId,
    ) -> Result<MiningWaveAdmissionSummary, LabError> {
        let (current, spec, directed, manifest, existing_admission) = {
            let wave = self.journal.waves.get(id).cloned().ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::NotFound,
                    "mining wave is not committed",
                )
            })?;
            let spec = self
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
            let directed = self
                .journal
                .directed_candidates
                .get(id)
                .cloned()
                .unwrap_or_default();
            let manifest = self
                .snapshots
                .get(&wave.data_snapshot_id)
                .cloned()
                .ok_or_else(|| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        "mining snapshot manifest is missing",
                    )
                })?;
            if !self
                .journal
                .snapshot_datasets
                .contains_key(&wave.data_snapshot_id)
            {
                return Err(distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "mining snapshot dataset binding is missing",
                ));
            }
            (
                wave,
                spec,
                directed,
                manifest,
                self.journal.admissions.get(id).cloned(),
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
            let summary = admission.summary.ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "published mining wave summary is absent",
                )
            })?;
            let expected_fp = hash_canonical(b"alfars.mining-wave-factor-report\0", &summary)?;
            if current
                .warehouse_batch_id
                .as_ref()
                .is_none_or(|batch_id| batch_id.as_str() != summary.warehouse_batch_id)
                || admission.report_fingerprint.as_deref() != Some(expected_fp.as_str())
            {
                return Err(distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "published mining wave summary does not replay exactly",
                ));
            }
            return Ok(summary);
        }
        if !matches!(
            current.state,
            MiningWaveState::DiscoveryClosed | MiningWaveState::Admitting
        ) || directed.len() != current.directed_candidate_count
            || directed.is_empty()
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::Conflict,
                "admit_mining_wave_summary requires one complete DiscoveryClosed cohort",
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
        {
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
                directed_definition(&candidate.expression, &spec.profile.market)?;
            if definition_id != candidate.definition_id {
                return Err(distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "directed candidate definition drifted before admission",
                ));
            }
            let dir_str = match candidate.direction {
                FactorDirection::Long => "long",
                FactorDirection::Reverse => "reverse",
            };
            candidates.push(DeclarativeCandidateInput {
                name: format!("mined-{}-{dir_str}", candidate.definition_id),
                expression: candidate.expression.clone(),
                universe: Some(spec.profile.universe.clone()),
                direction: dir_str.to_string(),
                role: FactorRole::Alpha,
                tags: vec![
                    "distributed-mine".to_string(),
                    "gp".to_string(),
                    format!("wave:{id}"),
                    format!("source:{}", candidate.source_owner_id),
                ],
                market: spec.profile.market.clone(),
                supersedes: None,
                revision_reason: None,
                truncation_max_diff: None,
                paper_vs_live_gap: None,
                max_peer_corr: None,
                pillar: None,
                hypothesis: None,
            });
        }

        if lab.declarative_factor_warehouse().is_none() {
            let store = lab.factor_warehouse_store().ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::CoordinatorUnavailable,
                    "admission authority has no bound factor warehouse store",
                )
            })?;
            let fdr_method = match spec.profile.fdr_method {
                FalseDiscoveryRateMethod::BenjaminiHochberg => "bh",
                FalseDiscoveryRateMethod::BenjaminiYekutieli => "by",
            };
            let config = DeclarativeWarehouseConfig {
                store_dir: store.config().root.join("declarative"),
                asset_class: spec.profile.market.clone(),
                fdr_method: fdr_method.to_string(),
                fdr_alpha: spec.profile.fdr_alpha,
                minimum_effect: spec.profile.minimum_effect,
                desired_power: spec.profile.desired_power,
                actor: spec.profile.actor.clone(),
                family: spec.profile.family_alias.clone(),
                groups: spec.profile.bins,
                ..DeclarativeWarehouseConfig::default()
            };
            lab.set_declarative_factor_warehouse(config)?;
        }

        let request_fingerprint = hash_canonical(
            b"alfars.mining-wave-factor-batch\0",
            &(
                &candidates,
                &spec.profile.family_alias,
                spec.profile.fdr_alpha,
            ),
        )?;
        let factor_task_id = format!("distributed-factor-batch-{id}");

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
                summary: None,
            };
            let at = lab.clock_now();
            let mut next = self.journal.clone();
            next.admissions.insert(id.clone(), record);
            let wave = next.waves.get_mut(id).ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "mining wave disappeared before admission preparation",
                )
            })?;
            if wave != &current {
                return Err(distributed_error(
                    DistributedResearchErrorCode::Conflict,
                    "mining wave changed before admission preparation",
                ));
            }
            wave.state = MiningWaveState::Admitting;
            wave.updated_at = at;
            self.persist_journal(&next)?;
            self.journal = next;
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

        {
            let mut next = self.journal.clone();
            let admission = next.admissions.get_mut(id).ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    "prepared admission record disappeared before submission",
                )
            })?;
            if admission.state == MiningWaveAdmissionState::Prepared {
                admission.state = MiningWaveAdmissionState::Submitted;
                self.persist_journal(&next)?;
                self.journal = next;
            }
        }

        let batch_opts = DeclarativeBatchOptions {
            fdr_alpha: Some(spec.profile.fdr_alpha),
            reason: Some(format!("Distributed mining wave {id}")),
            groups: Some(spec.profile.bins),
            actor: Some(spec.profile.actor.clone()),
            family: Some(spec.profile.family_alias.clone()),
            ..DeclarativeBatchOptions::default()
        };
        let report = run_declarative_test_batch(lab, &candidates, &batch_opts)?;
        let warehouse_batch_id = match WarehouseBatchId::parse(report.warehouse_batch_id.clone()) {
            Ok(parsed) => parsed,
            Err(_) => WarehouseBatchId::from_digest(hash_canonical_bytes(
                b"alfars.declarative-warehouse-batch\0",
                &report.warehouse_batch_id,
            )?),
        };
        let multiple_testing_fingerprint = hash_canonical(
            b"alfars.declarative-multiple-testing\0",
            &(&report.policy_id, report.m_cum, &report.entries),
        )?;
        let source_batch_digest = hash_canonical(
            b"alfars.declarative-source-batch\0",
            &(
                &report.warehouse_batch_id,
                &request_fingerprint,
                report.entries.len(),
                report.lifecycle_updates.len(),
            ),
        )?;
        let summary = MiningWaveAdmissionSummary {
            family_id: report.family_id,
            policy_id: report.policy_id,
            trigger: report.trigger,
            cohort_id: report.cohort_id,
            warehouse_batch_id: warehouse_batch_id.as_str().to_string(),
            entry_count: report.entries.len(),
            lifecycle_update_count: report.lifecycle_updates.len(),
            multiple_testing_fingerprint,
            similarity_fingerprint: None,
            decision_event_ids: report.decision_event_ids,
            source_batch_digest,
        };
        let report_fingerprint = hash_canonical(b"alfars.mining-wave-factor-report\0", &summary)?;
        let at = lab.clock_now();
        let mut next = self.journal.clone();
        let admission = next.admissions.get_mut(id).ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::Integrity,
                "prepared admission record disappeared before publication",
            )
        })?;
        if admission.state != MiningWaveAdmissionState::Submitted
            || admission.factor_task_id != factor_task_id
            || admission.request_fingerprint != request_fingerprint
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::Conflict,
                "factor admission record changed before publication",
            ));
        }
        admission.state = MiningWaveAdmissionState::Committed;
        admission.warehouse_batch_id = Some(warehouse_batch_id.clone());
        admission.report_fingerprint = Some(report_fingerprint.clone());
        admission.summary = Some(summary.clone());
        let wave = next.waves.get_mut(id).ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::Integrity,
                "mining wave disappeared before admission publication",
            )
        })?;
        if wave.state != MiningWaveState::Admitting {
            return Err(distributed_error(
                DistributedResearchErrorCode::Conflict,
                "mining wave changed before admission publication",
            ));
        }
        wave.state = MiningWaveState::Published;
        wave.warehouse_batch_id = Some(warehouse_batch_id.clone());
        wave.updated_at = at;
        self.commit_journal_and_audits(
            lab,
            next,
            vec![PendingCoordinationAudit {
                kind: ResearchCoordinationAuditKind::AdmissionCommitted,
                wave_id: Some(id.clone()),
                worker_id: None,
                session_id: None,
                task_id: None,
                fencing_epoch: None,
                owner_ids: vec![warehouse_batch_id.as_str().to_string(), report_fingerprint],
                error: None,
            }],
        )?;
        Ok(summary)
    }
}
