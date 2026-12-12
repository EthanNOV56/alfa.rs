//! Portable cached mining task execution and semantic payload validation
//! (Depth-2b module, ADR-021; `authority ⊥ task_exec`).

use std::io::Read;

use alfars_contracts::domain_ids::distributed::DistributedResearchErrorCode;
use alfars_data::legacy::research::MiningDataSnapshotId;
use alfars_lab::LabError;

use crate::error::{FORMAT_VERSION, distributed_error, hash_canonical, sha256_hex_bytes};
use crate::transfer::{
    ResearchTransferBlobDescriptor, ResearchTransferMediaType, ResearchTransferStore,
};
use crate::types::{
    ResearchSemanticOwnerKind, ResearchTaskCheckpoint, ResearchTaskEnvelope, ResearchTaskInputKind,
    ResearchTaskKind, ResearchTaskLease, ResearchTaskResult, ResearchWorkerCapability,
};

pub(crate) struct ExecutedResearchTask {
    pub(crate) checkpoint: ResearchTaskCheckpoint,
    pub(crate) checkpoint_bytes: Vec<u8>,
    pub(crate) result: ResearchTaskResult,
    pub(crate) result_bytes: Vec<u8>,
}

pub(crate) fn read_cached_blob(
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
        .open_blob(descriptor)?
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

pub(crate) fn execute_cached_research_task(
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
        sha256: sha256_hex_bytes(&checkpoint_bytes)?,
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
        sha256: sha256_hex_bytes(&result_bytes)?,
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

pub(crate) fn mine_semantic_task_fingerprint(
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

pub(crate) fn mine_payload_matches_envelope(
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
    let request_sha256 = sha256_hex_bytes(&request_bytes)?;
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
            owner.owner_id == request_fingerprint && owner.owner_sha256 == request_sha256
        }))
}

pub(crate) fn committed_mine_payload(
    transfer_store: &ResearchTransferStore,
    envelope: &ResearchTaskEnvelope,
) -> Result<alfars_mine::DistributedMineDiscoveryPayload, LabError> {
    let bytes = read_cached_blob(
        transfer_store,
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
