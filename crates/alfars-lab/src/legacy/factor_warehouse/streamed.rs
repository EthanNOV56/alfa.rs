//! CR-115 checkpoint transport for the existing Phase One owner validators.
use super::*;
use alfars_warehouse::WarehouseCheckpoint;
use alfars_warehouse::legacy::w2_diag::{
    StreamedSimilarityInput, W2CompactCandidate, W2CompactPeer, W2PhaseOneLoader,
    W2PotentialCandidateResourceInput, W2StreamedCohortResourcePlanInput, compact_w2_candidate,
    compact_w2_peer, derive_streamed_holdout_attempt, measure_streamed_factor_similarity,
    plan_streamed_w2_cohort_resources, replay_streamed_holdout_from_committed_bound,
    replay_streamed_incomplete_holdout, test_streamed_factor_cohort, w2_prior_ledger_live_bytes,
};

#[cfg(test)]
use alfars_warehouse::legacy::w2_diag::{
    append_family_owners, read_family_owners, read_semantic_owner_row, replay_w3_family_context,
};

pub(super) struct CohortPublicationCandidate {
    pub(super) candidate: FactorCandidate,
    pub(super) release: FactorReleaseInput,
    pub(super) value: W2CandidateResourceBound,
}

pub(super) struct CohortPublicationInput<'a> {
    pub(super) family: &'a FactorFamily,
    pub(super) family_alias: &'a FactorFamilyAlias,
    pub(super) policy: &'a FactorFamilyPolicy,
    pub(super) cohort: &'a FactorCohort,
    pub(super) ordered_potential_candidates: Vec<CohortPublicationCandidate>,
    pub(super) prior_attempts: &'a [HypothesisAttempt],
    pub(super) prior_links: &'a [CohortAttemptLink],
    pub(super) prior_out_of_sample_entries: &'a [OutOfSampleLedgerEntry],
}

impl<'a> CohortPublicationInput<'a> {
    pub(super) fn eager(
        input: &W2CohortResourcePlanInput<'a>,
        plan: &W2StatisticalResourcePlan,
    ) -> Result<Self, LabError> {
        if plan.candidate_bounds.len() != input.ordered_potential_candidates.len() {
            return Err(owner_error(
                "publication roster",
                "candidate count differs from plan",
            ));
        }
        let mut candidates = Vec::new();
        for (owner, bound) in input
            .ordered_potential_candidates
            .iter()
            .zip(&plan.candidate_bounds)
        {
            if owner.candidate.id != bound.candidate_id
                || owner.release.release.id != bound.release_id
                || owner.value.value_id != bound.value_id
                || Some(&owner.value.performance_id) != bound.performance_id.as_ref()
            {
                return Err(owner_error(
                    "publication roster",
                    "candidate identities differ from plan",
                ));
            }
            candidates.push(CohortPublicationCandidate {
                candidate: owner.candidate.clone(),
                release: owner.release.clone(),
                value: bound.clone(),
            });
        }
        Ok(Self {
            family: input.family,
            family_alias: input.family_alias,
            policy: input.policy,
            cohort: input.cohort,
            ordered_potential_candidates: candidates,
            prior_attempts: input.prior_attempts,
            prior_links: input.prior_links,
            prior_out_of_sample_entries: input.prior_out_of_sample_entries,
        })
    }
}

pub(super) struct PhaseOnePublication {
    pub(super) value_manifest: FactorValueManifest,
    pub(super) performance_snapshot: Option<PerformanceSnapshot>,
    pub(super) artifacts: Vec<PreparedArtifact>,
}

impl From<PreparedPhaseOneArtifacts> for PhaseOnePublication {
    fn from(owner: PreparedPhaseOneArtifacts) -> Self {
        Self {
            value_manifest: owner.value_manifest,
            performance_snapshot: Some(owner.performance_snapshot),
            artifacts: owner.artifacts,
        }
    }
}

impl From<PreparedIncompletePhaseOne> for PhaseOnePublication {
    fn from(owner: PreparedIncompletePhaseOne) -> Self {
        Self {
            value_manifest: owner.value_manifest,
            performance_snapshot: None,
            artifacts: owner.artifacts,
        }
    }
}

pub(super) fn phase_one_publication_bound(
    release: &FactorReleaseInput,
    artifacts: &[PreparedArtifact],
) -> Result<(u64, u64, Vec<WarehouseArtifactManifest>), LabError> {
    Ok((
        release
            .canonical_len()
            .map_err(|e| owner_error("publication release size", format!("{e:?}")))?,
        release
            .definition
            .canonical_len()
            .map_err(|e| owner_error("publication definition size", format!("{e:?}")))?,
        artifacts.iter().map(|a| a.manifest().clone()).collect(),
    ))
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct PhaseOneCheckpointState {
    format_version: u16,
    definition_id: String,
    candidate: FactorCandidate,
    ordered_artifact_ids: Vec<WarehouseArtifactId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    test_declaration_fingerprint: Option<String>,
}

const PHASE_ONE_ARTIFACTS: [(&str, &str); 7] = [
    ("factor-release-input", "factor-release-input-1"),
    ("factor-value-record", "factor-value-record-2"),
    ("factor-backtest-record", "serial-signed-factor-1"),
    ("strict-factor-test-report", "strict-factor-test-1"),
    ("strict-factor-test-binding", "strict-factor-test-binding-1"),
    ("factor-value-manifest", "factor-value-manifest-1"),
    ("performance-snapshot", "performance-snapshot-2"),
];

const INCOMPLETE_PHASE_ONE_ARTIFACTS: [(&str, &str); 5] = [
    ("factor-release-input", "factor-release-input-1"),
    ("factor-value-record", "factor-value-record-2"),
    ("factor-label-source", "factor-label-source.v3"),
    (
        "factor-formation-incomplete",
        "factor-formation-incomplete-1",
    ),
    ("factor-value-manifest", "factor-value-manifest-1"),
];

fn validate_checkpoint_state(
    head: &WarehouseCheckpoint,
    state: &PhaseOneCheckpointState,
) -> Result<(), LabError> {
    let version_matches = match (
        state.format_version,
        state.test_declaration_fingerprint.as_deref(),
    ) {
        (1, None) => head.state.semantic_version == "factor-onboarding-candidate-1",
        (version @ (2 | 3), Some(declaration)) => {
            head.state.semantic_version
                == if version == 2 {
                    "factor-onboarding-candidate-2"
                } else {
                    "factor-onboarding-candidate-3"
                }
                && declaration.len() == 64
                && declaration
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        }
        _ => false,
    };
    let expected_artifacts = if state.format_version == 3 {
        &INCOMPLETE_PHASE_ONE_ARTIFACTS[..]
    } else {
        &PHASE_ONE_ARTIFACTS[..]
    };
    if !version_matches
        || state.definition_id.is_empty()
        || state.ordered_artifact_ids.len() != expected_artifacts.len()
        || state
            .ordered_artifact_ids
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            != head
                .artifacts
                .iter()
                .map(|a| &a.id)
                .collect::<std::collections::BTreeSet<_>>()
    {
        return Err(owner_error(
            "checkpoint state",
            "invalid completion version or artifact set",
        ));
    }
    state
        .candidate
        .validate()
        .map_err(|e| owner_error("checkpoint candidate", format!("{e:?}")))?;
    for (id, (kind, version)) in state
        .ordered_artifact_ids
        .iter()
        .zip(expected_artifacts.iter().copied())
    {
        let manifest = head
            .artifacts
            .iter()
            .find(|m| &m.id == id)
            .ok_or_else(|| owner_error("checkpoint state", "completion manifest absent"))?;
        if manifest.artifact_kind != kind
            || !(manifest.semantic_version == version
                || (state.format_version == 3
                    && kind == "factor-formation-incomplete"
                    && manifest.semantic_version == "factor-formation-incomplete-2"))
            || (kind == "factor-release-input"
                && manifest.source_fingerprint != state.candidate.release_id.as_str())
        {
            return Err(owner_error(
                "checkpoint state",
                "completion artifact kind/version/source differs",
            ));
        }
    }
    Ok(())
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct PhaseOnePendingState {
    format_version: u16,
    definition_id: String,
    candidate: FactorCandidate,
    failed: bool,
    stage: String,
    last_cause: Option<String>,
}

fn pending_state(
    store: &FactorWarehouseStore,
    head: &WarehouseCheckpoint,
) -> Result<PhaseOnePendingState, LabError> {
    if head.state.artifact_kind != "factor-onboarding-pending"
        || head.state.semantic_version != "factor-onboarding-pending-1"
        || head.state.source_fingerprint != head.key.as_str()
        || !head.artifacts.is_empty()
    {
        return Err(owner_error("candidate progress", "pending owner mismatch"));
    }
    let bytes = read_checkpoint_bytes(
        store,
        head,
        &head.state,
        store.config().max_batch_metadata_bytes as u64,
    )?;
    let state: PhaseOnePendingState = serde_json::from_slice(&bytes)
        .map_err(|e| owner_error("candidate progress", e.to_string()))?;
    state
        .candidate
        .validate()
        .map_err(|e| owner_error("candidate progress", format!("{e:?}")))?;
    if state.format_version != 1
        || state.stage.is_empty()
        || (state.failed && state.last_cause.is_none())
        || serde_json::to_vec(&state)
            .map_err(|e| owner_error("candidate progress", e.to_string()))?
            != bytes
    {
        return Err(owner_error("candidate progress", "invalid pending state"));
    }
    Ok(state)
}

pub fn checkpoint_phase_one_progress(
    store: &FactorWarehouseStore,
    key: &WarehouseForeignId,
    definition_id: &str,
    candidate: &FactorCandidate,
    cause: Option<String>,
    context: &ArtifactWriteContext,
) -> Result<(), LabError> {
    let previous = store
        .checkpoint(key)
        .map_err(|e| owner_error("candidate progress", e.to_string()))?;
    let prior = previous
        .as_ref()
        .map(|head| pending_state(store, head))
        .transpose()?;
    if prior
        .as_ref()
        .is_some_and(|p| p.definition_id != definition_id || p.candidate != *candidate)
    {
        return Err(owner_error(
            "candidate progress",
            "candidate identity changed",
        ));
    }
    let state = PhaseOnePendingState {
        format_version: 1,
        definition_id: definition_id.into(),
        candidate: candidate.clone(),
        failed: cause.is_some(),
        stage: "phase_one".into(),
        last_cause: cause.or_else(|| prior.and_then(|p| p.last_cause)),
    };
    let bytes =
        serde_json::to_vec(&state).map_err(|e| owner_error("candidate progress", e.to_string()))?;
    let artifact = store
        .put_artifact(
            &BytesArtifactEncoder {
                kind: "factor-onboarding-pending",
                semantic_version: "factor-onboarding-pending-1",
                source_fingerprint: key.as_str(),
                bytes: &bytes,
            },
            context,
        )
        .map_err(|e| owner_error("candidate progress", e.to_string()))?;
    store
        .save_checkpoint(
            key,
            previous
                .as_ref()
                .map(|p| p.deterministic_fingerprint.as_str()),
            &artifact,
            &[],
        )
        .map_err(|e| owner_error("candidate progress", e.to_string()))?;
    Ok(())
}

pub fn checkpoint_phase_one_failure(
    store: &FactorWarehouseStore,
    key: &WarehouseForeignId,
) -> Result<Option<(FactorCandidateId, String, String)>, LabError> {
    let Some(head) = store
        .checkpoint(key)
        .map_err(|e| owner_error("candidate progress", e.to_string()))?
    else {
        return Ok(None);
    };
    if head.state.artifact_kind != "factor-onboarding-pending" {
        return Ok(None);
    }
    let state = pending_state(store, &head)?;
    Ok(state
        .last_cause
        .map(|cause| (state.candidate.id, state.stage, cause)))
}

pub fn checkpoint_phase_one(
    store: &FactorWarehouseStore,
    key: &WarehouseForeignId,
    definition_id: &str,
    candidate: &FactorCandidate,
    owner: &PreparedPhaseOneArtifacts,
    context: &ArtifactWriteContext,
) -> Result<WarehouseCheckpoint, LabError> {
    candidate
        .validate()
        .map_err(|e| owner_error("checkpoint candidate", format!("{e:?}")))?;
    if candidate.release_id.as_str() != owner.value_manifest.release_id.as_str() {
        return Err(owner_error(
            "checkpoint candidate",
            "release identity mismatch",
        ));
    }
    save_phase_one_checkpoint(
        store,
        key,
        definition_id,
        candidate,
        &owner.artifacts,
        &owner.strict_binding.test_declaration_fingerprint,
        2,
        context,
    )
}

pub fn checkpoint_incomplete_phase_one(
    store: &FactorWarehouseStore,
    key: &WarehouseForeignId,
    definition_id: &str,
    candidate: &FactorCandidate,
    owner: &PreparedIncompletePhaseOne,
    context: &ArtifactWriteContext,
) -> Result<WarehouseCheckpoint, LabError> {
    candidate
        .validate()
        .map_err(|e| owner_error("incomplete checkpoint candidate", format!("{e:?}")))?;
    if candidate.release_id.as_str() != owner.value_manifest.release_id.as_str() {
        return Err(owner_error(
            "incomplete checkpoint",
            "candidate/release mismatch",
        ));
    }
    save_phase_one_checkpoint(
        store,
        key,
        definition_id,
        candidate,
        &owner.artifacts,
        &owner.record.test_declaration()?,
        3,
        context,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "Legacy streamed W2 phase-one checkpoint writer threads store, lease, and artifact metadata"
)]
fn save_phase_one_checkpoint(
    store: &FactorWarehouseStore,
    key: &WarehouseForeignId,
    definition_id: &str,
    candidate: &FactorCandidate,
    artifacts: &[PreparedArtifact],
    declaration: &str,
    format_version: u16,
    context: &ArtifactWriteContext,
) -> Result<WarehouseCheckpoint, LabError> {
    let previous = store
        .checkpoint(key)
        .map_err(|e| owner_error("checkpoint save", e.to_string()))?;
    // Preserve an existing v1 completion on an exact lost-acknowledgement retry.
    // The save CAS below rejects any different state or artifact owner.
    let legacy = format_version == 2
        && previous.as_ref().is_some_and(|head| {
            head.state.artifact_kind == "factor-onboarding-candidate"
                && head.state.semantic_version == "factor-onboarding-candidate-1"
        });
    let state = PhaseOneCheckpointState {
        format_version: if legacy { 1 } else { format_version },
        definition_id: definition_id.to_string(),
        candidate: candidate.clone(),
        ordered_artifact_ids: artifacts.iter().map(|a| a.id().clone()).collect(),
        test_declaration_fingerprint: (!legacy).then(|| declaration.to_string()),
    };
    let bytes =
        serde_json::to_vec(&state).map_err(|e| owner_error("checkpoint state", e.to_string()))?;
    let prepared = store
        .put_artifact(
            &BytesArtifactEncoder {
                kind: "factor-onboarding-candidate",
                semantic_version: if legacy {
                    "factor-onboarding-candidate-1"
                } else if format_version == 2 {
                    "factor-onboarding-candidate-2"
                } else {
                    "factor-onboarding-candidate-3"
                },
                source_fingerprint: key.as_str(),
                bytes: &bytes,
            },
            context,
        )
        .map_err(|e| owner_error("checkpoint state", e.to_string()))?;
    let predecessor = if let Some(head) = &previous {
        if head.state.artifact_kind == "factor-onboarding-pending" {
            let prior = pending_state(store, head)?;
            if prior.definition_id != definition_id || prior.candidate != *candidate {
                return Err(owner_error("checkpoint save", "pending candidate differs"));
            }
            Some(head.deterministic_fingerprint.as_str())
        } else {
            head.previous_fingerprint.as_deref()
        }
    } else {
        None
    };
    store
        .save_checkpoint(key, predecessor, &prepared, artifacts)
        .map_err(|e| owner_error("checkpoint save", e.to_string()))
}

fn read_checkpoint_bytes(
    store: &FactorWarehouseStore,
    checkpoint: &WarehouseCheckpoint,
    manifest: &WarehouseArtifactManifest,
    cap: u64,
) -> Result<Vec<u8>, LabError> {
    if manifest.total_uncompressed_bytes > cap {
        return Err(LabError::ResourceLimit {
            detail: "checkpoint owner exceeds allocation bound".into(),
        });
    }
    let mut reader = store
        .open_checkpoint_artifact(checkpoint, &manifest.id)
        .map_err(|e| owner_error("checkpoint read", e.to_string()))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(
            usize::try_from(manifest.total_uncompressed_bytes).map_err(|_| {
                LabError::ResourceLimit {
                    detail: "checkpoint length exceeds address space".into(),
                }
            })?,
        )
        .map_err(|_| LabError::ResourceLimit {
            detail: "checkpoint allocation failed".into(),
        })?;
    reader
        .read_to_end(&mut bytes)
        .map_err(|e| owner_error("checkpoint read", e.to_string()))?;
    Ok(bytes)
}

/// Compares regenerated canonical owner bytes against the authenticated
/// checkpoint reader without retaining another copy of a market matrix.
struct ExactOwnerWriter<R> {
    reader: R,
}
impl<R: Read> Write for ExactOwnerWriter<R> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let mut scratch = [0_u8; 8192];
        for chunk in bytes.chunks(scratch.len()) {
            self.reader.read_exact(&mut scratch[..chunk.len()])?;
            if &scratch[..chunk.len()] != chunk {
                return Err(std::io::Error::other("checkpoint canonical owner differs"));
            }
        }
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

pub struct ReopenedPhaseOne {
    pub definition_id: String,
    pub candidate: FactorCandidate,
    pub release: FactorReleaseInput,
    pub owner: PreparedPhaseOneArtifacts,
    pub loader_allocation_bytes: u64,
}

/// Read the authenticated completion declaration without loading its matrices.
/// Finalization rejoins the complete financial owners before publication.
pub fn checkpoint_phase_one_identity(
    store: &FactorWarehouseStore,
    key: &WarehouseForeignId,
) -> Result<Option<(String, FactorCandidate)>, LabError> {
    Ok(read_phase_one_checkpoint(store, key, u64::MAX)?
        .map(|(_, state)| (state.definition_id, state.candidate)))
}

fn read_phase_one_checkpoint(
    store: &FactorWarehouseStore,
    key: &WarehouseForeignId,
    max_allocation_bytes: u64,
) -> Result<Option<(WarehouseCheckpoint, PhaseOneCheckpointState)>, LabError> {
    let Some(head) = store
        .checkpoint(key)
        .map_err(|e| owner_error("checkpoint head", e.to_string()))?
    else {
        return Ok(None);
    };
    if head.state.artifact_kind == "factor-onboarding-pending" {
        pending_state(store, &head)?;
        return Ok(None);
    }
    if head.state.artifact_kind != "factor-onboarding-candidate"
        || head.state.source_fingerprint != key.as_str()
    {
        return Err(owner_error("checkpoint head", "completion owner mismatch"));
    }
    // Charge the actual sealed metadata, not the configured maximum: the latter
    // would invalidate previously admitted small-owner finalization grants.
    let head_bytes = serde_json::to_vec(&head)
        .map_err(|e| owner_error("checkpoint head", e.to_string()))?
        .len() as u64;
    let metadata_bound = head
        .state
        .total_uncompressed_bytes
        .checked_add(head_bytes)
        .and_then(|n| n.checked_mul(16))
        .and_then(|n| n.checked_add(2 * ARTIFACT_CHUNK_BYTES as u64))
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "completion metadata bound overflow".into(),
        })?;
    if metadata_bound > max_allocation_bytes {
        return Err(LabError::ResourceLimit {
            detail: format!("completion metadata requires {metadata_bound} bytes"),
        });
    }
    let bytes = read_checkpoint_bytes(
        store,
        &head,
        &head.state,
        store.config().max_batch_metadata_bytes as u64,
    )?;
    let state: PhaseOneCheckpointState = serde_json::from_slice(&bytes)
        .map_err(|e| owner_error("checkpoint state", e.to_string()))?;
    if serde_json::to_vec(&state).map_err(|e| owner_error("checkpoint state", e.to_string()))?
        != bytes
    {
        return Err(owner_error("checkpoint state", "noncanonical completion"));
    }
    validate_checkpoint_state(&head, &state)?;
    Ok(Some((head, state)))
}

/// Finished work only. Financial consumers must still reopen the complete owner.
pub fn checkpoint_phase_one_completion(
    store: &FactorWarehouseStore,
    key: &WarehouseForeignId,
    operators: &OperatorRegistry,
    max_allocation_bytes: u64,
) -> Result<Option<(String, FactorCandidate, String)>, LabError> {
    let Some((_, state)) = read_phase_one_checkpoint(store, key, max_allocation_bytes)? else {
        return Ok(None);
    };
    if let Some(declaration) = state.test_declaration_fingerprint {
        return Ok(Some((state.definition_id, state.candidate, declaration)));
    }
    let reopened = reopen_checkpoint_phase_one(store, key, operators, max_allocation_bytes)?;
    Ok(Some((
        reopened.definition_id,
        reopened.candidate,
        reopened
            .owner
            .strict_binding
            .test_declaration_fingerprint
            .clone(),
    )))
}

pub fn reopen_checkpoint_phase_one(
    store: &FactorWarehouseStore,
    key: &WarehouseForeignId,
    operators: &OperatorRegistry,
    max_allocation_bytes: u64,
) -> Result<ReopenedPhaseOne, LabError> {
    let (checkpoint, state) = read_phase_one_checkpoint(store, key, max_allocation_bytes)?
        .ok_or_else(|| owner_error("checkpoint head", "completed candidate is absent"))?;
    if state.format_version == 3 {
        return Err(owner_error(
            "checkpoint owner",
            "formation-incomplete owner is not a complete backtest",
        ));
    }
    let total = std::iter::once(&checkpoint.state)
        .chain(&checkpoint.artifacts)
        .try_fold(0_u64, |n, a| n.checked_add(a.total_uncompressed_bytes))
        .and_then(|n| n.checked_mul(12))
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "checkpoint decode bound overflow".into(),
        })?;
    // The existing validator simultaneously retains decoded owners, canonical
    // buffers, content-id scratch and the projected value panel. Account for
    // those before its first owner allocation, including two reader chunks.
    let mut peak = total
        .checked_add(2 * ARTIFACT_CHUNK_BYTES as u64)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "checkpoint reader bound overflow".into(),
        })?;
    if peak > max_allocation_bytes {
        return Err(LabError::ResourceLimit {
            detail: format!("checkpoint reopen requires {peak} bytes"),
        });
    }
    let mut manifests = Vec::new();
    for (id, (kind, _)) in state.ordered_artifact_ids.iter().zip(PHASE_ONE_ARTIFACTS) {
        let manifest = checkpoint
            .artifacts
            .iter()
            .find(|m| m.id == *id && m.artifact_kind == kind)
            .ok_or_else(|| owner_error("checkpoint state", "missing exact Phase One artifact"))?;
        manifests.push(manifest);
    }
    let release_bytes =
        read_checkpoint_bytes(store, &checkpoint, manifests[0], max_allocation_bytes)?;
    let release = FactorReleaseInput::decode_committed_canonical(&release_bytes, operators)
        .map_err(|e| owner_error("checkpoint release", format!("{e:?}")))?;
    if release.release.id != state.candidate.release_id {
        return Err(owner_error(
            "checkpoint release",
            "candidate/release mismatch",
        ));
    }
    let binding = read_checkpoint_bytes(store, &checkpoint, manifests[4], max_allocation_bytes)?;
    peak = peak
        .checked_add(
            u64::try_from(binding.len())
                .ok()
                .and_then(|bytes| bytes.checked_mul(4))
                .ok_or_else(|| LabError::ResourceLimit {
                    detail: "binding allocation bound overflow".into(),
                })?,
        )
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "binding allocation bound overflow".into(),
        })?;
    if peak > max_allocation_bytes {
        return Err(LabError::ResourceLimit {
            detail: format!("checkpoint decode requires {peak} bytes"),
        });
    }
    let factor = read_checkpoint_bytes(store, &checkpoint, manifests[1], max_allocation_bytes)?;
    let backtest = read_checkpoint_bytes(store, &checkpoint, manifests[2], max_allocation_bytes)?;
    let report = read_checkpoint_bytes(store, &checkpoint, manifests[3], max_allocation_bytes)?;
    let text = |bytes| {
        std::str::from_utf8(bytes)
            .map_err(|e: std::str::Utf8Error| owner_error("checkpoint UTF-8", e.to_string()))
    };
    let mut ordinal = 0;
    let owner = prepare_phase_one_artifacts_inner(
        &release,
        operators,
        text(&factor)?,
        None,
        text(&backtest)?,
        text(&report)?,
        &binding,
        &mut |encoder| {
            let manifest = manifests.get(ordinal).ok_or(PersistenceError::NotFound)?;
            if encoder.artifact_kind() != manifest.artifact_kind
                || encoder.semantic_version() != manifest.semantic_version
                || encoder.source_fingerprint() != manifest.source_fingerprint
            {
                return Err(PersistenceError::FingerprintMismatch);
            }
            let reader = store.open_checkpoint_artifact(&checkpoint, &manifest.id)?;
            let mut writer = ExactOwnerWriter { reader };
            encoder.encode_canonical(&mut writer)?;
            let mut extra = [0];
            if writer
                .reader
                .read(&mut extra)
                .map_err(|e| PersistenceError::Internal(e.to_string()))?
                != 0
            {
                return Err(PersistenceError::FingerprintMismatch);
            }
            ordinal += 1;
            store.reopen_checkpoint_artifact(&checkpoint, &manifest.id)
        },
    )?;
    if ordinal != 7 {
        return Err(owner_error(
            "checkpoint reopen",
            "incomplete owner validation",
        ));
    }
    if state
        .test_declaration_fingerprint
        .as_ref()
        .is_some_and(|declaration| {
            declaration != &owner.strict_binding.test_declaration_fingerprint
        })
    {
        return Err(owner_error(
            "checkpoint receipt",
            "declaration differs from financial owner",
        ));
    }
    Ok(ReopenedPhaseOne {
        definition_id: state.definition_id,
        candidate: state.candidate,
        release,
        owner,
        loader_allocation_bytes: peak,
    })
}

pub struct ReopenedIncompletePhaseOne {
    pub candidate: FactorCandidate,
    pub release: FactorReleaseInput,
    pub owner: PreparedIncompletePhaseOne,
    pub loader_allocation_bytes: u64,
}

pub fn reopen_incomplete_phase_one(
    store: &FactorWarehouseStore,
    key: &WarehouseForeignId,
    operators: &OperatorRegistry,
    cap: u64,
) -> Result<ReopenedIncompletePhaseOne, LabError> {
    let (checkpoint, state) = read_phase_one_checkpoint(store, key, cap)?
        .ok_or_else(|| owner_error("incomplete checkpoint", "completion absent"))?;
    if state.format_version != 3 {
        return Err(owner_error("incomplete checkpoint", "wrong owner variant"));
    }
    let retained = std::iter::once(&checkpoint.state)
        .chain(&checkpoint.artifacts)
        .try_fold(0_u64, |n, a| n.checked_add(a.total_uncompressed_bytes))
        .and_then(|n| n.checked_mul(12))
        .and_then(|n| n.checked_add(2 * ARTIFACT_CHUNK_BYTES as u64))
        .ok_or_else(finalization_limit)?;
    if retained > cap {
        return Err(finalization_limit());
    }
    let manifests: Vec<_> = state
        .ordered_artifact_ids
        .iter()
        .map(|id| {
            checkpoint
                .artifacts
                .iter()
                .find(|m| &m.id == id)
                .ok_or_else(|| owner_error("incomplete checkpoint", "artifact absent"))
        })
        .collect::<Result<_, _>>()?;
    let release_bytes = read_checkpoint_bytes(store, &checkpoint, manifests[0], cap)?;
    let release = FactorReleaseInput::decode_committed_canonical(&release_bytes, operators)
        .map_err(|e| owner_error("incomplete release", format!("{e:?}")))?;
    if release.release.id != state.candidate.release_id {
        return Err(owner_error(
            "incomplete release",
            "candidate/release mismatch",
        ));
    }
    let factor = read_checkpoint_bytes(store, &checkpoint, manifests[1], cap)?;
    let source = read_checkpoint_bytes(store, &checkpoint, manifests[2], cap)?;
    let record = read_checkpoint_bytes(store, &checkpoint, manifests[3], cap)?;
    let text = |bytes| {
        std::str::from_utf8(bytes)
            .map_err(|e: std::str::Utf8Error| owner_error("incomplete UTF-8", e.to_string()))
    };
    let inputs = [text(&factor)?, text(&source)?, text(&record)?];
    let peak = phase_one_packaging_allocation(inputs, retained, cap)?;
    let mut ordinal = 0;
    let owner = prepare_incomplete_phase_one(
        &release,
        operators,
        inputs[0],
        inputs[1],
        inputs[2],
        None,
        retained,
        cap,
        &mut |encoder| {
            let manifest = manifests.get(ordinal).ok_or(PersistenceError::NotFound)?;
            if encoder.artifact_kind() != manifest.artifact_kind
                || encoder.semantic_version() != manifest.semantic_version
                || encoder.source_fingerprint() != manifest.source_fingerprint
            {
                return Err(PersistenceError::FingerprintMismatch);
            }
            let reader = store.open_checkpoint_artifact(&checkpoint, &manifest.id)?;
            let mut writer = ExactOwnerWriter { reader };
            encoder.encode_canonical(&mut writer)?;
            let mut extra = [0];
            if writer
                .reader
                .read(&mut extra)
                .map_err(|e| PersistenceError::Internal(e.to_string()))?
                != 0
            {
                return Err(PersistenceError::FingerprintMismatch);
            }
            ordinal += 1;
            store.reopen_checkpoint_artifact(&checkpoint, &manifest.id)
        },
    )?;
    if ordinal != 5
        || state.test_declaration_fingerprint.as_deref() != Some(&owner.record.test_declaration()?)
    {
        return Err(owner_error(
            "incomplete checkpoint",
            "declaration or artifact roster differs",
        ));
    }
    Ok(ReopenedIncompletePhaseOne {
        candidate: state.candidate,
        release,
        owner,
        loader_allocation_bytes: peak,
    })
}

pub struct CheckpointCohortOwners {
    pub candidates: Vec<W2CompactCandidate>,
    publication: Vec<PhaseOnePublication>,
    releases: Vec<FactorReleaseInput>,
    keys: BTreeMap<FactorCandidateId, WarehouseForeignId>,
}

fn finalization_limit() -> LabError {
    LabError::ResourceLimit {
        detail: "retained finalization state exceeds allocation ceiling".into(),
    }
}

pub fn retained_owner_bytes<T: serde::Serialize + ?Sized>(value: &T) -> Result<u64, LabError> {
    let len = alfars_core::codec::wire::canonical_wire_len(value)
        .map_err(|e| diag_error("retained finalization allocation", e.into()))?;
    u64::try_from(len).map_err(|_| finalization_limit())
}

pub fn retained_vec_bytes<T: serde::Serialize>(value: &Vec<T>) -> Result<u64, LabError> {
    // The codec profile covers the logical owner shape; actual root capacity
    // also covers spare slots, including a Vec cleared between retries.
    let slots = value
        .capacity()
        .checked_mul(std::mem::size_of::<T>())
        .and_then(|bytes| bytes.checked_add(std::mem::size_of::<Vec<T>>()))
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or_else(finalization_limit)?;
    retained_owner_bytes(value)?
        .checked_add(slots)
        .ok_or_else(finalization_limit)
}

pub struct FinalizationGrants {
    pub checkpoint_bytes: u64,
    pub statistical_bytes: u64,
}

pub fn finalization_grants(
    total: u64,
    caller_bytes: u64,
    history: &ReplayedW3DecisionHistory,
    attempts: &Vec<HypothesisAttempt>,
    links: &Vec<CohortAttemptLink>,
    out_of_sample: &Vec<OutOfSampleLedgerEntry>,
) -> Result<FinalizationGrants, LabError> {
    let outside = [
        retained_vec_bytes(&history.factor_events)?,
        retained_vec_bytes(&history.family_events)?,
        retained_vec_bytes(&history.candidate_aliases)?,
    ]
    .into_iter()
    .try_fold(caller_bytes, u64::checked_add)
    .ok_or_else(finalization_limit)?;
    let prior = [
        retained_vec_bytes(attempts)?,
        retained_vec_bytes(links)?,
        retained_vec_bytes(out_of_sample)?,
    ]
    .into_iter()
    .try_fold(0_u64, u64::checked_add)
    .ok_or_else(finalization_limit)?;
    let w2_prior = w2_prior_ledger_live_bytes(attempts, links, out_of_sample)
        .map_err(|e| diag_error("W2 retained ledger allocation", e))?;
    // W2 already charges logical prior owners. Keep the codec/capacity
    // remainder outside it, rather than losing slack or charging it twice.
    let remainder = prior.checked_sub(w2_prior).ok_or_else(finalization_limit)?;
    let available = total.checked_sub(outside).ok_or_else(finalization_limit)?;
    let checkpoint_bytes = available
        .checked_sub(prior)
        .filter(|bytes| *bytes > 0)
        .ok_or_else(finalization_limit)?;
    let statistical_bytes = available
        .checked_sub(remainder)
        .filter(|bytes| *bytes > 0)
        .ok_or_else(finalization_limit)?;
    Ok(FinalizationGrants {
        checkpoint_bytes,
        statistical_bytes,
    })
}

#[test]
fn factor_library_onboarding_finalization_empty_history() {
    // A first cohort has real absence of ledger/history owners, not fabricated
    // observations. Empty Vec headers still participate in W2's live model.
    let history = ReplayedW3DecisionHistory {
        factor_events: Vec::new(),
        family_events: Vec::new(),
        candidate_aliases: Vec::new(),
    };
    let attempts = Vec::new();
    let links = Vec::new();
    let oos = Vec::new();
    let grant = |total| finalization_grants(total, 0, &history, &attempts, &links, &oos);
    let first = grant(1024).expect("empty prior ledgers fit a small grant");
    let charged_by_w2 =
        w2_prior_ledger_live_bytes(&attempts, &links, &oos).expect("empty ledger bytes"); // policy: allow-expect
    assert_eq!(
        first.statistical_bytes - first.checkpoint_bytes,
        charged_by_w2
    );
    assert!(first.statistical_bytes < 1024);
    let reserved = 1024 - first.checkpoint_bytes;
    assert_eq!(grant(reserved + 1).unwrap().checkpoint_bytes, 1);
    assert!(matches!(
        grant(reserved),
        Err(LabError::ResourceLimit { .. })
    ));
}

pub fn reopen_checkpoint_cohort(
    store: &FactorWarehouseStore,
    family: &FactorFamily,
    cohort: &FactorCohort,
    ordered_keys: &[WarehouseForeignId],
    operators: &OperatorRegistry,
    max_allocation_bytes: u64,
) -> Result<CheckpointCohortOwners, LabError> {
    if ordered_keys.len() != cohort.ordered_candidate_ids.len() {
        return Err(owner_error(
            "checkpoint cohort",
            "frozen roster count differs",
        ));
    }
    let mut result = CheckpointCohortOwners {
        candidates: Vec::new(),
        publication: Vec::new(),
        releases: Vec::new(),
        keys: BTreeMap::new(),
    };
    let mut retained = 0_u64;
    for (ordinal, (key, expected)) in ordered_keys
        .iter()
        .zip(&cohort.ordered_candidate_ids)
        .enumerate()
    {
        let remaining =
            max_allocation_bytes
                .checked_sub(retained)
                .ok_or_else(|| LabError::ResourceLimit {
                    detail: "checkpoint roster exceeds allocation ceiling".into(),
                })?;
        let (_, state) = read_phase_one_checkpoint(store, key, remaining)?
            .ok_or_else(|| owner_error("checkpoint cohort", "candidate absent"))?;
        let ordinal = u32::try_from(ordinal).map_err(|_| finalization_limit())?;
        let (candidate, release, publication, compact) = if state.format_version == 3 {
            let reopened = reopen_incomplete_phase_one(store, key, operators, remaining)?;
            let compact = reopened
                .owner
                .compact(family, ordinal, &reopened.candidate, &reopened.release)?
                .with_owner_loader_bound(reopened.loader_allocation_bytes)
                .map_err(|e| diag_error("incomplete loader bound", e))?;
            (
                reopened.candidate,
                reopened.release,
                PhaseOnePublication::from(reopened.owner),
                compact,
            )
        } else {
            let reopened = reopen_checkpoint_phase_one(store, key, operators, remaining)?;
            let compact = compact_w2_candidate(
                family,
                ordinal,
                &W2PotentialCandidateResourceInput {
                    candidate: &reopened.candidate,
                    release: &reopened.release,
                    value_content_id: &reopened.owner.value_manifest.content_id,
                    report: &reopened.owner.strict_report,
                    binding: &reopened.owner.strict_binding,
                    value: &reopened.owner.similarity_value,
                },
            )
            .and_then(|c| c.with_owner_loader_bound(reopened.loader_allocation_bytes))
            .map_err(|e| diag_error("checkpoint compact owner", e))?;
            (
                reopened.candidate,
                reopened.release,
                PhaseOnePublication::from(reopened.owner),
                compact,
            )
        };
        if candidate.id != *expected
            || compact.bound().test_declaration_fingerprint != cohort.test_declaration_fingerprint
        {
            return Err(owner_error(
                "checkpoint cohort",
                "candidate or declaration differs",
            ));
        }
        // Publication retains decoded release metadata, two small owner
        // manifests, artifact capabilities and key indexes, not market planes.
        // The codec-tree bound dominates these small typed metadata carriers;
        // a release also retains its parsed expression/contract structures.
        let mut extra = release
            .canonical_len()
            .map_err(|e| owner_error("release metadata bound", format!("{e:?}")))?
            .checked_mul(8)
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "release metadata size overflow".into(),
            })?;
        for bytes in [
            retained_owner_bytes(&publication.value_manifest),
            retained_owner_bytes(&publication.performance_snapshot),
        ] {
            extra = extra
                .checked_add(bytes?)
                .ok_or_else(|| LabError::ResourceLimit {
                    detail: "publication metadata size overflow".into(),
                })?;
        }
        for artifact in &publication.artifacts {
            extra = extra
                .checked_add(retained_owner_bytes(artifact.manifest())?)
                .ok_or_else(|| LabError::ResourceLimit {
                    detail: "artifact metadata size overflow".into(),
                })?;
        }
        extra = extra
            .checked_add(4096)
            .and_then(|bytes| bytes.checked_add(compact.retained_metadata_bytes()))
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "checkpoint metadata size overflow".into(),
            })?;
        let compact = compact
            .with_retained_metadata_bound(extra)
            .map_err(|e| diag_error("checkpoint retained bound", e))?;
        retained = retained
            .checked_add(compact.retained_metadata_bytes())
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "checkpoint metadata size overflow".into(),
            })?;
        if retained > max_allocation_bytes {
            return Err(LabError::ResourceLimit {
                detail: "checkpoint metadata exceeds ceiling".into(),
            });
        }
        result.keys.insert(candidate.id, key.clone());
        result.candidates.push(compact);
        result.releases.push(release);
        result.publication.push(publication);
    }
    Ok(result)
}

pub struct CheckpointCohortLoader<'a> {
    pub store: &'a FactorWarehouseStore,
    pub owners: &'a CheckpointCohortOwners,
    pub operators: &'a OperatorRegistry,
    pub peers: &'a [W2CompactPeer],
}

impl W2PhaseOneLoader for CheckpointCohortLoader<'_> {
    fn candidate(
        &self,
        id: &FactorCandidateId,
        max_allocation_bytes: u64,
    ) -> Result<(SimilarityValuePanel, StrictFactorTestBinding), alfars_diag::DiagError> {
        let key = self
            .owners
            .keys
            .get(id)
            .ok_or(alfars_diag::DiagError::InvalidInput)?;
        let reopened =
            reopen_checkpoint_phase_one(self.store, key, self.operators, max_allocation_bytes)
                .map_err(|error| match error {
                    LabError::ResourceLimit { .. } => alfars_diag::DiagError::ResourceLimit,
                    _ => alfars_diag::DiagError::InvalidInput,
                })?;
        if reopened.candidate.id != *id {
            return Err(alfars_diag::DiagError::InvalidInput);
        }
        Ok(reopened.owner.into_similarity_binding())
    }
    fn peer(
        &self,
        id: &FactorValueId,
        max_allocation_bytes: u64,
    ) -> Result<SimilarityValuePanel, alfars_diag::DiagError> {
        let bound = self
            .peers
            .iter()
            .map(|peer| peer.bound())
            .find(|p| p.value_id == *id)
            .ok_or(alfars_diag::DiagError::InvalidInput)?;
        preflight_committed_phase_one(
            self.store,
            &bound.value_id,
            &bound.performance_id,
            max_allocation_bytes,
        )
        .and_then(|_| replay_phase_one_peer_owner(self.store, bound))
        .map(|owner| owner.value)
        .map_err(loader_error)
    }
}

fn loader_error(error: LabError) -> alfars_diag::DiagError {
    match error {
        LabError::ResourceLimit { .. } => alfars_diag::DiagError::ResourceLimit,
        _ => alfars_diag::DiagError::InvalidInput,
    }
}

/// Inspect authenticated small manifests before opening any market payload.
fn preflight_committed_phase_one(
    store: &FactorWarehouseStore,
    value_id: &FactorValueId,
    performance_id: &PerformanceSnapshotId,
    cap: u64,
) -> Result<u64, LabError> {
    let value_bytes = read_semantic_owner(
        store,
        WarehouseEntityKind::ValueManifest,
        value_id.as_str(),
        "factor-value-manifest",
        "factor-value-manifest-1",
    )?;
    let value: FactorValueManifest = serde_json::from_slice(&value_bytes)
        .map_err(|e| owner_error("loader value manifest", e.to_string()))?;
    let performance_bytes = read_semantic_owner(
        store,
        WarehouseEntityKind::PerformanceSnapshot,
        performance_id.as_str(),
        "performance-snapshot",
        "performance-snapshot-2",
    )?;
    let performance: PerformanceSnapshot = serde_json::from_slice(&performance_bytes)
        .map_err(|e| owner_error("loader performance", e.to_string()))?;
    value
        .validate()
        .map_err(|e| owner_error("loader value manifest", e.to_string()))?;
    performance
        .validate()
        .map_err(|e| owner_error("loader performance", e.to_string()))?;
    if value.id != *value_id
        || performance.id != *performance_id
        || performance.value_id != *value_id
    {
        return Err(owner_error("loader manifests", "owner identity mismatch"));
    }
    let mut total = (value_bytes.len() as u64)
        .checked_add(performance_bytes.len() as u64)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "loader size overflow".into(),
        })?;
    for id in [
        &value.factor_value_artifact_id,
        &performance.backtest_artifact_id,
        &performance.strict_report_artifact_id,
        &performance.strict_binding_artifact_id,
    ] {
        let rows = committed_rows_for_identity(
            store,
            WarehouseEntityKind::ArtifactCommit,
            id.as_str(),
            "loader artifact preflight",
        )?;
        if rows.len() != 1 {
            return Err(owner_error(
                "loader manifest",
                "artifact absent or ambiguous",
            ));
        }
        let manifest: WarehouseArtifactManifest = serde_json::from_slice(&rows[0].payload)
            .map_err(|e| owner_error("loader artifact manifest", e.to_string()))?;
        manifest
            .validate()
            .map_err(|e| owner_error("loader artifact manifest", e.to_string()))?;
        if manifest.id != *id {
            return Err(owner_error("loader artifact manifest", "identity mismatch"));
        }
        total = total
            .checked_add(manifest.total_uncompressed_bytes)
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "loader size overflow".into(),
            })?;
    }
    let mut peak = total
        .checked_mul(12)
        .and_then(|n| n.checked_add(2 * ARTIFACT_CHUNK_BYTES as u64))
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "loader decode bound overflow".into(),
        })?;
    if peak > cap {
        return Err(LabError::ResourceLimit {
            detail: format!("committed owner requires {peak} bytes"),
        });
    }
    let binding = read_committed_artifact(
        store,
        &performance.strict_binding_artifact_id,
        "strict-factor-test-binding",
        "strict-factor-test-binding-1",
        Some(&performance.strict_binding_fingerprint),
    )?;
    peak = peak
        .checked_add(
            u64::try_from(binding.len())
                .ok()
                .and_then(|bytes| bytes.checked_mul(4))
                .ok_or_else(|| LabError::ResourceLimit {
                    detail: "binding allocation bound overflow".into(),
                })?,
        )
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "binding allocation bound overflow".into(),
        })?;
    if peak > cap {
        return Err(LabError::ResourceLimit {
            detail: format!("committed decode requires {peak} bytes"),
        });
    }
    Ok(peak)
}

struct CommittedCohortLoader<'a> {
    store: &'a FactorWarehouseStore,
    plan: &'a W2StatisticalResourcePlan,
    family: &'a FactorFamily,
}

impl W2PhaseOneLoader for CommittedCohortLoader<'_> {
    fn candidate(
        &self,
        id: &FactorCandidateId,
        cap: u64,
    ) -> Result<(SimilarityValuePanel, StrictFactorTestBinding), alfars_diag::DiagError> {
        let bound = self
            .plan
            .candidate_bounds
            .iter()
            .find(|b| b.candidate_id == *id)
            .ok_or(alfars_diag::DiagError::InvalidInput)?;
        preflight_committed_phase_one(
            self.store,
            &bound.value_id,
            bound.complete_provenance()?.0,
            cap,
        )
        .and_then(|_| {
            replay_phase_one_candidate_owner(
                self.store,
                bound,
                self.family.research_scope_id.clone(),
            )
        })
        .map(|owner| (owner.value, owner.binding))
        .map_err(loader_error)
    }
    fn peer(
        &self,
        id: &FactorValueId,
        cap: u64,
    ) -> Result<SimilarityValuePanel, alfars_diag::DiagError> {
        let bound = self
            .plan
            .peer_bounds
            .iter()
            .find(|b| b.value_id == *id)
            .ok_or(alfars_diag::DiagError::InvalidInput)?;
        preflight_committed_phase_one(self.store, &bound.value_id, &bound.performance_id, cap)
            .and_then(|_| replay_phase_one_peer_owner(self.store, bound))
            .map(|owner| owner.value)
            .map_err(loader_error)
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Legacy streamed W2 committed cohort replay preserves established multi-input signature"
)]
pub(super) fn recompute_streamed_committed_cohort(
    store: &FactorWarehouseStore,
    plan: &W2StatisticalResourcePlan,
    execution: &mut W2ResourceExecution,
    family: &FactorFamily,
    policy: &FactorFamilyPolicy,
    cohort: &FactorCohort,
    prior_attempts: &[HypothesisAttempt],
    prior_links: &[CohortAttemptLink],
    prior_oos: &[OutOfSampleLedgerEntry],
) -> Result<(CohortTestOutput, Option<SimilarityMeasurementSet>), LabError> {
    let grants = plan
        .streamed_allocation
        .as_ref()
        .ok_or_else(|| owner_error("streamed replay", "loader grants absent"))?;
    let mut completions = Vec::new();
    for bound in &plan.candidate_bounds {
        if bound.formation_incomplete.is_some() {
            let (owner, loader_bytes) = super::nonevaluable::replay_committed_incomplete(
                store,
                family,
                bound,
                grants.maximum_candidate_loader_bytes,
            )?;
            if plan
                .alias_declarations
                .iter()
                .any(|a| a.candidate_ordinal() == bound.candidate_ordinal)
            {
                execution
                    .skip_exact_alias_holdout(&bound.candidate_id)
                    .map_err(|e| diag_error("replay incomplete alias", e))?;
            } else {
                completions.push(
                    replay_streamed_incomplete_holdout(execution, owner, loader_bytes)
                        .map_err(|e| diag_error("replay incomplete holdout", e))?
                        .completion,
                );
            }
            continue;
        }
        let loader_bytes = preflight_committed_phase_one(
            store,
            &bound.value_id,
            bound
                .complete_provenance()
                .map_err(|e| diag_error("complete replay", e))?
                .0,
            grants.maximum_candidate_loader_bytes,
        )?;
        let owner =
            replay_phase_one_candidate_owner(store, bound, family.research_scope_id.clone())?;
        if plan
            .alias_declarations
            .iter()
            .any(|a| a.candidate_ordinal() == bound.candidate_ordinal)
        {
            execution
                .skip_exact_alias_holdout(&bound.candidate_id)
                .map_err(|e| diag_error("replay alias", e))?;
        } else {
            completions.push(
                replay_streamed_holdout_from_committed_bound(
                    execution,
                    bound.candidate_ordinal,
                    owner.value,
                    &owner.report,
                    owner.binding,
                    loader_bytes,
                )
                .map_err(|e| diag_error("streamed holdout replay", e))?
                .completion,
            );
        }
    }
    let output = test_streamed_factor_cohort(
        execution,
        CohortTestInput {
            family: family.clone(),
            policy: policy.clone(),
            cohort: cohort.clone(),
            holdout_completions: completions,
            prior_attempts: prior_attempts.to_vec(),
            prior_links: prior_links.to_vec(),
            prior_out_of_sample_entries: prior_oos.to_vec(),
        },
    )
    .map_err(|e| diag_error("streamed cohort replay", e))?;
    // Revalidate all declared peers, including when no candidate is selected.
    let mut peers = Vec::new();
    for bound in &plan.peer_bounds {
        let grant = preflight_committed_phase_one(
            store,
            &bound.value_id,
            &bound.performance_id,
            grants.maximum_peer_loader_bytes,
        )?;
        let owner = replay_phase_one_peer_owner(store, bound)?;
        let peer = compact_w2_peer(
            family,
            &PeerSimilarityInput {
                release_id: bound.release_id.clone(),
                value: owner.value,
            },
        )
        .and_then(|peer| peer.with_owner_loader_bound(grant))
        .map_err(|e| diag_error("replay peer", e))?;
        if peer.bound() != bound {
            return Err(owner_error("replay peer", "bound identity changed"));
        }
        peers.push(peer);
    }
    let similarity = if output.selected_similarity_candidates.is_empty() {
        execution
            .skip_no_selected_similarity(&output.multiple_testing)
            .map_err(|e| diag_error("replay similarity skip", e))?;
        None
    } else {
        let W2ResourceTrigger::Cohort {
            reference_window,
            inference_declaration,
            ..
        } = &plan.trigger
        else {
            return Err(owner_error("streamed replay", "cohort trigger absent"));
        };
        Some(
            measure_streamed_factor_similarity(
                execution,
                StreamedSimilarityInput {
                    family: family.clone(),
                    cohort: cohort.clone(),
                    multiple_testing: output.multiple_testing.clone(),
                    candidates: output.selected_similarity_candidates,
                    peers,
                    reference_window: *reference_window,
                    inference_declaration: inference_declaration.clone(),
                    code_git_hash: plan.code_git_hash.clone(),
                },
                &CommittedCohortLoader {
                    store,
                    plan,
                    family,
                },
            )
            .map_err(|e| diag_error("streamed similarity replay", e))?
            .measurement,
        )
    };
    Ok((
        CohortTestOutput {
            new_attempts: output.new_attempts,
            finalized_links: output.finalized_links,
            out_of_sample_entries: output.out_of_sample_entries,
            multiple_testing: output.multiple_testing,
            selected_similarity_candidates: Vec::new(),
            resource_receipt: output.resource_receipt,
        },
        similarity,
    ))
}

#[allow(
    clippy::too_many_arguments,
    reason = "Legacy streamed W2 checkpoint publisher preserves established public publication signature"
)]
pub fn publish_checkpoint_cohort(
    prepared: PreparedW2CohortRun,
    owners: CheckpointCohortOwners,
    family: &FactorFamily,
    family_alias: &FactorFamilyAlias,
    policy: &FactorFamilyPolicy,
    cohort: &FactorCohort,
    prior_attempts: &[HypothesisAttempt],
    prior_links: &[CohortAttemptLink],
    prior_out_of_sample_entries: &[OutOfSampleLedgerEntry],
    store: &FactorWarehouseStore,
    context: &ArtifactWriteContext,
    registry: &mut FactorRegistry,
    history: ReplayedW3DecisionHistory,
    actor: &str,
    reason: &str,
) -> Result<PublishedW2Run, LabError> {
    let (candidates, publication) = checkpoint_publication_parts(owners, &prepared.plan)?;
    let publication_input = CohortPublicationInput {
        family,
        family_alias,
        policy,
        cohort,
        ordered_potential_candidates: candidates,
        prior_attempts,
        prior_links,
        prior_out_of_sample_entries,
    };
    publish_and_apply_w3_cohort_owners(
        prepared,
        publication,
        publication_input,
        store,
        context,
        registry,
        history,
        actor,
        reason,
    )
}

fn checkpoint_publication_parts(
    owners: CheckpointCohortOwners,
    plan: &W2StatisticalResourcePlan,
) -> Result<(Vec<CohortPublicationCandidate>, Vec<PhaseOnePublication>), LabError> {
    let CheckpointCohortOwners {
        candidates: compact,
        publication,
        releases,
        keys,
    } = owners;
    drop(keys);
    if compact.len() != plan.candidate_bounds.len() || compact.len() != releases.len() {
        return Err(owner_error(
            "checkpoint publication",
            "incomplete owner roster",
        ));
    }
    let mut candidates = Vec::new();
    candidates
        .try_reserve_exact(compact.len())
        .map_err(|_| LabError::ResourceLimit {
            detail: "checkpoint publication allocation failed".into(),
        })?;
    for ((owner, release), bound) in compact
        .into_iter()
        .zip(releases)
        .zip(&plan.candidate_bounds)
    {
        if owner.bound() != bound
            || release.release.id != bound.release_id
            || owner.candidate().id != bound.candidate_id
            || owner.candidate().release_id != bound.release_id
        {
            return Err(owner_error(
                "checkpoint publication",
                "owner identity changed",
            ));
        }
        #[cfg(test)]
        let backing = (
            owner.candidate().canonical_name.as_ptr(),
            owner
                .bound()
                .report_fingerprint
                .as_ref()
                .map(|value| value.as_ptr()),
        );
        let (candidate, value) = owner.into_publication_parts();
        #[cfg(test)]
        {
            assert_eq!(candidate.canonical_name.as_ptr(), backing.0);
            assert_eq!(
                value
                    .report_fingerprint
                    .as_ref()
                    .map(|value| value.as_ptr()),
                backing.1
            );
        }
        candidates.push(CohortPublicationCandidate {
            candidate,
            release,
            value,
        });
    }
    Ok((candidates, publication))
}

pub fn prepare_streamed_w2_cohort_run(
    input: &W2StreamedCohortResourcePlanInput<'_>,
    owners: &CheckpointCohortOwners,
    loader: &dyn W2PhaseOneLoader,
    store: &FactorWarehouseStore,
    context: &ArtifactWriteContext,
) -> Result<PreparedW2CohortRun, LabError> {
    let plan =
        plan_streamed_w2_cohort_resources(input).map_err(|e| diag_error("streamed W2 plan", e))?;
    if owners.candidates.len() != input.ordered_candidates.len()
        || owners
            .candidates
            .iter()
            .zip(input.ordered_candidates)
            .any(|(a, b)| a.bound() != b.bound())
    {
        return Err(owner_error(
            "streamed publication",
            "checkpoint roster differs from input",
        ));
    }
    let bounds = owners
        .releases
        .iter()
        .zip(&owners.publication)
        .map(|(release, owner)| phase_one_publication_bound(release, &owner.artifacts))
        .collect::<Result<Vec<_>, _>>()?;
    preflight_w2_publication(&plan, bounds.into_iter(), store, context)?;
    let mut execution = Arc::new(plan.clone())
        .begin_execution()
        .map_err(|e| diag_error("streamed W2 execution", e))?;
    execution
        .bind_cohort_owner_inputs(input.family, input.family_alias, input.policy, input.cohort)
        .map_err(|e| diag_error("streamed W2 binding", e))?;
    let mut completions = Vec::new();
    completions
        .try_reserve_exact(input.ordered_candidates.len())
        .map_err(|_| LabError::ResourceLimit {
            detail: "streamed W2 completion allocation failed".into(),
        })?;
    for (ordinal, candidate) in input.ordered_candidates.iter().enumerate() {
        if plan
            .requires_holdout(ordinal, &candidate.candidate().id)
            .map_err(|e| diag_error("streamed W2 roster", e))?
        {
            completions.push(
                derive_streamed_holdout_attempt(&mut execution, candidate)
                    .map_err(|e| diag_error("streamed W2 holdout", e))?
                    .completion,
            );
        } else {
            execution
                .skip_exact_alias_holdout(&candidate.candidate().id)
                .map_err(|e| diag_error("streamed W2 alias", e))?;
        }
    }
    let output = test_streamed_factor_cohort(
        &mut execution,
        CohortTestInput {
            family: input.family.clone(),
            policy: input.policy.clone(),
            cohort: input.cohort.clone(),
            holdout_completions: completions,
            prior_attempts: input.prior_attempts.to_vec(),
            prior_links: input.prior_links.to_vec(),
            prior_out_of_sample_entries: input.prior_out_of_sample_entries.to_vec(),
        },
    )
    .map_err(|e| diag_error("streamed W2 cohort", e))?;
    let similarity = if output.selected_similarity_candidates.is_empty() {
        execution
            .skip_no_selected_similarity(&output.multiple_testing)
            .map_err(|e| diag_error("streamed W2 similarity skip", e))?;
        None
    } else {
        Some(
            measure_streamed_factor_similarity(
                &mut execution,
                StreamedSimilarityInput {
                    family: input.family.clone(),
                    cohort: input.cohort.clone(),
                    multiple_testing: output.multiple_testing.clone(),
                    candidates: output.selected_similarity_candidates,
                    peers: input.potential_peers.to_vec(),
                    reference_window: input.reference_window,
                    inference_declaration: input.inference_declaration.clone(),
                    code_git_hash: input.code_git_hash.to_string(),
                },
                loader,
            )
            .map_err(|e| diag_error("streamed W2 similarity", e))?
            .measurement,
        )
    };
    let output = CohortTestOutput {
        new_attempts: output.new_attempts,
        finalized_links: output.finalized_links,
        out_of_sample_entries: output.out_of_sample_entries,
        multiple_testing: output.multiple_testing,
        selected_similarity_candidates: Vec::new(),
        resource_receipt: output.resource_receipt,
    };
    finish_w2_cohort_run(
        input.family,
        input.family_alias,
        input.policy,
        input.cohort,
        input.code_git_hash,
        plan,
        execution,
        output,
        similarity,
        store,
        context,
    )
}

#[cfg(test)]
fn factor_library_onboarding_checkpoint_receipt_real(
    store: &FactorWarehouseStore,
    key: &WarehouseForeignId,
    owner: &PreparedPhaseOneArtifacts,
    operators: &OperatorRegistry,
    context: &ArtifactWriteContext,
    cap: u64,
) {
    use std::io::{Seek, SeekFrom};
    let (head, state) = read_phase_one_checkpoint(store, key, cap).unwrap().unwrap();
    assert_eq!(state.format_version, 2);
    let expected = Some((
        state.definition_id.clone(),
        state.candidate.clone(),
        owner.strict_binding.test_declaration_fingerprint.clone(),
    ));
    let started = std::time::Instant::now();
    assert_eq!(
        checkpoint_phase_one_completion(store, key, operators, cap).unwrap(),
        expected
    );
    let receipt_micros = started.elapsed().as_micros();
    assert!(matches!(
        checkpoint_phase_one_completion(store, key, operators, 1),
        Err(LabError::ResourceLimit { .. })
    ));
    let fresh = FactorWarehouseStore::open(store.config()).unwrap();
    assert_eq!(
        checkpoint_phase_one_completion(&fresh, key, operators, cap).unwrap(),
        expected
    );

    // Corrupt only transport metadata copied from the real owner.
    let mut malformed = state.clone();
    malformed.format_version = 3;
    assert!(validate_checkpoint_state(&head, &malformed).is_err());
    malformed = state.clone();
    malformed.test_declaration_fingerprint = None;
    assert!(validate_checkpoint_state(&head, &malformed).is_err());
    malformed = state.clone();
    malformed.ordered_artifact_ids.swap(0, 1);
    assert!(validate_checkpoint_state(&head, &malformed).is_err());
    malformed = state.clone();
    malformed.ordered_artifact_ids[0] = malformed.ordered_artifact_ids[1].clone();
    assert!(validate_checkpoint_state(&head, &malformed).is_err());
    malformed = state.clone();
    malformed.candidate = FactorCandidate::derive(
        state.candidate.release_id.clone(),
        "foreign presentation",
        vec![],
    )
    .unwrap();
    assert_ne!(malformed.candidate.id, state.candidate.id);
    // A valid different candidate still fails the frozen-candidate equality join.
    assert_ne!(
        Some((
            malformed.definition_id,
            malformed.candidate,
            malformed.test_declaration_fingerprint.unwrap()
        )),
        expected
    );

    let save_state = |key: &WarehouseForeignId, state: &PhaseOneCheckpointState, version| {
        let bytes = serde_json::to_vec(state).unwrap();
        let prepared = store
            .put_artifact(
                &BytesArtifactEncoder {
                    kind: "factor-onboarding-candidate",
                    semantic_version: version,
                    source_fingerprint: key.as_str(),
                    bytes: &bytes,
                },
                context,
            )
            .unwrap();
        store
            .save_checkpoint(key, None, &prepared, &owner.artifacts)
            .unwrap()
    };
    let legacy_key = WarehouseForeignId::parse(hash_bytes(b"genuine-v1-completion-retry")).unwrap();
    let mut legacy = state.clone();
    legacy.format_version = 1;
    legacy.test_declaration_fingerprint = None;
    let legacy_bytes = serde_json::to_vec(&legacy).unwrap();
    assert!(
        !std::str::from_utf8(&legacy_bytes)
            .unwrap()
            .contains("test_declaration_fingerprint")
    );
    let old = save_state(&legacy_key, &legacy, "factor-onboarding-candidate-1");
    assert_eq!(
        checkpoint_phase_one_completion(store, &legacy_key, operators, cap).unwrap(),
        expected
    );
    assert_eq!(
        checkpoint_phase_one(
            store,
            &legacy_key,
            &state.definition_id,
            &state.candidate,
            owner,
            context
        )
        .unwrap(),
        old
    );

    let wrong_key =
        WarehouseForeignId::parse(hash_bytes(b"genuine-mismatched-completion-receipt")).unwrap();
    let mut wrong = state.clone();
    wrong.test_declaration_fingerprint = Some("0".repeat(64));
    assert_ne!(
        wrong.test_declaration_fingerprint,
        state.test_declaration_fingerprint
    );
    save_state(&wrong_key, &wrong, "factor-onboarding-candidate-2");
    let error = reopen_checkpoint_phase_one(store, &wrong_key, operators, cap)
        .err()
        .expect("mismatched receipt must reject");
    assert!(format!("{error:?}").contains("declaration differs from financial owner"));

    // Prepared owners deliberately keep Windows files read-only. A copied store
    // models corruption after process restart, with no retained artifact handle.
    fn copy_store(from: &std::path::Path, to: &std::path::Path) {
        std::fs::create_dir_all(to).unwrap();
        for entry in std::fs::read_dir(from).unwrap() {
            let entry = entry.unwrap();
            let destination = to.join(entry.file_name());
            if entry.file_type().unwrap().is_dir() {
                copy_store(&entry.path(), &destination);
            } else {
                std::fs::copy(entry.path(), destination).unwrap();
            }
        }
    }
    let copy = tempfile::tempdir().unwrap();
    copy_store(&store.config().root, copy.path());
    let mut config = store.config().clone();
    config.root = copy.path().to_path_buf();
    let copied_store = FactorWarehouseStore::open(&config).unwrap();
    let id = state.ordered_artifact_ids[2].as_str();
    let path = config
        .root
        .join("objects/artifacts")
        .join(&id[..2])
        .join(format!("{id}.parquet"));
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    file.seek(SeekFrom::End(-1)).unwrap();
    let mut byte = [0_u8];
    file.read_exact(&mut byte).unwrap();
    file.seek(SeekFrom::End(-1)).unwrap();
    file.write_all(&[byte[0] ^ 1]).unwrap();
    file.sync_all().unwrap();
    drop(file);
    let compact = checkpoint_phase_one_completion(&copied_store, key, operators, cap);
    let corrupt = reopen_checkpoint_phase_one(&copied_store, key, operators, cap);
    let mut file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    file.seek(SeekFrom::End(-1)).unwrap();
    file.write_all(&byte).unwrap();
    file.sync_all().unwrap();
    drop(file);
    assert_eq!(compact.unwrap(), expected);
    assert!(
        corrupt.is_err(),
        "a receipt cannot authorize corrupt financial content"
    );
    println!(
        "REAL_RECEIPT v1/v2 exact joins; old retry retained; unknown/foreign/bounds/corrupt-owner rejection; compact_read_micros={receipt_micros}"
    );
}

#[cfg(test)]
pub fn factor_library_onboarding_real_checkpoint_restart(
    store: &FactorWarehouseStore,
    input: &W2CohortResourcePlanInput<'_>,
    owners: &[PreparedPhaseOneArtifacts],
    operators: &OperatorRegistry,
    context: &ArtifactWriteContext,
    registry: Option<&mut FactorRegistry>,
) {
    let owner = &owners[0];
    let candidate = &input.ordered_potential_candidates[0];
    let key =
        WarehouseForeignId::parse(hash_bytes(b"factor-library-real-checkpoint-parity")).unwrap();
    // Restart regression using the real candidate and owner products below.
    // Failure text is transport state, not fabricated financial observations.
    checkpoint_phase_one_progress(
        store,
        &key,
        candidate.release.definition.id.as_str(),
        candidate.candidate,
        None,
        context,
    )
    .unwrap();
    assert!(
        checkpoint_phase_one_identity(store, &key)
            .unwrap()
            .is_none()
    );
    assert!(checkpoint_phase_one_failure(store, &key).unwrap().is_none());
    assert!(super::onboarding::require_incomplete_checkpoint(store, &key).is_ok());
    checkpoint_phase_one_progress(
        store,
        &key,
        candidate.release.definition.id.as_str(),
        candidate.candidate,
        Some("interrupted before owner checkpoint".into()),
        context,
    )
    .unwrap();
    let restarted = FactorWarehouseStore::open(store.config()).unwrap();
    let failure = checkpoint_phase_one_failure(&restarted, &key).unwrap();
    assert_eq!(
        failure,
        Some((
            candidate.candidate.id.clone(),
            "phase_one".into(),
            "interrupted before owner checkpoint".into()
        ))
    );
    checkpoint_phase_one_progress(
        &restarted,
        &key,
        candidate.release.definition.id.as_str(),
        candidate.candidate,
        None,
        context,
    )
    .unwrap();
    assert_eq!(
        checkpoint_phase_one_failure(&restarted, &key).unwrap(),
        failure
    );
    assert!(
        checkpoint_phase_one_identity(&restarted, &key)
            .unwrap()
            .is_none()
    );
    let saved = checkpoint_phase_one(
        store,
        &key,
        candidate.release.definition.id.as_str(),
        candidate.candidate,
        owner,
        context,
    )
    .unwrap();
    assert!(checkpoint_phase_one_failure(store, &key).unwrap().is_none());
    assert_eq!(
        checkpoint_phase_one(
            store,
            &key,
            candidate.release.definition.id.as_str(),
            candidate.candidate,
            owner,
            context,
        )
        .unwrap(),
        saved,
        "retry after a lost completion acknowledgement is idempotent"
    );
    let reopened_store = FactorWarehouseStore::open(store.config()).unwrap();
    assert!(super::onboarding::require_incomplete_checkpoint(&reopened_store, &key).is_err());
    let reopened = reopen_checkpoint_phase_one(
        &reopened_store,
        &key,
        operators,
        input.max_task_allocation_bytes,
    )
    .unwrap();
    assert_eq!(reopened_store.checkpoint(&key).unwrap(), Some(saved));
    assert_eq!(reopened.candidate, *candidate.candidate);
    assert_eq!(
        checkpoint_phase_one_identity(&reopened_store, &key).unwrap(),
        Some((
            candidate.release.definition.id.as_str().into(),
            candidate.candidate.clone()
        ))
    );
    assert_eq!(
        reopened.definition_id,
        candidate.release.definition.id.as_str()
    );
    assert_eq!(reopened.owner.similarity_value, owner.similarity_value);
    assert_eq!(reopened.owner.strict_report, owner.strict_report);
    assert_eq!(reopened.owner.strict_binding, owner.strict_binding);
    assert_eq!(reopened.owner.value_manifest, owner.value_manifest);
    assert_eq!(
        reopened.owner.performance_snapshot,
        owner.performance_snapshot
    );
    assert_eq!(
        reopened.release.encode_canonical().unwrap(),
        candidate.release.encode_canonical().unwrap()
    );
    factor_library_onboarding_checkpoint_receipt_real(
        &reopened_store,
        &key,
        owner,
        operators,
        context,
        input.max_task_allocation_bytes,
    );
    let compact = compact_w2_candidate(
        input.family,
        0,
        &W2PotentialCandidateResourceInput {
            candidate: &reopened.candidate,
            release: &reopened.release,
            value_content_id: &reopened.owner.value_manifest.content_id,
            report: &reopened.owner.strict_report,
            binding: &reopened.owner.strict_binding,
            value: &reopened.owner.similarity_value,
        },
    )
    .unwrap();
    assert_eq!(
        compact.bound(),
        compact_w2_candidate(input.family, 0, candidate)
            .unwrap()
            .bound()
    );
    // The candidate runner and prepared warehouse capability share the same
    // real owners. Previously each candidate retained another matrix/report/
    // binding. Count only the actual duplicate matrix Vec capacities here.
    let old_duplicate = reopened.owner.similarity_value().clone();
    let duplicate_vector_bytes = old_duplicate.values.capacity()
        * std::mem::size_of::<Option<f64>>()
        + old_duplicate.participation.capacity() * std::mem::size_of::<bool>()
        + old_duplicate.dates.capacity() * std::mem::size_of::<alfars_core::time::TradingDate>()
        + old_duplicate.instruments.capacity()
            * std::mem::size_of::<alfars_core::ids::InstrumentId>();
    assert!(duplicate_vector_bytes > 0);
    let values_pointer = reopened.owner.similarity_value.values.as_ptr();
    let product = super::research::PhaseOneProduct::from_owner(
        reopened.release,
        reopened.candidate,
        reopened.owner,
    );
    assert!(Arc::ptr_eq(
        &product.value,
        &product.phase_one.similarity_value
    ));
    assert!(Arc::ptr_eq(
        &product.report,
        &product.phase_one.strict_report
    ));
    assert!(Arc::ptr_eq(
        &product.binding,
        &product.phase_one.strict_binding
    ));
    assert_eq!(product.value.as_ref(), candidate.value);
    assert_eq!(product.report.as_ref(), candidate.report);
    assert_eq!(product.binding.as_ref(), candidate.binding);
    let super::research::PhaseOneProduct {
        phase_one,
        value,
        report,
        binding,
        ..
    } = product;
    drop((value, report, binding));
    assert_eq!(Arc::strong_count(&phase_one.similarity_value), 1);
    assert_eq!(Arc::strong_count(&phase_one.strict_binding), 1);
    let (value, binding) = phase_one.into_similarity_binding();
    assert_eq!(value.values.as_ptr(), values_pointer);
    assert_eq!(value, old_duplicate);
    assert_eq!(&binding, candidate.binding);
    println!(
        "genuine Phase One owner sharing: removed {duplicate_vector_bytes} duplicate matrix vector bytes; excludes report/binding savings and other pipeline stages"
    );
    let Some(registry) = registry else { return };
    let mut keys = vec![key];
    for (candidate, owner) in input
        .ordered_potential_candidates
        .iter()
        .zip(owners)
        .skip(1)
    {
        let key = WarehouseForeignId::parse(hash_bytes(candidate.candidate.id.as_str().as_bytes()))
            .unwrap();
        checkpoint_phase_one(
            store,
            &key,
            candidate.release.definition.id.as_str(),
            candidate.candidate,
            owner,
            context,
        )
        .unwrap();
        keys.push(key);
    }
    let history = replay_w3_decision_history(&reopened_store, &input.family.id).unwrap();
    assert!(!history.factor_events.is_empty());
    assert!(!history.family_events.is_empty());
    assert!(!history.candidate_aliases.is_empty());
    let previous = replay_w3_family_context(&reopened_store, &history, &input.family.id)
        .unwrap()
        .unwrap();
    assert_eq!(previous.attempts, input.prior_attempts);
    assert_eq!(previous.links, input.prior_links);
    assert_eq!(
        previous.out_of_sample_entries,
        input.prior_out_of_sample_entries
    );
    let caller_bytes =
        retained_owner_bytes(&(input.family, input.family_alias, input.policy, input.cohort))
            .unwrap()
            .checked_add(retained_vec_bytes(&keys).unwrap())
            .unwrap();
    let grants_for = |total, caller| {
        finalization_grants(
            total,
            caller,
            &history,
            &previous.attempts,
            &previous.links,
            &previous.out_of_sample_entries,
        )
    };
    let grants = grants_for(input.max_task_allocation_bytes, caller_bytes).unwrap();
    let history_bytes = retained_vec_bytes(&history.factor_events).unwrap()
        + retained_vec_bytes(&history.family_events).unwrap()
        + retained_vec_bytes(&history.candidate_aliases).unwrap();
    let prior_bytes = retained_vec_bytes(&previous.attempts).unwrap()
        + retained_vec_bytes(&previous.links).unwrap()
        + retained_vec_bytes(&previous.out_of_sample_entries).unwrap();
    let w2_prior = w2_prior_ledger_live_bytes(
        &previous.attempts,
        &previous.links,
        &previous.out_of_sample_entries,
    )
    .unwrap();
    let reserved = caller_bytes + history_bytes + prior_bytes;
    assert!(prior_bytes > w2_prior);
    assert_eq!(
        grants.checkpoint_bytes,
        input.max_task_allocation_bytes - reserved
    );
    assert_eq!(grants.statistical_bytes, grants.checkpoint_bytes + w2_prior);
    assert!(grants.statistical_bytes < input.max_task_allocation_bytes);
    assert_eq!(
        grants_for(reserved + 1, caller_bytes)
            .unwrap()
            .checkpoint_bytes,
        1
    );
    assert!(matches!(
        grants_for(reserved, caller_bytes),
        Err(LabError::ResourceLimit { .. })
    ));
    assert!(matches!(
        grants_for(u64::MAX, u64::MAX),
        Err(LabError::ResourceLimit { .. })
    ));
    // Clearing genuine metadata retains its root allocation, just like a
    // cleared progress failure list on retry. It must not become a zero charge.
    let mut cleared = history.candidate_aliases.clone();
    let capacity_bytes = cleared.capacity() * std::mem::size_of::<(u64, FactorCandidate)>()
        + std::mem::size_of_val(&cleared);
    cleared.clear();
    assert_eq!(
        retained_vec_bytes(&cleared).unwrap() - retained_owner_bytes(&cleared).unwrap(),
        capacity_bytes as u64,
    );
    println!(
        "FINALIZATION_GRANTS total={} caller={caller_bytes} history={history_bytes} prior={prior_bytes} w2_prior={w2_prior} checkpoint={} statistical={}",
        input.max_task_allocation_bytes, grants.checkpoint_bytes, grants.statistical_bytes,
    );
    let checkpoint_owners = reopen_checkpoint_cohort(
        &reopened_store,
        input.family,
        input.cohort,
        &keys,
        operators,
        grants.checkpoint_bytes,
    )
    .unwrap();
    drop(keys);
    let mut peers = Vec::new();
    for peer in input.potential_peers {
        let bound = preflight_committed_phase_one(
            store,
            &peer.value.value_id,
            &peer.value.performance_id,
            input.max_task_allocation_bytes,
        )
        .unwrap();
        peers.push(
            compact_w2_peer(input.family, peer)
                .unwrap()
                .with_owner_loader_bound(bound)
                .unwrap(),
        );
    }
    let streamed = W2StreamedCohortResourcePlanInput {
        family: input.family,
        family_alias: input.family_alias,
        policy: input.policy,
        cohort: input.cohort,
        ordered_candidates: &checkpoint_owners.candidates,
        prior_attempts: &previous.attempts,
        prior_links: &previous.links,
        prior_out_of_sample_entries: &previous.out_of_sample_entries,
        potential_peers: &peers,
        reference_window: input.reference_window,
        inference_declaration: input.inference_declaration,
        max_task_allocation_bytes: grants.statistical_bytes,
        code_git_hash: input.code_git_hash,
    };
    let loader = CheckpointCohortLoader {
        store: &reopened_store,
        owners: &checkpoint_owners,
        operators,
        peers: &peers,
    };
    let prepared =
        prepare_streamed_w2_cohort_run(&streamed, &checkpoint_owners, &loader, store, context)
            .unwrap();
    let eager = prepare_w2_cohort_run(input, owners, store, context).unwrap();
    assert_eq!(
        prepared.plan.max_task_allocation_bytes,
        grants.statistical_bytes
    );
    assert_eq!(
        prepared.cohort_output.new_attempts,
        eager.cohort_output.new_attempts
    );
    assert_eq!(
        prepared.cohort_output.finalized_links,
        eager.cohort_output.finalized_links
    );
    assert_eq!(
        prepared.cohort_output.out_of_sample_entries,
        eager.cohort_output.out_of_sample_entries
    );
    assert_eq!(
        prepared.cohort_output.multiple_testing,
        eager.cohort_output.multiple_testing
    );
    assert_eq!(prepared.similarity, eager.similarity);
    for candidate in input.ordered_potential_candidates {
        registry
            .reserve_stable(candidate.release.clone(), operators)
            .unwrap();
    }
    let prior_event_count = history.factor_events.len();
    let published = publish_checkpoint_cohort(
        prepared,
        checkpoint_owners,
        input.family,
        input.family_alias,
        input.policy,
        input.cohort,
        &previous.attempts,
        &previous.links,
        &previous.out_of_sample_entries,
        store,
        context,
        registry,
        history,
        "alfars-test",
        "real resumable finalization after committed peer",
    )
    .unwrap();
    let fresh = FactorWarehouseStore::open(store.config()).unwrap();
    let replayed = replay_committed_w2_cohort_run(&fresh, &published.run_artifact_id).unwrap();
    assert_eq!(
        replayed.plan.max_task_allocation_bytes,
        grants.statistical_bytes
    );
    assert_eq!(replayed.attempts, eager.cohort_output.new_attempts);
    assert_eq!(replayed.links, eager.cohort_output.finalized_links);
    assert_eq!(
        replayed.out_of_sample_entries,
        eager.cohort_output.out_of_sample_entries
    );
    assert_eq!(
        replayed.multiple_testing,
        eager.cohort_output.multiple_testing
    );
    assert_eq!(replayed.similarity, eager.similarity);
    let mut committed_history = replay_w3_decision_history(&fresh, &input.family.id).unwrap();
    assert!(committed_history.factor_events.len() > prior_event_count);
    assert_eq!(committed_history.candidate_aliases.len(), 3);
    for candidate in input.ordered_potential_candidates {
        assert!(
            committed_history
                .candidate_aliases
                .iter()
                .any(|(sequence, alias)| { *sequence == 2 && alias == candidate.candidate })
        );
    }
    let committed = replay_w3_family_context(&fresh, &committed_history, &input.family.id)
        .unwrap()
        .unwrap();
    assert_eq!(committed.policy, *input.policy);
    assert_eq!(committed.attempts.len(), 2);
    assert_eq!(committed.links.len(), 3);
    assert_eq!(committed.out_of_sample_entries.len(), 2);

    // Exercise a nonempty submitted chain through the production extractor.
    // These are the genuine owners just reopened above, not generated events.
    let before = decision_history_snapshot(
        &committed_history.factor_events,
        &committed_history.family_events,
        &committed_history.candidate_aliases,
    );
    let submitted_release = &input.ordered_potential_candidates[0].release.release.id;
    let chain = take_release_decisions(&mut committed_history.factor_events, submitted_release);
    assert!(!chain.is_empty());
    assert!(
        chain
            .iter()
            .all(|event| &event.release_id == submitted_release)
    );
    assert!(
        committed_history
            .factor_events
            .iter()
            .all(|event| &event.release_id != submitted_release)
    );
    let moved_count = chain.len();
    committed_history.factor_events.extend(chain);
    assert_eq!(
        decision_history_snapshot(
            &committed_history.factor_events,
            &committed_history.family_events,
            &committed_history.candidate_aliases,
        ),
        before,
    );
    println!("W3_SUBMITTED_CHAIN_TRANSFER owners={moved_count}");

    let attempts = input
        .prior_attempts
        .iter()
        .chain(&replayed.attempts)
        .map(|owner| {
            (
                owner.id.as_str().to_string(),
                owner.encode_canonical().unwrap(),
            )
        })
        .collect();
    let links = input
        .prior_links
        .iter()
        .chain(&replayed.links)
        .map(|owner| {
            (
                owner.id.as_str().to_string(),
                owner.encode_canonical().unwrap(),
            )
        })
        .collect::<Vec<_>>();
    assert!(
        links.len() > 2,
        "real cohorts must cross the two-row page limit"
    );
    let oos = input
        .prior_out_of_sample_entries
        .iter()
        .chain(&replayed.out_of_sample_entries)
        .map(|owner| {
            (
                owner.id.as_str().to_string(),
                owner.encode_canonical().unwrap(),
            )
        })
        .collect();
    for (kind, artifact_kind, version, expected) in [
        (
            WarehouseEntityKind::HypothesisAttempt,
            "factor-hypothesis-attempt",
            "factor-hypothesis-attempt-1",
            attempts,
        ),
        (
            WarehouseEntityKind::CohortAttemptLink,
            "factor-cohort-attempt-link",
            "factor-cohort-attempt-link-1",
            links,
        ),
        (
            WarehouseEntityKind::OutOfSampleLedgerEntry,
            "factor-oos-ledger-entry",
            "factor-oos-ledger-entry-1",
            oos,
        ),
    ] {
        assert_family_ledger_replay(
            &fresh,
            &input.family.id,
            kind,
            artifact_kind,
            version,
            expected,
        );
    }
}

#[cfg(test)]
fn assert_family_ledger_replay(
    store: &FactorWarehouseStore,
    family: &HypothesisFamilyId,
    kind: WarehouseEntityKind,
    artifact_kind: &str,
    version: &str,
    mut expected: Vec<(String, Vec<u8>)>,
) {
    let mut genuine_row = None;
    let mut actual = read_family_owners(store, family, kind, 2, |row| {
        genuine_row.get_or_insert_with(|| row.clone());
        Ok((
            row.entity_id.clone(),
            read_semantic_owner_row(store, row, artifact_kind, version)?,
        ))
    })
    .unwrap();
    actual.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    expected.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    expected.dedup_by(|a, b| a.0 == b.0);
    assert_eq!(actual, expected);
    println!(
        "FAMILY_LEDGER_REPLAY kind={kind:?} owners={} page_limit=2",
        actual.len()
    );

    // Duplicate delivery uses an unchanged committed metadata row, not made-up
    // financial observations. A repeated ID on the next page must reject before
    // invoking another artifact decoder.
    let row = genuine_row.unwrap();
    let mut owners = Vec::new();
    let mut seen = BTreeSet::new();
    let mut decoded = 0;
    let mut decode = |row: &WarehouseRow| {
        decoded += 1;
        read_semantic_owner_row(store, row, artifact_kind, version)
    };
    append_family_owners(&mut owners, &mut seen, vec![row.clone()], &mut decode).unwrap();
    let error = append_family_owners(&mut owners, &mut seen, vec![row], &mut decode).unwrap_err();
    assert!(format!("{error:?}").contains("semantic owner is ambiguous"));
    assert_eq!(decoded, 1);
    assert_eq!(owners.len(), 1);
}
