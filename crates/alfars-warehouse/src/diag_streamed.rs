//! Bounded owner transport. Statistical mathematics stays in the parent module.
use super::*;

fn value_physical_bytes(value: &SimilarityValuePanel) -> Result<u64, DiagError> {
    // Charge complete physical slots in addition to the serialized live-size
    // estimate, which undercounts enum padding and sparse Option cells.
    add_bytes([
        live_bytes(value)?,
        bytes_for::<Option<f64>>(value.values.capacity())?,
        bytes_for::<bool>(value.participation.capacity())?,
        bytes_for::<TradingDate>(value.dates.capacity())?,
        bytes_for::<InstrumentId>(value.instruments.capacity())?,
    ])
}

fn binding_physical_bytes(binding: &StrictFactorTestBinding) -> Result<u64, DiagError> {
    add_bytes([
        live_bytes(binding)?,
        bytes_for::<Option<f64>>(binding.label.panel.values.capacity())?,
        bytes_for::<TradingDate>(binding.label.panel.dates.capacity())?,
        bytes_for::<InstrumentId>(binding.label.panel.instruments.capacity())?,
        bytes_for::<Option<alfars_diag::LabelMissingReason>>(
            binding.label.panel.missing.capacity(),
        )?,
    ])
}

pub(super) struct CompletionEvidence<'a> {
    pub resource_plan_fingerprint: &'a str,
    pub candidate_ordinal: u32,
    pub candidate_id: &'a FactorCandidateId,
    pub release_id: &'a FactorReleaseId,
    pub value_id: &'a FactorValueId,
    pub value_content_id: &'a FactorValueContentId,
    pub performance_id: Option<&'a PerformanceSnapshotId>,
    pub report_fingerprint: Option<&'a str>,
    pub binding_fingerprint: Option<&'a str>,
    pub phase_one_incomplete_fingerprint: Option<&'a str>,
    pub test_declaration_fingerprint: &'a str,
    pub attempt: &'a HypothesisAttempt,
    pub holdout_receipt_fingerprint: &'a str,
}

pub(super) trait CompletionTransport {
    type Selected;
    fn evidence(&self) -> CompletionEvidence<'_>;
    fn validate_owner(&self) -> Result<(), DiagError>;
    fn select(&self, link: &CohortAttemptLink, plan: &str) -> Self::Selected;
}

impl CompletionTransport for W2HoldoutCompletion {
    type Selected = W2SelectedSimilarityCandidate;
    fn evidence(&self) -> CompletionEvidence<'_> {
        CompletionEvidence {
            resource_plan_fingerprint: &self.resource_plan_fingerprint,
            candidate_ordinal: self.candidate_ordinal,
            candidate_id: &self.candidate_id,
            release_id: &self.release_id,
            value_id: &self.value_id,
            value_content_id: &self.value.value_content_id,
            performance_id: Some(&self.performance_id),
            report_fingerprint: Some(&self.report_fingerprint),
            binding_fingerprint: Some(&self.binding_fingerprint),
            phase_one_incomplete_fingerprint: None,
            test_declaration_fingerprint: &self.test_declaration_fingerprint,
            attempt: &self.attempt,
            holdout_receipt_fingerprint: &self.holdout_receipt_fingerprint,
        }
    }
    fn validate_owner(&self) -> Result<(), DiagError> {
        self.strict_binding.validate()?;
        validate_similarity_value(&self.value)
    }
    fn select(&self, link: &CohortAttemptLink, plan: &str) -> Self::Selected {
        W2SelectedSimilarityCandidate {
            resource_plan_fingerprint: plan.to_string(),
            candidate_id: self.candidate_id.clone(),
            attempt: self.attempt.clone(),
            value: self.value.clone(),
            strict_binding: self.strict_binding.clone(),
            finalized_link: link.clone(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct W2CompactCandidate {
    candidate: FactorCandidate,
    bound: W2CandidateResourceBound,
    attempt: HypothesisAttempt,
    metadata_bytes: u64,
    owner_bytes: u64,
    loader_bytes: u64,
}

impl W2CompactCandidate {
    pub fn with_retained_metadata_bound(mut self, bytes: u64) -> Result<Self, DiagError> {
        if bytes < self.metadata_bytes {
            return Err(DiagError::ResourceLimit);
        }
        self.metadata_bytes = bytes;
        Ok(self)
    }
    pub fn with_owner_loader_bound(mut self, bytes: u64) -> Result<Self, DiagError> {
        if bytes < self.loader_bytes {
            return Err(DiagError::ResourceLimit);
        }
        self.loader_bytes = bytes;
        Ok(self)
    }
    pub fn retained_metadata_bytes(&self) -> u64 {
        self.metadata_bytes
    }
    pub fn bound(&self) -> &W2CandidateResourceBound {
        &self.bound
    }
    pub fn candidate(&self) -> &FactorCandidate {
        &self.candidate
    }
    pub fn inference_declaration(&self) -> &InferenceDeclaration {
        &self.attempt.inference_declaration
    }
    pub fn into_publication_parts(self) -> (FactorCandidate, W2CandidateResourceBound) {
        // Calculation has finished. Moving these two owners drops the strict
        // report and attempt before publication builds its metadata batch.
        (self.candidate, self.bound)
    }
}

#[derive(Clone, Debug)]
pub struct W2CompactPeer {
    bound: W2PeerResourceBound,
    owner_bytes: u64,
    loader_bytes: u64,
}

impl W2CompactPeer {
    pub fn with_owner_loader_bound(mut self, bytes: u64) -> Result<Self, DiagError> {
        if bytes < self.loader_bytes {
            return Err(DiagError::ResourceLimit);
        }
        self.loader_bytes = bytes;
        Ok(self)
    }
    pub fn bound(&self) -> &W2PeerResourceBound {
        &self.bound
    }
}

#[derive(Clone, Debug)]
pub struct W2CompactCompletion {
    bound: W2CandidateResourceBound,
    attempt: HypothesisAttempt,
    resource_plan_fingerprint: String,
    holdout_receipt_fingerprint: String,
    owner_bytes: u64,
    loader_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct W2CompactSelected {
    completion: W2CompactCompletion,
    link: CohortAttemptLink,
}

impl CompletionTransport for W2CompactCompletion {
    type Selected = W2CompactSelected;
    fn evidence(&self) -> CompletionEvidence<'_> {
        CompletionEvidence {
            resource_plan_fingerprint: &self.resource_plan_fingerprint,
            candidate_ordinal: self.bound.candidate_ordinal,
            candidate_id: &self.bound.candidate_id,
            release_id: &self.bound.release_id,
            value_id: &self.bound.value_id,
            value_content_id: &self.bound.value_content_id,
            performance_id: self.bound.performance_id.as_ref(),
            report_fingerprint: self.bound.report_fingerprint.as_deref(),
            binding_fingerprint: self.bound.binding_fingerprint.as_deref(),
            phase_one_incomplete_fingerprint: self
                .bound
                .formation_incomplete
                .as_ref()
                .map(|owner| owner.owner_fingerprint.as_str()),
            test_declaration_fingerprint: &self.bound.test_declaration_fingerprint,
            attempt: &self.attempt,
            holdout_receipt_fingerprint: &self.holdout_receipt_fingerprint,
        }
    }
    fn validate_owner(&self) -> Result<(), DiagError> {
        self.attempt.validate()?;
        if self.attempt.id != self.bound.expected_attempt_id {
            return Err(DiagError::InvalidInput);
        }
        Ok(())
    }
    fn select(&self, link: &CohortAttemptLink, plan: &str) -> Self::Selected {
        debug_assert_eq!(plan, self.resource_plan_fingerprint);
        W2CompactSelected {
            completion: self.clone(),
            link: link.clone(),
        }
    }
}

pub fn compact_w2_candidate(
    family: &FactorFamily,
    ordinal: u32,
    input: &W2PotentialCandidateResourceInput<'_>,
) -> Result<W2CompactCandidate, DiagError> {
    family.validate()?;
    input
        .candidate
        .validate()
        .map_err(|_| DiagError::InvalidInput)?;
    input.report.validate()?;
    input.binding.validate()?;
    validate_similarity_value(input.value)?;
    let release = input
        .release
        .encode_canonical()
        .map_err(|_| DiagError::InvalidInput)?;
    if input.candidate.release_id != input.release.release.id
        || input.value_content_id != &input.value.value_content_id
        || input.value.research_scope_id != family.research_scope_id
        || input.binding.strict_report_fingerprint != input.report.deterministic_fingerprint
        || input.binding.factor_panel_fingerprint != input.value.factor_panel_fingerprint
        || input.binding.participation_mask_fingerprint
            != input.value.participation_mask_fingerprint
        || input.binding.label.panel.dates != input.value.dates
        || input.binding.label.panel.instruments != input.value.instruments
    {
        return Err(DiagError::InvalidInput);
    }
    let attempt = derive_holdout_attempt_from_bound(
        &family.id,
        input.value_content_id,
        input.report,
        input.binding,
    )?;
    let dated_rank_ic_count = match &input.report.rank_ic {
        EvidenceState::Evaluated { value } => checked_u64(value.series.len())?,
        _ => return Err(DiagError::InvalidInput),
    };
    let bound = W2CandidateResourceBound {
        candidate_ordinal: ordinal,
        candidate_id: input.candidate.id.clone(),
        definition_id: input.release.definition.id.clone(),
        release_id: input.release.release.id.clone(),
        evaluation_id: input.release.release.evaluation_id.clone(),
        release_input_fingerprint: hex_sha256(&release),
        value_id: input.value.value_id.clone(),
        value_content_id: input.value.value_content_id.clone(),
        performance_id: Some(input.value.performance_id.clone()),
        report_fingerprint: Some(input.report.deterministic_fingerprint.clone()),
        binding_fingerprint: Some(input.binding.deterministic_fingerprint.clone()),
        test_declaration_fingerprint: input.binding.test_declaration_fingerprint.clone(),
        expected_attempt_id: attempt.id.clone(),
        factor_panel_fingerprint: input.value.factor_panel_fingerprint.clone(),
        participation_mask_fingerprint: input.value.participation_mask_fingerprint.clone(),
        value_source_fingerprint: input.value.source_fingerprint.clone(),
        date_count: checked_u64(input.value.dates.len())?,
        instrument_count: checked_u64(input.value.instruments.len())?,
        value_cell_count: checked_u64(input.value.values.len())?,
        label_cell_count: checked_u64(input.binding.label.panel.values.len())?,
        dated_rank_ic_count,
        formation_incomplete: None,
    };
    let metadata_bytes = add_bytes([
        live_bytes(input.report)?,
        live_bytes(&bound)?,
        live_bytes(&attempt)?,
        live_bytes(&(
            input.candidate.format_version,
            &input.candidate.id,
            &input.candidate.release_id,
            &input.candidate.canonical_name,
            &input.candidate.sorted_tags,
        ))?,
    ])?;
    let owner_bytes = add_bytes([
        metadata_bytes,
        // Release bytes are temporary input to its authenticated fingerprint,
        // not retained cohort metadata. Reopening reloads the sealed owner.
        checked_u64(release.len())?,
        value_physical_bytes(input.value)?,
        binding_physical_bytes(input.binding)?,
    ])?;
    // The minimum grant covers an in-memory owner. Persistence loaders add
    // their authenticated wire/codec preflight through with_owner_loader_bound.
    let loader_bytes = owner_bytes;
    Ok(W2CompactCandidate {
        candidate: input.candidate.clone(),
        bound,
        attempt,
        metadata_bytes,
        owner_bytes,
        loader_bytes,
    })
}

pub trait W2FactorValueView: Serialize {
    fn stable_release_id(&self) -> Option<&str>;
    fn deterministic_fingerprint(&self) -> &str;
    fn stable_input_version(&self) -> &alfars_data::legacy::research::StablePanelVersion;
    fn lag_sessions(&self) -> u8;
    fn panel_wire(&self) -> &alfars_data::PanelWire;
    fn mask_fingerprint(&self) -> Option<String>;
    fn date_count(&self) -> usize;
    fn instrument_count(&self) -> usize;
    fn value_cell_count(&self) -> usize;
}

pub trait W2BacktestDeclarationView: Serialize {
    fn validate_declaration(&self) -> Result<(), DiagError>;
    fn final_holdout(
        &self,
    ) -> (
        alfars_core::time::TradingDate,
        alfars_core::time::TradingDate,
    );
    fn test_declaration_fingerprint_str(&self) -> Result<String, DiagError>;
}

pub struct W2FormationIncompleteInput<'a, F: W2FactorValueView, D: W2BacktestDeclarationView> {
    pub candidate_id: &'a FactorCandidateId,
    pub release: &'a FactorReleaseInput,
    pub value: &'a crate::storage::FactorValueManifest,
    pub factor: &'a F,
    pub label: &'a FactorLabelEvidence,
    pub declaration: &'a D,
    pub declaration_version: u16,
    pub proof: W2FormationIncompleteBound,
}

fn incomplete_owner_statistics<F: W2FactorValueView, D: W2BacktestDeclarationView>(
    family: &FactorFamily,
    ordinal: u32,
    input: W2FormationIncompleteInput<'_, F, D>,
) -> Result<(W2CandidateResourceBound, HypothesisAttempt, u64), DiagError> {
    family.validate()?;
    input
        .value
        .validate()
        .map_err(|_| DiagError::InvalidInput)?;
    input.label.validate()?;
    input.declaration.validate_declaration()?;
    if !matches!(input.declaration_version, 1 | 2) {
        return Err(DiagError::InvalidInput);
    }
    let operators = alfars_expr::OperatorRegistry::platform();
    if input
        .release
        .research_scope_id(&operators)
        .map_err(|_| DiagError::InvalidInput)?
        != family.research_scope_id
        || input.value.release_id.as_str() != input.release.release.id.as_str()
        || input.factor.stable_release_id() != Some(input.release.release.id.as_str())
        || input.factor.deterministic_fingerprint() != input.value.factor_value_fingerprint
        || input.factor.stable_input_version().calendar != input.label.source_input_version.calendar
        || input.factor.lag_sessions() != 1
    {
        return Err(DiagError::InvalidInput);
    }
    let measured =
        alfars_diag::factor_rank_ic_measurements(input.factor.panel_wire(), &input.label.panel)?;
    let (holdout_start, holdout_end) = input.declaration.final_holdout();
    let first = measured
        .series
        .partition_point(|point| point.date < holdout_start);
    let end = measured
        .series
        .partition_point(|point| point.date <= holdout_end);
    let points = &measured.series[first..end];
    let holdout_inference = holdout_inference_from_states(
        points,
        &input
            .factor
            .stable_input_version()
            .calendar
            .content_fingerprint,
        1,
        true,
        input.declaration_version == 2,
    )?;
    let declaration = input.declaration.test_declaration_fingerprint_str()?;
    let attempt = HypothesisAttempt::derive(
        family.id.clone(),
        input.value.content_id.clone(),
        input.label.source_payload_fingerprint.clone(),
        declaration.clone(),
        holdout_inference,
    )?;
    let release = input
        .release
        .encode_canonical()
        .map_err(|_| DiagError::InvalidInput)?;
    let bound = W2CandidateResourceBound {
        candidate_ordinal: ordinal,
        candidate_id: input.candidate_id.clone(),
        definition_id: input.release.definition.id.clone(),
        release_id: input.release.release.id.clone(),
        evaluation_id: input.release.release.evaluation_id.clone(),
        release_input_fingerprint: hex_sha256(&release),
        value_id: input.value.id.clone(),
        value_content_id: input.value.content_id.clone(),
        performance_id: None,
        report_fingerprint: None,
        binding_fingerprint: None,
        formation_incomplete: Some(input.proof),
        test_declaration_fingerprint: declaration,
        expected_attempt_id: attempt.id.clone(),
        factor_panel_fingerprint: input.factor.deterministic_fingerprint().into(),
        participation_mask_fingerprint: input
            .factor
            .mask_fingerprint()
            .ok_or(DiagError::InvalidInput)?,
        value_source_fingerprint: input.factor.deterministic_fingerprint().into(),
        date_count: checked_u64(input.factor.date_count())?,
        instrument_count: checked_u64(input.factor.instrument_count())?,
        value_cell_count: checked_u64(input.factor.value_cell_count())?,
        label_cell_count: checked_u64(input.label.panel.values.len())?,
        dated_rank_ic_count: checked_u64(measured.series.len())?,
    };
    bound.validate_provenance()?;
    let metadata_bytes = add_bytes([live_bytes(&bound)?, live_bytes(&attempt)?])?;
    let owner_bytes = add_bytes([
        metadata_bytes,
        checked_u64(release.len())?,
        live_bytes(input.factor)?,
        live_bytes(input.label)?,
        bytes_for::<Option<f64>>(input.factor.value_cell_count())?,
        bytes_for::<Option<f64>>(input.label.panel.values.len())?,
        bytes_for::<DatedRankIc>(measured.series.len())?,
        live_bytes(input.declaration)?,
    ])?;
    Ok((bound, attempt, owner_bytes))
}

pub fn compact_w2_formation_incomplete<F: W2FactorValueView, D: W2BacktestDeclarationView>(
    family: &FactorFamily,
    ordinal: u32,
    candidate: &FactorCandidate,
    input: W2FormationIncompleteInput<'_, F, D>,
) -> Result<W2CompactCandidate, DiagError> {
    candidate.validate().map_err(|_| DiagError::InvalidInput)?;
    if candidate.id != *input.candidate_id || candidate.release_id != input.release.release.id {
        return Err(DiagError::InvalidInput);
    }
    let (bound, attempt, base_owner_bytes) = incomplete_owner_statistics(family, ordinal, input)?;
    let metadata_bytes = add_bytes([
        live_bytes(candidate)?,
        live_bytes(&bound)?,
        live_bytes(&attempt)?,
    ])?;
    let owner_bytes = add_bytes([base_owner_bytes, live_bytes(candidate)?])?;
    Ok(W2CompactCandidate {
        candidate: candidate.clone(),
        bound,
        attempt,
        metadata_bytes,
        owner_bytes,
        loader_bytes: owner_bytes,
    })
}

pub struct W2ReplayedIncomplete {
    bound: W2CandidateResourceBound,
    attempt: HypothesisAttempt,
    owner_bytes: u64,
}

pub fn replay_w2_incomplete_owner<F: W2FactorValueView, D: W2BacktestDeclarationView>(
    family: &FactorFamily,
    expected: &W2CandidateResourceBound,
    input: W2FormationIncompleteInput<'_, F, D>,
) -> Result<W2ReplayedIncomplete, DiagError> {
    let (bound, attempt, owner_bytes) =
        incomplete_owner_statistics(family, expected.candidate_ordinal, input)?;
    if &bound != expected {
        return Err(DiagError::InvalidInput);
    }
    Ok(W2ReplayedIncomplete {
        bound,
        attempt,
        owner_bytes,
    })
}

pub fn replay_streamed_incomplete_holdout(
    execution: &mut W2ResourceExecution,
    owner: W2ReplayedIncomplete,
    loader_allocation_bytes: u64,
) -> Result<HoldoutAttemptOutput<W2CompactCompletion>, DiagError> {
    let W2ReplayedIncomplete {
        bound,
        attempt,
        owner_bytes,
    } = owner;
    let metadata_bytes = add_bytes([live_bytes(&bound)?, live_bytes(&attempt)?])?;
    derive_streamed_attempt(
        execution,
        &bound,
        &attempt,
        owner_bytes,
        loader_allocation_bytes,
        metadata_bytes,
    )
}

pub fn compact_w2_peer(
    family: &FactorFamily,
    input: &PeerSimilarityInput,
) -> Result<W2CompactPeer, DiagError> {
    let mut bounds = derive_peer_bounds(family, std::slice::from_ref(input))?;
    Ok(W2CompactPeer {
        bound: bounds.remove(0),
        owner_bytes: value_physical_bytes(&input.value)?,
        loader_bytes: value_physical_bytes(&input.value)?,
    })
}

pub struct W2StreamedCohortResourcePlanInput<'a> {
    pub family: &'a FactorFamily,
    pub family_alias: &'a FactorFamilyAlias,
    pub policy: &'a FactorFamilyPolicy,
    pub cohort: &'a FactorCohort,
    pub ordered_candidates: &'a [W2CompactCandidate],
    pub prior_attempts: &'a [HypothesisAttempt],
    pub prior_links: &'a [CohortAttemptLink],
    pub prior_out_of_sample_entries: &'a [OutOfSampleLedgerEntry],
    pub potential_peers: &'a [W2CompactPeer],
    pub reference_window: DateRange,
    pub inference_declaration: &'a InferenceDeclaration,
    pub max_task_allocation_bytes: u64,
    pub code_git_hash: &'a str,
}

pub fn w2_prior_ledger_live_bytes(
    attempts: &[HypothesisAttempt],
    links: &[CohortAttemptLink],
    out_of_sample: &[OutOfSampleLedgerEntry],
) -> Result<u64, DiagError> {
    add_bytes([
        live_bytes(attempts)?,
        live_bytes(links)?,
        live_bytes(out_of_sample)?,
    ])
}

pub fn plan_streamed_w2_cohort_resources(
    input: &W2StreamedCohortResourcePlanInput<'_>,
) -> Result<W2StatisticalResourcePlan, DiagError> {
    // Counting does not allocate owner trees or cloned rosters. Reject an
    // undersized grant before validators build their temporary indexes.
    let mut base = add_bytes([
        live_bytes(input.family)?,
        live_bytes(input.family_alias)?,
        live_bytes(input.policy)?,
        live_bytes(input.cohort)?,
        live_bytes(input.inference_declaration)?,
        live_bytes(input.code_git_hash)?,
        w2_prior_ledger_live_bytes(
            input.prior_attempts,
            input.prior_links,
            input.prior_out_of_sample_entries,
        )?,
        bytes_for::<W2CompactCandidate>(input.ordered_candidates.len())?,
        bytes_for::<W2CompactPeer>(input.potential_peers.len())?,
    ])?;
    for candidate in input.ordered_candidates {
        base = add_bytes([base, candidate.metadata_bytes])?;
    }
    for peer in input.potential_peers {
        base = add_bytes([base, live_bytes(&peer.bound)?])?;
    }
    let allocation = W2StreamedAllocationBound {
        retained_input_bytes: base,
        maximum_candidate_loader_bytes: input
            .ordered_candidates
            .iter()
            .map(|c| c.loader_bytes)
            .max()
            .unwrap_or(0),
        maximum_peer_loader_bytes: input
            .potential_peers
            .iter()
            .map(|p| p.loader_bytes)
            .max()
            .unwrap_or(0),
    };
    let roster_bytes = add_bytes([
        bytes_for::<W2CandidateResourceBound>(input.ordered_candidates.len())?,
        bytes_for::<W2PeerResourceBound>(input.potential_peers.len())?,
        bytes_for::<W2ExactAliasDeclaration>(input.ordered_candidates.len())?,
    ])?;
    if add_bytes([
        base,
        allocation.maximum_candidate_loader_bytes,
        allocation.maximum_peer_loader_bytes,
        roster_bytes,
    ])? > input.max_task_allocation_bytes
    {
        return Err(DiagError::ResourceLimit);
    }
    input.family.validate()?;
    input.family_alias.validate()?;
    input.policy.validate_shape()?;
    input.cohort.validate(input.family, input.policy)?;
    validate_canonical_text(input.code_git_hash)?;
    if input.family_alias.family_id != input.family.id
        || input.ordered_candidates.len() != input.cohort.ordered_candidate_ids.len()
        || input.reference_window.start() > input.reference_window.end()
        || input.inference_declaration.method.trim().is_empty()
    {
        return Err(DiagError::InvalidInput);
    }
    validate_prior_rosters(
        input.family,
        input.prior_attempts,
        input.prior_links,
        input.prior_out_of_sample_entries,
    )?;
    for (ordinal, candidate) in input.ordered_candidates.iter().enumerate() {
        if candidate.bound.candidate_ordinal as usize != ordinal
            || candidate.bound.candidate_id != input.cohort.ordered_candidate_ids[ordinal]
            || candidate.attempt.family_id != input.family.id
            || candidate.bound.test_declaration_fingerprint
                != input.cohort.test_declaration_fingerprint
        {
            return Err(DiagError::InvalidInput);
        }
    }
    for peer in input.potential_peers {
        if peer.bound.research_scope_id != input.family.research_scope_id {
            return Err(DiagError::InvalidInput);
        }
    }
    if input.potential_peers.windows(2).any(|pair| {
        (&pair[0].bound.release_id, &pair[0].bound.value_id)
            >= (&pair[1].bound.release_id, &pair[1].bound.value_id)
    }) {
        return Err(DiagError::InvalidInput);
    }
    // Output owners contain metadata only. The base bounds the largest
    // supplied owner/attempt, not their sum or a decoded market matrix.
    let wire_len = |len: usize| u64::try_from(len).map_err(|_| DiagError::ResourceLimit);
    let mut output_base = [
        wire_len(alfars_core::codec::wire::canonical_wire_len(input.family)?)?,
        wire_len(alfars_core::codec::wire::canonical_wire_len(
            input.family_alias,
        )?)?,
        wire_len(alfars_core::codec::wire::canonical_wire_len(input.policy)?)?,
        wire_len(alfars_core::codec::wire::canonical_wire_len(input.cohort)?)?,
        wire_len(alfars_core::codec::wire::canonical_wire_len(
            input.inference_declaration,
        )?)?,
        4096,
    ]
    .into_iter()
    .max()
    .ok_or(DiagError::InvalidInput)?;
    for attempt in input
        .ordered_candidates
        .iter()
        .map(|c| &c.attempt)
        .chain(input.prior_attempts)
    {
        output_base = output_base.max(wire_len(alfars_core::codec::wire::canonical_wire_len(
            attempt,
        )?)?);
    }
    let mut candidate_bounds = Vec::new();
    candidate_bounds
        .try_reserve_exact(input.ordered_candidates.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    candidate_bounds.extend(input.ordered_candidates.iter().map(|c| c.bound.clone()));
    let mut peer_bounds = Vec::new();
    peer_bounds
        .try_reserve_exact(input.potential_peers.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    peer_bounds.extend(input.potential_peers.iter().map(|p| p.bound.clone()));
    let aliases = derive_alias_declarations(
        &candidate_bounds,
        input.prior_attempts,
        input.prior_links,
        input.prior_out_of_sample_entries,
    )?;
    let ledger = derive_ledger_bound(
        input.prior_attempts,
        input.prior_links,
        input.prior_out_of_sample_entries,
    )?;
    build_resource_plan(
        input.family,
        input.family_alias,
        W2ResourceTrigger::Cohort {
            cohort_id: input.cohort.id.clone(),
            policy_id: input.policy.id.clone(),
            reference_window: input.reference_window,
            inference_declaration: input.inference_declaration.clone(),
        },
        candidate_bounds,
        peer_bounds,
        ledger,
        aliases,
        output_base,
        input.max_task_allocation_bytes,
        input.code_git_hash,
        "w2-statistical-memory-streamed-2",
        Some(allocation),
    )
}

pub fn derive_streamed_holdout_attempt(
    execution: &mut W2ResourceExecution,
    candidate: &W2CompactCandidate,
) -> Result<HoldoutAttemptOutput<W2CompactCompletion>, DiagError> {
    derive_streamed_attempt(
        execution,
        &candidate.bound,
        &candidate.attempt,
        candidate.owner_bytes,
        candidate.loader_bytes,
        candidate.metadata_bytes,
    )
}

fn derive_streamed_attempt(
    execution: &mut W2ResourceExecution,
    candidate_bound: &W2CandidateResourceBound,
    attempt: &HypothesisAttempt,
    owner_bytes: u64,
    loader_bytes: u64,
    metadata_bytes: u64,
) -> Result<HoldoutAttemptOutput<W2CompactCompletion>, DiagError> {
    if !is_streamed_memory_formula(&execution.plan.formula_version) {
        execution.poison();
        return Err(DiagError::InvalidInput);
    }
    let allocation = execution.begin_matching_stage(|stage| matches!(stage,
        W2StatisticalStage::HoldoutCandidate { candidate_id, .. } if candidate_id == &candidate_bound.candidate_id))?;
    let result = (|| {
        let bound = execution
            .plan
            .candidate_bounds
            .get(candidate_bound.candidate_ordinal as usize)
            .ok_or(DiagError::InvalidInput)?;
        if bound != candidate_bound || attempt.family_id != execution.plan.family_id {
            return Err(DiagError::InvalidInput);
        }
        let grants = execution
            .plan
            .streamed_allocation
            .as_ref()
            .ok_or(DiagError::InvalidInput)?;
        if loader_bytes > grants.maximum_candidate_loader_bytes
            || owner_bytes > loader_bytes
            || metadata_bytes > grants.retained_input_bytes
        {
            return Err(DiagError::ResourceLimit);
        }
        attempt.validate()?;
        let actual = bound.holdout_owner_fingerprint(&allocation.stage)?;
        let bound = bound.clone();
        let receipt = execution.finish_stage(allocation, actual)?;
        Ok(HoldoutAttemptOutput {
            completion: W2CompactCompletion {
                bound,
                attempt: attempt.clone(),
                owner_bytes,
                loader_bytes,
                resource_plan_fingerprint: execution.plan.deterministic_fingerprint.clone(),
                holdout_receipt_fingerprint: receipt.deterministic_fingerprint.clone(),
            },
            resource_receipt: receipt,
        })
    })();
    if result.is_err() {
        execution.poison();
    }
    result
}

pub fn test_streamed_factor_cohort(
    execution: &mut W2ResourceExecution,
    input: CohortTestInput<W2CompactCompletion>,
) -> Result<CohortTestOutput<W2CompactSelected>, DiagError> {
    if !is_streamed_memory_formula(&execution.plan.formula_version) {
        execution.poison();
        return Err(DiagError::InvalidInput);
    }
    let allocation = execution
        .begin_matching_stage(|stage| matches!(stage, W2StatisticalStage::CohortStatistics))?;
    let result = (|| {
        let (mut output, actual) = test_factor_cohort_inner(execution, input, &allocation)?;
        output.resource_receipt = execution.finish_stage(allocation, actual)?;
        execution.record_cohort_outputs(&output)?;
        Ok(output)
    })();
    if result.is_err() {
        execution.poison();
    }
    result
}

pub trait W2PhaseOneLoader {
    fn candidate(
        &self,
        id: &FactorCandidateId,
        max_allocation_bytes: u64,
    ) -> Result<(SimilarityValuePanel, StrictFactorTestBinding), DiagError>;
    fn peer(
        &self,
        id: &FactorValueId,
        max_allocation_bytes: u64,
    ) -> Result<SimilarityValuePanel, DiagError>;
}

pub fn replay_streamed_holdout_from_committed_bound(
    execution: &mut W2ResourceExecution,
    ordinal: u32,
    value: SimilarityValuePanel,
    report: &StrictFactorTestReport,
    binding: StrictFactorTestBinding,
    loader_allocation_bytes: u64,
) -> Result<HoldoutAttemptOutput<W2CompactCompletion>, DiagError> {
    if !is_streamed_memory_formula(&execution.plan.formula_version) {
        execution.poison();
        return Err(DiagError::InvalidInput);
    }
    let owner_bytes = add_bytes([
        value_physical_bytes(&value)?,
        binding_physical_bytes(&binding)?,
    ])?;
    let loader_bytes = owner_bytes;
    if loader_allocation_bytes < loader_bytes
        || execution
            .plan
            .streamed_allocation
            .as_ref()
            .is_none_or(|bound| loader_allocation_bytes > bound.maximum_candidate_loader_bytes)
    {
        execution.poison();
        return Err(DiagError::ResourceLimit);
    }
    let output = replay_holdout_owner(execution, ordinal, value, report, binding)?;
    let bound = execution.plan.candidate_bounds[ordinal as usize].clone();
    Ok(HoldoutAttemptOutput {
        completion: W2CompactCompletion {
            bound,
            attempt: output.completion.attempt,
            resource_plan_fingerprint: output.completion.resource_plan_fingerprint,
            holdout_receipt_fingerprint: output.completion.holdout_receipt_fingerprint,
            owner_bytes,
            loader_bytes: loader_allocation_bytes,
        },
        resource_receipt: output.resource_receipt,
    })
}

pub struct StreamedSimilarityInput {
    pub family: FactorFamily,
    pub cohort: FactorCohort,
    pub multiple_testing: MultipleTestingSnapshot,
    pub candidates: Vec<W2CompactSelected>,
    pub peers: Vec<W2CompactPeer>,
    pub reference_window: DateRange,
    pub inference_declaration: InferenceDeclaration,
    pub code_git_hash: String,
}

pub fn measure_streamed_factor_similarity(
    execution: &mut W2ResourceExecution,
    input: StreamedSimilarityInput,
    loader: &dyn W2PhaseOneLoader,
) -> Result<SimilarityMeasurementOutput, DiagError> {
    if !is_streamed_memory_formula(&execution.plan.formula_version) {
        execution.poison();
        return Err(DiagError::InvalidInput);
    }
    let allocation = execution
        .begin_matching_stage(|stage| matches!(stage, W2StatisticalStage::SimilarityMeasurement))?;
    let result = (|| {
        let plan = &execution.plan;
        let grants = plan
            .streamed_allocation
            .as_ref()
            .ok_or(DiagError::InvalidInput)?;
        input.family.validate()?;
        input.cohort.validate_shape()?;
        input.multiple_testing.validate_shape()?;
        let W2ResourceTrigger::Cohort {
            cohort_id,
            policy_id,
            reference_window,
            inference_declaration,
        } = &plan.trigger
        else {
            return Err(DiagError::InvalidInput);
        };
        let (has_selected, _) =
            plan.selected_new_representative_set_fingerprint(&input.multiple_testing)?;
        if !has_selected
            || input.family.id != plan.family_id
            || input.cohort.family_id != input.family.id
            || &input.cohort.id != cohort_id
            || &input.cohort.submitted_policy_id != policy_id
            || input.multiple_testing.family_id != input.family.id
            || input.multiple_testing.policy_id != input.cohort.submitted_policy_id
            || &input.reference_window != reference_window
            || &input.inference_declaration != inference_declaration
            || input.code_git_hash != plan.code_git_hash
            || input.peers.len() != plan.peer_bounds.len()
        {
            return Err(DiagError::InvalidInput);
        }
        for (peer, bound) in input.peers.iter().zip(&plan.peer_bounds) {
            if peer.bound != *bound {
                return Err(DiagError::InvalidInput);
            }
            if peer.loader_bytes > grants.maximum_peer_loader_bytes
                || peer.owner_bytes > peer.loader_bytes
            {
                return Err(DiagError::ResourceLimit);
            }
        }
        let expected = plan.candidate_bounds.iter().filter(|bound| {
            !plan
                .alias_declarations
                .iter()
                .any(|alias| alias.candidate_ordinal == bound.candidate_ordinal)
                && input
                    .multiple_testing
                    .hypotheses
                    .iter()
                    .any(|h| h.selected && h.attempt_id == bound.expected_attempt_id)
        });
        let mut selected = input.candidates.iter();
        for bound in expected {
            let candidate = selected.next().ok_or(DiagError::InvalidInput)?;
            candidate.completion.validate_owner()?;
            if candidate.completion.loader_bytes > grants.maximum_candidate_loader_bytes
                || candidate.completion.owner_bytes > candidate.completion.loader_bytes
            {
                return Err(DiagError::ResourceLimit);
            }
            candidate.link.validate()?;
            if candidate.completion.bound != *bound
                || candidate.completion.resource_plan_fingerprint != plan.deterministic_fingerprint
                || candidate.link.cohort_id != input.cohort.id
                || candidate.link.candidate_id != bound.candidate_id
                || candidate.link.attempt_id != bound.expected_attempt_id
                || candidate.link.value_id != bound.value_id
                || candidate.link.exact_alias_basis.is_some()
            {
                return Err(DiagError::InvalidInput);
            }
        }
        if selected.next().is_some() {
            return Err(DiagError::InvalidInput);
        }
        let capacity = input
            .candidates
            .len()
            .checked_mul(input.peers.len())
            .and_then(|n| n.checked_mul(SIMILARITY_METHOD_COUNT))
            .ok_or(DiagError::ResourceLimit)?;
        let mut pairs = Vec::new();
        pairs
            .try_reserve_exact(capacity)
            .map_err(|_| DiagError::ResourceLimit)?;
        for selected in &input.candidates {
            let bound = &selected.completion.bound;
            let budget = selected.completion.loader_bytes;
            if budget > allocation.allocation_budget_bytes {
                return Err(DiagError::ResourceLimit);
            }
            let (value, strict_binding) = loader.candidate(&bound.candidate_id, budget)?;
            validate_similarity_value(&value)?;
            strict_binding.validate()?;
            if add_bytes([
                value_physical_bytes(&value)?,
                binding_physical_bytes(&strict_binding)?,
            ])? > selected.completion.owner_bytes
            {
                return Err(DiagError::ResourceLimit);
            }
            if value.value_id != bound.value_id
                || value.value_content_id != bound.value_content_id
                || Some(&value.performance_id) != bound.performance_id.as_ref()
                || value.research_scope_id != input.family.research_scope_id
                || value.factor_panel_fingerprint != bound.factor_panel_fingerprint
                || value.participation_mask_fingerprint != bound.participation_mask_fingerprint
                || value.source_fingerprint != bound.value_source_fingerprint
                || Some(strict_binding.deterministic_fingerprint.as_str())
                    != bound.binding_fingerprint.as_deref()
                || checked_u64(value.dates.len())? != bound.date_count
                || checked_u64(value.instruments.len())? != bound.instrument_count
                || checked_u64(value.values.len())? != bound.value_cell_count
                || checked_u64(strict_binding.label.panel.values.len())? != bound.label_cell_count
            {
                return Err(DiagError::InvalidInput);
            }
            let candidate = W2SelectedSimilarityCandidate {
                resource_plan_fingerprint: selected.completion.resource_plan_fingerprint.clone(),
                candidate_id: bound.candidate_id.clone(),
                attempt: selected.completion.attempt.clone(),
                value,
                strict_binding,
                finalized_link: selected.link.clone(),
            };
            for peer in &input.peers {
                let budget = peer.loader_bytes;
                if budget > allocation.allocation_budget_bytes {
                    return Err(DiagError::ResourceLimit);
                }
                let value = loader.peer(&peer.bound.value_id, budget)?;
                if value_physical_bytes(&value)? > peer.owner_bytes {
                    return Err(DiagError::ResourceLimit);
                }
                if value.value_id != peer.bound.value_id
                    || value.value_content_id != peer.bound.value_content_id
                    || value.performance_id != peer.bound.performance_id
                    || value.research_scope_id != peer.bound.research_scope_id
                    || value.source_fingerprint != peer.bound.value_source_fingerprint
                    || checked_u64(value.dates.len())? != peer.bound.date_count
                    || checked_u64(value.instruments.len())? != peer.bound.instrument_count
                    || checked_u64(value.values.len())? != peer.bound.value_cell_count
                {
                    return Err(DiagError::InvalidInput);
                }
                append_similarity_pairs(
                    &input.family,
                    &candidate,
                    &PeerSimilarityInput {
                        release_id: peer.bound.release_id.clone(),
                        value,
                    },
                    input.reference_window,
                    &input.inference_declaration,
                    &input.code_git_hash,
                    &mut pairs,
                )?;
            }
        }
        let measurement = SimilarityMeasurementSet::derive(
            input.family.id,
            input.cohort.id,
            input.multiple_testing.id,
            input.multiple_testing.deterministic_fingerprint,
            input.reference_window,
            pairs,
        )?;
        let actual = stage_actual_fingerprint(
            &allocation.stage,
            &[
                measurement.family_id.as_str(),
                measurement.cohort_id.as_str(),
                measurement.multiple_testing_snapshot_id.as_str(),
                &measurement.deterministic_fingerprint,
            ],
        )?;
        let resource_receipt = execution.finish_stage(allocation, actual)?;
        execution.record_similarity_output(&measurement)?;
        Ok(SimilarityMeasurementOutput {
            resource_receipt,
            measurement,
        })
    })();
    if result.is_err() {
        execution.poison();
    }
    result
}

#[cfg(test)]
pub fn factor_library_onboarding_streamed_cohort_parity(input: &W2CohortResourcePlanInput<'_>) {
    let candidates = input
        .ordered_potential_candidates
        .iter()
        .enumerate()
        .map(|(ordinal, owner)| compact_w2_candidate(input.family, ordinal as u32, owner).unwrap())
        .collect::<Vec<_>>();
    let peers = input
        .potential_peers
        .iter()
        .map(|p| compact_w2_peer(input.family, p).unwrap())
        .collect::<Vec<_>>();
    let streamed_input = W2StreamedCohortResourcePlanInput {
        family: input.family,
        family_alias: input.family_alias,
        policy: input.policy,
        cohort: input.cohort,
        ordered_candidates: &candidates,
        prior_attempts: input.prior_attempts,
        prior_links: input.prior_links,
        prior_out_of_sample_entries: input.prior_out_of_sample_entries,
        potential_peers: &peers,
        reference_window: input.reference_window,
        inference_declaration: input.inference_declaration,
        max_task_allocation_bytes: input.max_task_allocation_bytes,
        code_git_hash: input.code_git_hash,
    };
    let plan = plan_streamed_w2_cohort_resources(&streamed_input).unwrap();
    let eager_plan = plan_w2_cohort_resources(input).unwrap();
    assert!(eager_plan.streamed_allocation.is_none());
    assert!(
        !serde_json::to_value(&eager_plan)
            .unwrap()
            .as_object()
            .unwrap()
            .contains_key("streamed_allocation")
    );
    let old_bytes = eager_plan.encode_canonical().unwrap();
    assert_eq!(
        W2StatisticalResourcePlan::decode_canonical(&old_bytes)
            .unwrap()
            .encode_canonical()
            .unwrap(),
        old_bytes
    );
    let bytes = plan.encode_canonical().unwrap();
    assert_eq!(
        W2StatisticalResourcePlan::decode_canonical(&bytes).unwrap(),
        plan
    );
    let mut wrong_mode = eager_plan.clone();
    wrong_mode.streamed_allocation = plan.streamed_allocation.clone();
    wrong_mode.deterministic_fingerprint = wrong_mode.computed_fingerprint().unwrap();
    assert_eq!(wrong_mode.validate(), Err(DiagError::InvalidInput));
    let mut missing_bound = plan.clone();
    missing_bound.streamed_allocation = None;
    missing_bound.deterministic_fingerprint = missing_bound.computed_fingerprint().unwrap();
    assert_eq!(missing_bound.validate(), Err(DiagError::InvalidInput));
    let mut enlarged_execution = Arc::new(plan.clone()).begin_execution().unwrap();
    enlarged_execution
        .bind_cohort_owner_inputs(input.family, input.family_alias, input.policy, input.cohort)
        .unwrap();
    let oversized_owner = candidates[0]
        .clone()
        .with_owner_loader_bound(
            plan.streamed_allocation
                .as_ref()
                .unwrap()
                .maximum_candidate_loader_bytes
                + 1,
        )
        .unwrap();
    assert!(matches!(
        derive_streamed_holdout_attempt(&mut enlarged_execution, &oversized_owner),
        Err(DiagError::ResourceLimit)
    ));
    factor_library_onboarding_allocation_bound(&streamed_input, &plan);
    let mut streamed = Arc::new(plan).begin_execution().unwrap();
    let mut eager = Arc::new(eager_plan).begin_execution().unwrap();
    for execution in [&mut streamed, &mut eager] {
        execution
            .bind_cohort_owner_inputs(input.family, input.family_alias, input.policy, input.cohort)
            .unwrap();
    }
    let mut compact_completions = Vec::new();
    let mut eager_completions = Vec::new();
    for (ordinal, (candidate, owner)) in candidates
        .iter()
        .zip(input.ordered_potential_candidates)
        .enumerate()
    {
        if streamed
            .plan
            .requires_holdout(ordinal, &owner.candidate.id)
            .unwrap()
        {
            compact_completions.push(
                derive_streamed_holdout_attempt(&mut streamed, candidate)
                    .unwrap()
                    .completion,
            );
            eager_completions.push(
                derive_holdout_attempt(
                    &mut eager,
                    HoldoutAttemptInput {
                        candidate: owner.candidate.clone(),
                        value: owner.value.clone(),
                        report: owner.report,
                        binding: owner.binding.clone(),
                    },
                )
                .unwrap()
                .completion,
            );
        } else {
            streamed
                .skip_exact_alias_holdout(&owner.candidate.id)
                .unwrap();
            eager.skip_exact_alias_holdout(&owner.candidate.id).unwrap();
        }
    }
    let eager_result = test_factor_cohort(
        &mut eager,
        CohortTestInput {
            family: input.family.clone(),
            policy: input.policy.clone(),
            cohort: input.cohort.clone(),
            holdout_completions: eager_completions,
            prior_attempts: input.prior_attempts.to_vec(),
            prior_links: input.prior_links.to_vec(),
            prior_out_of_sample_entries: input.prior_out_of_sample_entries.to_vec(),
        },
    )
    .unwrap();
    let compact_result = test_streamed_factor_cohort(
        &mut streamed,
        CohortTestInput {
            family: input.family.clone(),
            policy: input.policy.clone(),
            cohort: input.cohort.clone(),
            holdout_completions: compact_completions,
            prior_attempts: input.prior_attempts.to_vec(),
            prior_links: input.prior_links.to_vec(),
            prior_out_of_sample_entries: input.prior_out_of_sample_entries.to_vec(),
        },
    )
    .unwrap();
    assert_eq!(eager_result.new_attempts, compact_result.new_attempts);
    assert_eq!(eager_result.finalized_links, compact_result.finalized_links);
    assert_eq!(
        eager_result.out_of_sample_entries,
        compact_result.out_of_sample_entries
    );
    assert_eq!(
        eager_result.multiple_testing,
        compact_result.multiple_testing
    );
    if !compact_result.selected_similarity_candidates.is_empty() {
        struct RealOwnerLoader<'a>(&'a W2CohortResourcePlanInput<'a>);
        impl W2PhaseOneLoader for RealOwnerLoader<'_> {
            fn candidate(
                &self,
                id: &FactorCandidateId,
                _: u64,
            ) -> Result<(SimilarityValuePanel, StrictFactorTestBinding), DiagError> {
                let owner = self
                    .0
                    .ordered_potential_candidates
                    .iter()
                    .find(|c| c.candidate.id == *id)
                    .ok_or(DiagError::InvalidInput)?;
                Ok((owner.value.clone(), owner.binding.clone()))
            }
            fn peer(&self, id: &FactorValueId, _: u64) -> Result<SimilarityValuePanel, DiagError> {
                self.0
                    .potential_peers
                    .iter()
                    .find(|p| p.value.value_id == *id)
                    .map(|p| p.value.clone())
                    .ok_or(DiagError::InvalidInput)
            }
        }
        let a = measure_factor_similarity(
            &mut eager,
            SimilarityInput {
                family: input.family.clone(),
                cohort: input.cohort.clone(),
                multiple_testing: eager_result.multiple_testing,
                candidates: eager_result.selected_similarity_candidates,
                peers: input.potential_peers.to_vec(),
                reference_window: input.reference_window,
                inference_declaration: input.inference_declaration.clone(),
                code_git_hash: input.code_git_hash.to_string(),
            },
        )
        .unwrap();
        let b = measure_streamed_factor_similarity(
            &mut streamed,
            StreamedSimilarityInput {
                family: input.family.clone(),
                cohort: input.cohort.clone(),
                multiple_testing: compact_result.multiple_testing,
                candidates: compact_result.selected_similarity_candidates,
                peers,
                reference_window: input.reference_window,
                inference_declaration: input.inference_declaration.clone(),
                code_git_hash: input.code_git_hash.to_string(),
            },
            &RealOwnerLoader(input),
        )
        .unwrap();
        assert_eq!(a.measurement, b.measurement);
    }
}

#[cfg(test)]
fn factor_library_onboarding_allocation_bound(
    input: &W2StreamedCohortResourcePlanInput<'_>,
    plan: &W2StatisticalResourcePlan,
) {
    assert_eq!(plan.formula_version, "w2-statistical-memory-streamed-2");
    plan.validate().unwrap();
    let peak = plan
        .stages
        .iter()
        .map(|s| s.planned_peak_bytes)
        .max()
        .unwrap();
    assert!(peak <= input.max_task_allocation_bytes);
    let exact = W2StreamedCohortResourcePlanInput {
        max_task_allocation_bytes: peak,
        ..*input
    };
    plan_streamed_w2_cohort_resources(&exact).unwrap();
    let below = W2StreamedCohortResourcePlanInput {
        max_task_allocation_bytes: peak - 1,
        ..*input
    };
    assert!(matches!(
        plan_streamed_w2_cohort_resources(&below),
        Err(DiagError::ResourceLimit)
    ));
}
