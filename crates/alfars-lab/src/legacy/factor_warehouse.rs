//! Phase Two factor-warehouse orchestration seams.
//!
//! W1 only validates and prepares immutable Phase One owner payloads. It does
//! not rerun Expr, Executor, or Diag, and it cannot make staged bytes official;
//! the later cohort publisher must consume the private prepared capabilities in
//! one atomic warehouse batch.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Write};
use std::sync::Arc;

#[derive(Default)]
struct JsonLengthWriter {
    len: usize,
}

impl Write for JsonLengthWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.len = self
            .len
            .checked_add(bytes.len())
            .ok_or_else(|| std::io::Error::other("JSON length overflow"))?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn json_encoded_len<T: serde::Serialize + ?Sized>(value: &T) -> Result<usize, LabError> {
    let mut writer = JsonLengthWriter::default();
    serde_json::to_writer(&mut writer, value)
        .map_err(|error| owner_error("JSON length preflight", error.to_string()))?;
    Ok(writer.len)
}

use crate::Sha256Hasher;

use alfars_audit::{
    FactorDecisionEvent, FactorDecisionInput, FactorDecisionKind, FamilyDecisionEvent,
    FamilyDecisionInput, FamilyDecisionKind,
};
use alfars_contracts::domain_ids::expr::{
    FactorAdmissionDisposition, FactorAdmissionRejection, FactorAdmissionVerdict,
    FactorCandidateId, FactorDirection, FactorEvaluationId, FactorFreshness,
    FactorFreshnessVerdict, FactorLifecycle, FactorReleaseId, FactorResearchScopeId,
};
use alfars_contracts::market::missing::MissingReason;
use alfars_data::DatasetRegistry;
use alfars_diag::legacy::factor_evidence::{
    StrictFactorTestBinding, StrictFactorTestOutput, StrictFactorTestReport,
};
use alfars_expr::legacy::factor_warehouse::{
    CheckedFactorReleaseInput, FactorAliasProjection, FactorCandidate, FactorRelease,
    FactorReleaseInput, project_candidate_aliases,
};
use alfars_expr::legacy::registry::{
    CommittedAdmissionEvidence, CommittedAdmissionInput, CommittedMaintenanceEvidence,
    CommittedMaintenanceInput, CommittedMaintenanceTransition, FactorAdmissionEvidence,
    FactorRegistry,
};
use alfars_expr::{OperatorRegistry, parse_checked_program};
use alfars_persistence::PersistenceError;
use alfars_warehouse::legacy::w2_diag::{
    AdjustedHypothesis, CandidateAliasRowPayload, CohortAttemptLink, CohortTestInput,
    CohortTestOutput, FactorCohort, FactorFamily, FactorFamilyAlias, FactorFamilyPolicy,
    HoldoutAttemptInput, HypothesisAttempt, MultipleTestingSnapshot, OutOfSampleLedgerEntry,
    PeerSimilarityInput, PolicyRevisionTestInput, PowerEvidence, SimilarityInput,
    SimilarityMeasurementSet, SimilarityValuePanel, W2CandidateResourceBound,
    W2CohortResourcePlanInput, W2EvidenceArtifactRef, W2OwnerEncodingInput, W2PeerResourceBound,
    W2PolicyResourcePlanInput, W2PreparedOwnerEncoding, W2ResourceExecution, W2ResourceTrigger,
    W2StageOutcomeEvidence, W2StageReceipt, W2StageSkipReason, W2StatisticalResourcePlan,
    W2StatisticalRunInput, W2StatisticalRunRecord, W2StatisticalRunTrigger, W2StatisticalStage,
    committed_rows_for_identity as warehouse_committed_rows_for_identity,
    decode_factor_decision_row as warehouse_decode_factor_decision_row, derive_holdout_attempt,
    factor_decision_semantic_version as warehouse_factor_decision_semantic_version,
    measure_factor_similarity, plan_w2_cohort_resources, plan_w2_policy_resources,
    prepare_final_w2_statistical_run, prepare_next_w2_owner_encoding,
    read_committed_artifact as warehouse_read_committed_artifact,
    read_semantic_owner as warehouse_read_semantic_owner,
    read_unique_inline_owner as warehouse_read_unique_inline_owner,
    replay_holdout_from_committed_bound, replay_w3_decision_history, stage_actual_fingerprint,
    test_factor_cohort, test_factor_policy_revision,
};
pub use alfars_warehouse::legacy::w2_diag::{ReplayedW3DecisionHistory, ReplayedW3FamilyContext};
use alfars_warehouse::{
    ARTIFACT_CHUNK_BYTES, ArtifactWriteContext, BytesArtifactEncoder, CanonicalArtifactEncoder,
    CanonicalFactorValueInput, CanonicalMissingReason, FactorValueContentId, FactorValueId,
    FactorValueManifest, FactorWarehouseStore, FamilyQueryIndexEntry, FamilyQueryIndexKind,
    FamilyQueryIndexValue, HypothesisFamilyId, NamespaceHeadRecord, OutOfSampleVerdict,
    PerformanceSnapshot, PerformanceSnapshotId, PowerStatus, PreparedArtifact,
    PreparedFamilyProjectionDelta, StablePanelVersion, WarehouseArtifactId,
    WarehouseArtifactManifest, WarehouseBatchDraft, WarehouseBatchId, WarehouseBatchTrigger,
    WarehouseDependencyEdge, WarehouseEntityKind, WarehouseForeignId, WarehousePayloadRef,
    WarehouseQuery, WarehouseRow,
};

pub mod nonevaluable;
pub mod onboarding;
pub mod research;
pub mod streamed;

pub use nonevaluable::{
    FormationFailure, FormationFailureKind, FormationIncompleteRecord, PreparedIncompletePhaseOne,
    prepare_incomplete_phase_one, replay_formation_failure,
};
pub use onboarding::{
    OnboardingCandidate, OnboardingEvaluation, OnboardingFailure, OnboardingPlan,
    OnboardingResources, OnboardingState, OnboardingStatus,
};
pub use research::{
    CandidateDisposition, FactorBatchAllocationBudget, FactorBatchAllocationStage,
    FactorBatchEntry, FactorBatchOperation, FactorBatchReport, FactorBatchResourcePlan,
    FactorBatchSpec, FactorBatchTaskRequest, FactorBatchTestRequest, FactorCandidateSpec,
    FactorHistory, FactorLifecycleUpdate, FactorPolicyRevisionRequest, FactorResearchProfile,
    FactorWarehousePage, FactorWarehouseRecord, checkpoint_factor_batch_tasks,
    derive_cn_daily_research_scope_id, distributed_mine_candidate_spec,
    load_factor_warehouse_config,
};
pub use streamed::{
    CheckpointCohortLoader, CheckpointCohortOwners, FinalizationGrants, ReopenedIncompletePhaseOne,
    ReopenedPhaseOne, checkpoint_incomplete_phase_one, checkpoint_phase_one,
    checkpoint_phase_one_completion, checkpoint_phase_one_failure, checkpoint_phase_one_identity,
    checkpoint_phase_one_progress, finalization_grants, prepare_streamed_w2_cohort_run,
    publish_checkpoint_cohort, reopen_checkpoint_cohort, reopen_checkpoint_phase_one,
    reopen_incomplete_phase_one, retained_owner_bytes, retained_vec_bytes,
};

use crate::data::OnboardingPanelProvider;
use crate::error::LabError;
use crate::factors::library::{
    LibraryDefinition, LibraryDirection, LibraryWarmup, check_ready_for_candidate,
    lookup_definition_warmup,
};
use crate::legacy::execution_legacy::package::PackagedAdmissionEvidence;
use crate::legacy::task_graph::lab_methods::factor_registry_mut;
use crate::legacy::task_graph::records::{
    FactorBacktestRecord, FactorValueRecord, to_legacy_stable_panel_version,
};
use crate::legacy::task_graph::tushare_hooks::{
    configured_universe_lake_for_lab, load_universes_from_store, universe_err,
};
use crate::session::AlfarsLab;
use alfars_contracts::domain_ids::audit::DecisionEventId;
use streamed::{
    CohortPublicationInput, PhaseOnePublication, phase_one_publication_bound,
    recompute_streamed_committed_cohort,
};

/// Type-erased legacy factor warehouse state stored in `LegacySessionSlots`.
#[derive(Default)]
pub(crate) struct LegacyWarehouseState {
    pub(crate) factor_warehouse: Option<FactorWarehouseStore>,
    pub(crate) factor_research_profile: Option<FactorResearchProfile>,
    pub(crate) onboarding_inputs: Option<(
        String,
        Arc<alfars_data::legacy::research::factor_inputs::DailyFactorInputs>,
    )>,
}

pub(crate) struct LegacyOnboardingPanelProvider(
    pub(crate) Arc<alfars_data::legacy::research::factor_inputs::DailyFactorInputs>,
);

impl OnboardingPanelProvider for LegacyOnboardingPanelProvider {
    fn as_any(&self) -> &(dyn std::any::Any + Send + Sync) {
        self.0.as_ref()
    }

    fn panel_for_spec(
        &self,
        env: &alfars_data::AssembledDataEnv,
        visibility: &alfars_core::time::VisibilityCtx,
        calendar: &alfars_data::BoundCalendar,
        spec: &alfars_data::PanelSpec,
        budget: Option<u64>,
    ) -> Result<alfars_data::Panel, alfars_data::DataError> {
        let remaining = self
            .0
            .max_allocation_bytes
            .checked_sub(self.0.retained_allocation_bytes)
            .ok_or_else(|| alfars_data::DataError::ResourceLimit {
                detail: "retained onboarding Data exceeds the cap".into(),
            })?;
        self.0.panel_for_spec(
            env,
            visibility,
            calendar,
            spec,
            budget.map_or(remaining, |b| b.min(remaining)),
        )
    }
}

pub(crate) fn warehouse_state(lab: &AlfarsLab) -> Option<&LegacyWarehouseState> {
    lab.legacy_slots().get::<LegacyWarehouseState>()
}

pub(crate) fn warehouse_state_mut(lab: &mut AlfarsLab) -> &mut LegacyWarehouseState {
    lab.legacy_slots_mut()
        .get_or_insert_with(LegacyWarehouseState::default)
}

pub(crate) fn set_onboarding_inputs(
    lab: &mut AlfarsLab,
    plan_id: String,
    inputs: Arc<alfars_data::legacy::research::factor_inputs::DailyFactorInputs>,
    window: alfars_core::time::DateRange,
) -> Result<(), LabError> {
    let provider: Arc<dyn OnboardingPanelProvider> =
        Arc::new(LegacyOnboardingPanelProvider(Arc::clone(&inputs)));
    {
        let data = lab
            .data_env_mut()
            .ok_or_else(|| LabError::Internal("Data environment missing".into()))?;
        data.set_onboarding_inputs(Some(provider));
        data.onboarding_execution_window = Some(window);
    }
    warehouse_state_mut(lab).onboarding_inputs = Some((plan_id, inputs));
    Ok(())
}

pub(crate) fn clear_onboarding_inputs(lab: &mut AlfarsLab) {
    if let Some(state) = lab.legacy_slots_mut().get_mut::<LegacyWarehouseState>() {
        state.onboarding_inputs = None;
    }
    if let Some(data) = lab.data_env_mut() {
        data.set_onboarding_inputs(None);
        data.onboarding_execution_window = None;
    }
}

pub(crate) fn definition_candidate(
    definition: &LibraryDefinition,
    dataset: alfars_core::ids::DatasetHandle,
    market: &str,
    universe: &str,
    direction: FactorDirection,
    author: &str,
) -> Result<FactorCandidateSpec, LabError> {
    Ok(FactorCandidateSpec {
        name: format!("{}:{direction:?}", definition.name),
        tags: definition.source_ids.clone(),
        expression: definition.expression.clone(),
        evidence: alfars_expr::legacy::registry::GateEvidence {
            definition_doc: format!(
                "{}#{}",
                definition.library_version, definition.definition_id
            ),
            inspection_report: serde_json::to_string(&definition.validation)
                .map_err(|e| LabError::Internal(format!("factor library: {e}")))?,
            code_id: alfars_core::provenance::git_hash().into(),
            dependency_data: vec![dataset],
            version: definition.definition_id.clone(),
            author: author.into(),
        },
        market: market.into(),
        universe: universe.into(),
        direction,
        supersedes: None,
        revision_reason: None,
    })
}

pub(crate) fn candidate_warmup(candidate: &FactorCandidateSpec) -> Result<LibraryWarmup, LabError> {
    lookup_definition_warmup(&candidate.evidence.version, &candidate.expression)
}

fn factor_library_candidate_impl(
    lab: &AlfarsLab,
    id: &str,
    universe: &str,
    direction: FactorDirection,
) -> Result<FactorCandidateSpec, LabError> {
    fn invalid(detail: impl Into<String>) -> LabError {
        LabError::Internal(format!("factor library: {}", detail.into()))
    }
    let definition = check_ready_for_candidate(id)?;
    if matches!(
        (definition.direction, direction),
        (LibraryDirection::Positive, FactorDirection::Reverse)
            | (LibraryDirection::Negative, FactorDirection::Long)
    ) {
        return Err(invalid(format!(
            "{id}: direction contradicts published {:?} direction",
            definition.direction
        )));
    }
    let operators = OperatorRegistry::platform();
    let checked = alfars_expr::parse_checked_program(&definition.expression, &operators)
        .map_err(|e| invalid(format!("library expression: {e:?}")))?;
    let frequency = checked.root_frequency();
    let label = alfars_data::catalog_frequency_label(frequency);
    if !matches!(
        frequency,
        alfars_core::time::Frequency::D1 | alfars_core::time::Frequency::Q1
    ) {
        return Err(invalid(format!("unsupported library frequency {label}")));
    }
    let env = &lab
        .data_env_ref()
        .ok_or_else(|| invalid("configured Data is required"))?
        .env;
    let dataset = env
        .routes
        .get(label)
        .ok_or_else(|| invalid(format!("missing {label} factor route")))?;
    let handle = env
        .registry
        .resolve(dataset)
        .map_err(|e| invalid(format!("factor route: {e:?}")))?;
    let descriptor = env.registry.find(&handle).ok_or_else(|| {
        invalid(format!(
            "{label} factor route must be physical, not composite"
        ))
    })?;
    if descriptor.market != "CN" || descriptor.frequency != frequency {
        return Err(invalid(if frequency == alfars_core::time::Frequency::D1 {
            "factor route must be CN daily"
        } else {
            "factor route must be CN quarterly"
        }));
    }
    let source = env
        .dataset_sources
        .get(dataset)
        .ok_or_else(|| invalid("factor route has no physical source"))?;
    let q1_panel =
        frequency == alfars_core::time::Frequency::Q1 && env.source_roots.contains_key(source);
    if !env.tushare_roots.contains_key(source) && !q1_panel {
        return Err(invalid(
            "factor route must use TuShare or the Q1 panel file",
        ));
    }
    let prefix = format!("{label}:");
    let mut needs_adj_factor = false;
    for required in &definition.required_fields {
        let name = required
            .name
            .strip_prefix(&prefix)
            .ok_or_else(|| invalid(format!("definition field is not {label}")))?;
        let physical_name = alfars_data::raw_escape_hatch_physical_field(name).unwrap_or(name);
        if definition.price_basis == "backward_adjusted_cumulative"
            && alfars_data::is_cumulative_adjusted_field(name)
        {
            needs_adj_factor = true;
        }
        let field = descriptor
            .contract
            .fields
            .iter()
            .find(|f| f.name.as_str() == physical_name)
            .ok_or_else(|| invalid(format!("dataset {dataset} does not supply {physical_name}")))?;
        if field.unit != required.unit {
            return Err(invalid(format!(
                "{name}: expected {}, configured {}",
                required.unit, field.unit
            )));
        }
    }
    if needs_adj_factor
        && !descriptor
            .contract
            .fields
            .iter()
            .any(|f| f.name.as_str() == "adj_factor")
    {
        return Err(invalid(format!(
            "dataset {dataset} does not supply adj_factor required by cumulative backward-adjusted definition {}",
            definition.name
        )));
    }
    let universes = load_universes_from_store(lab.checkpoint_store())?;
    let selection = universes
        .get(universe)
        .ok_or_else(|| invalid(format!("universe {universe:?} is not defined")))?;
    configured_universe_lake_for_lab(lab)?
        .resolve_selection(selection)
        .map_err(universe_err)?;
    definition_candidate(
        &definition,
        handle,
        "CN",
        universe,
        direction,
        "alfars.factor-library",
    )
}

/// Extension trait exposing quarantined legacy factor warehouse & onboarding
/// verbs on core `AlfarsLab`.
pub trait LegacyLabWarehouseExt {
    fn bind_factor_warehouse(
        &mut self,
        config: alfars_warehouse::FactorWarehouseConfig,
        profile: FactorResearchProfile,
    ) -> Result<(), LabError>;
    fn bind_factor_warehouse_store(
        &mut self,
        store: FactorWarehouseStore,
        profile: FactorResearchProfile,
    ) -> Result<(), LabError>;
    fn factor_warehouse_store(&self) -> Option<&FactorWarehouseStore>;
    fn has_legacy_factor_warehouse(&self) -> bool;
    fn factor_get(&self, release_id: &FactorReleaseId) -> Result<FactorWarehouseRecord, LabError>;
    fn factor_history(
        &self,
        release_id: &FactorReleaseId,
        after_event_id: Option<&DecisionEventId>,
        limit: usize,
    ) -> Result<FactorHistory, LabError>;
    fn factor_aliases(
        &self,
        release_id: &FactorReleaseId,
        after_candidate_id: Option<&FactorCandidateId>,
        limit: usize,
    ) -> Result<Vec<FactorCandidateSpec>, LabError>;
    #[allow(
        clippy::too_many_arguments,
        reason = "legacy warehouse list query preserves exact filter pagination arguments"
    )]
    fn factor_list(
        &self,
        lifecycle: Option<FactorLifecycle>,
        freshness: Option<FactorFreshness>,
        family_id: Option<&HypothesisFamilyId>,
        required_tags: &[String],
        after_release_id: Option<&FactorReleaseId>,
        limit: usize,
    ) -> Result<FactorWarehousePage, LabError>;
    fn factor_research_profile(&self) -> Result<FactorResearchProfile, LabError>;
    fn default_factor_batch_request(
        &self,
        candidates: Vec<FactorCandidateSpec>,
        fdr_alpha: Option<f64>,
        reason: Option<String>,
    ) -> Result<FactorBatchTestRequest, LabError>;
    fn factor_library_candidate(
        &self,
        id: &str,
        universe: &str,
        direction: FactorDirection,
    ) -> Result<FactorCandidateSpec, LabError>;
    fn factor_onboarding_status(&self, plan_id: &str) -> Result<OnboardingStatus, LabError>;
    fn revise_factor_onboarding_resources(
        &mut self,
        plan_id: &str,
        chunk_size: usize,
        max_allocation_bytes: u64,
    ) -> Result<OnboardingPlan, LabError>;
    fn repair_factor_onboarding_declaration(
        &mut self,
        plan_id: &str,
    ) -> Result<OnboardingPlan, LabError>;
    fn repair_onboarding_execution(&mut self, plan_id: &str) -> Result<OnboardingPlan, LabError>;
    fn onboard_factors(&mut self, plan_id: &str) -> Result<OnboardingStatus, LabError>;
    fn plan_factor_onboarding_with_policy(
        &mut self,
        ids: Option<Vec<String>>,
        chunk_size: usize,
        max_allocation_bytes: u64,
        evaluation: OnboardingEvaluation,
        share_exchange_catalog: Option<String>,
    ) -> Result<OnboardingPlan, LabError>;
}

impl LegacyLabWarehouseExt for AlfarsLab {
    fn bind_factor_warehouse(
        &mut self,
        config: alfars_warehouse::FactorWarehouseConfig,
        profile: FactorResearchProfile,
    ) -> Result<(), LabError> {
        let store = FactorWarehouseStore::open(&config)
            .map_err(|error| LabError::Internal(format!("factor warehouse open: {error}")))?;
        store
            .initialize()
            .map_err(|error| LabError::Internal(format!("factor warehouse initialize: {error}")))?;
        LegacyLabWarehouseExt::bind_factor_warehouse_store(self, store, profile)
    }

    fn bind_factor_warehouse_store(
        &mut self,
        store: FactorWarehouseStore,
        profile: FactorResearchProfile,
    ) -> Result<(), LabError> {
        profile.validate()?;
        for input in replay_current_release_inputs(&store)? {
            factor_registry_mut(self)
                .reserve_stable_checked(input)
                .map_err(|error| {
                    LabError::Internal(format!("factor warehouse restart reserve: {error:?}"))
                })?;
        }
        restore_registry_from_committed_w3(&store, factor_registry_mut(self))?;
        AlfarsLab::bind_factor_warehouse_store(self, store.clone(), profile.clone())?;
        let state = warehouse_state_mut(self);
        state.factor_warehouse = Some(store);
        state.factor_research_profile = Some(profile);
        Ok(())
    }

    fn factor_warehouse_store(&self) -> Option<&FactorWarehouseStore> {
        AlfarsLab::factor_warehouse_store(self)
            .or_else(|| warehouse_state(self).and_then(|s| s.factor_warehouse.as_ref()))
    }

    fn has_legacy_factor_warehouse(&self) -> bool {
        AlfarsLab::factor_warehouse_store(self).is_some()
            || warehouse_state(self).is_some_and(|s| s.factor_warehouse.is_some())
    }

    fn factor_get(&self, release_id: &FactorReleaseId) -> Result<FactorWarehouseRecord, LabError> {
        research::factor_get_impl(self, release_id)
    }

    fn factor_history(
        &self,
        release_id: &FactorReleaseId,
        after_event_id: Option<&DecisionEventId>,
        limit: usize,
    ) -> Result<FactorHistory, LabError> {
        research::factor_history_impl(self, release_id, after_event_id, limit)
    }

    fn factor_aliases(
        &self,
        release_id: &FactorReleaseId,
        after_candidate_id: Option<&FactorCandidateId>,
        limit: usize,
    ) -> Result<Vec<FactorCandidateSpec>, LabError> {
        research::factor_aliases_impl(self, release_id, after_candidate_id, limit)
    }

    fn factor_list(
        &self,
        lifecycle: Option<FactorLifecycle>,
        freshness: Option<FactorFreshness>,
        family_id: Option<&HypothesisFamilyId>,
        required_tags: &[String],
        after_release_id: Option<&FactorReleaseId>,
        limit: usize,
    ) -> Result<FactorWarehousePage, LabError> {
        research::factor_list_impl(
            self,
            lifecycle,
            freshness,
            family_id,
            required_tags,
            after_release_id,
            limit,
        )
    }

    fn factor_research_profile(&self) -> Result<FactorResearchProfile, LabError> {
        research::factor_research_profile_impl(self)
    }

    fn default_factor_batch_request(
        &self,
        candidates: Vec<FactorCandidateSpec>,
        fdr_alpha: Option<f64>,
        reason: Option<String>,
    ) -> Result<FactorBatchTestRequest, LabError> {
        research::default_factor_batch_request_impl(self, candidates, fdr_alpha, reason)
    }

    fn factor_library_candidate(
        &self,
        id: &str,
        universe: &str,
        direction: FactorDirection,
    ) -> Result<FactorCandidateSpec, LabError> {
        factor_library_candidate_impl(self, id, universe, direction)
    }

    fn factor_onboarding_status(&self, plan_id: &str) -> Result<OnboardingStatus, LabError> {
        onboarding::factor_onboarding_status_impl(self, plan_id)
    }

    fn revise_factor_onboarding_resources(
        &mut self,
        plan_id: &str,
        chunk_size: usize,
        max_allocation_bytes: u64,
    ) -> Result<OnboardingPlan, LabError> {
        onboarding::revise_factor_onboarding_resources_impl(
            self,
            plan_id,
            chunk_size,
            max_allocation_bytes,
        )
    }

    fn repair_factor_onboarding_declaration(
        &mut self,
        plan_id: &str,
    ) -> Result<OnboardingPlan, LabError> {
        onboarding::repair_factor_onboarding_declaration_impl(self, plan_id)
    }

    fn repair_onboarding_execution(&mut self, plan_id: &str) -> Result<OnboardingPlan, LabError> {
        onboarding::repair_onboarding_execution_impl(self, plan_id)
    }

    fn onboard_factors(&mut self, plan_id: &str) -> Result<OnboardingStatus, LabError> {
        onboarding::onboard_factors_impl(self, plan_id)
    }

    fn plan_factor_onboarding_with_policy(
        &mut self,
        ids: Option<Vec<String>>,
        chunk_size: usize,
        max_allocation_bytes: u64,
        evaluation: OnboardingEvaluation,
        share_exchange_catalog: Option<String>,
    ) -> Result<OnboardingPlan, LabError> {
        onboarding::plan_factor_onboarding_with_policy_impl(
            self,
            ids,
            chunk_size,
            max_allocation_bytes,
            evaluation,
            share_exchange_catalog,
        )
    }
}

pub struct PreparedPhaseOneArtifacts {
    pub release_input_artifact_id: String,
    pub factor_value_artifact_id: String,
    pub backtest_artifact_id: String,
    pub strict_report_artifact_id: String,
    pub strict_binding_artifact_id: String,
    pub value_manifest: FactorValueManifest,
    pub performance_snapshot: PerformanceSnapshot,
    pub artifacts: Vec<PreparedArtifact>,
    release_input_fingerprint: String,
    similarity_value: Arc<SimilarityValuePanel>,
    strict_report: Arc<StrictFactorTestReport>,
    strict_binding: Arc<StrictFactorTestBinding>,
}

impl PreparedPhaseOneArtifacts {
    pub fn similarity_value(&self) -> &SimilarityValuePanel {
        &self.similarity_value
    }

    pub(crate) fn shared_similarity_value(&self) -> Arc<SimilarityValuePanel> {
        Arc::clone(&self.similarity_value)
    }

    pub(crate) fn shared_strict_report(&self) -> Arc<StrictFactorTestReport> {
        Arc::clone(&self.strict_report)
    }

    pub(super) fn shared_strict_binding(&self) -> Arc<StrictFactorTestBinding> {
        Arc::clone(&self.strict_binding)
    }

    fn into_similarity_binding(self) -> (SimilarityValuePanel, StrictFactorTestBinding) {
        (
            Arc::unwrap_or_clone(self.similarity_value),
            Arc::unwrap_or_clone(self.strict_binding),
        )
    }
}

pub struct PreparedW2Artifact {
    pub artifact: PreparedArtifact,
    pub evidence_ref: W2EvidenceArtifactRef,
    pub receipt: W2StageReceipt,
    pub owner_id: String,
}

pub struct PreparedW2CohortRun {
    pub plan: W2StatisticalResourcePlan,
    pub cohort_output: CohortTestOutput,
    pub similarity: Option<SimilarityMeasurementSet>,
    pub artifacts: Vec<PreparedW2Artifact>,
    pub run_artifact_id: WarehouseArtifactId,
    pub run_id: String,
    resource_plan_ref: W2EvidenceArtifactRef,
    similarity_ref: Option<W2EvidenceArtifactRef>,
    run_ref: W2EvidenceArtifactRef,
    artifact_roster_fingerprint: String,
}

pub struct PreparedW2PolicyRun {
    pub plan: W2StatisticalResourcePlan,
    pub multiple_testing: MultipleTestingSnapshot,
    pub artifacts: Vec<PreparedW2Artifact>,
    pub run_artifact_id: WarehouseArtifactId,
    pub run_id: String,
    resource_plan_ref: W2EvidenceArtifactRef,
    run_ref: W2EvidenceArtifactRef,
    artifact_roster_fingerprint: String,
}

pub struct PublishedW2Run {
    pub run_artifact_id: WarehouseArtifactId,
    pub run_id: String,
    pub warehouse_batch_id: WarehouseBatchId,
}

#[derive(Clone)]
pub struct PreparedW3DecisionBatch {
    pub factor_events: Vec<FactorDecisionEvent>,
    pub family_events: Vec<FamilyDecisionEvent>,
    pub candidate_aliases: Vec<(u64, FactorCandidate)>,
    pub current: Vec<(FactorDecisionEvent, FactorAliasProjection)>,
}

pub struct W3DecisionPreparationInput<'a> {
    pub registry: &'a FactorRegistry,
    pub actor: &'a str,
    pub reason: &'a str,
    pub at_micros: u64,
}

struct ProposedAdmissionEvidence {
    release_id: FactorReleaseId,
    value_id: FactorValueId,
    performance_id: Option<PerformanceSnapshotId>,
    phase_one_incomplete_fingerprint: Option<String>,
    family_id: String,
    policy_id: String,
    cohort_id: String,
    attempt_id: String,
    multiple_testing_fingerprint: String,
    oos_ledger_fingerprint: String,
    selected: bool,
    fresh_oos: bool,
    observed_effect: Option<f64>,
    minimum_effect: f64,
    meets_minimum_effect: bool,
    adequate_power: bool,
}

impl FactorAdmissionEvidence for ProposedAdmissionEvidence {
    fn release_id(&self) -> &FactorReleaseId {
        &self.release_id
    }

    fn value_id(&self) -> &str {
        self.value_id.as_str()
    }

    fn performance_id(&self) -> Option<&str> {
        self.performance_id
            .as_ref()
            .map(PerformanceSnapshotId::as_str)
    }

    fn phase_one_incomplete_fingerprint(&self) -> Option<&str> {
        self.phase_one_incomplete_fingerprint.as_deref()
    }

    fn family_id(&self) -> &str {
        &self.family_id
    }

    fn policy_id(&self) -> &str {
        &self.policy_id
    }

    fn cohort_id(&self) -> &str {
        &self.cohort_id
    }

    fn attempt_id(&self) -> &str {
        &self.attempt_id
    }

    fn multiple_testing_fingerprint(&self) -> &str {
        &self.multiple_testing_fingerprint
    }

    fn oos_ledger_fingerprint(&self) -> &str {
        &self.oos_ledger_fingerprint
    }

    fn is_selected(&self) -> bool {
        self.selected
    }

    fn has_fresh_oos(&self) -> bool {
        self.fresh_oos
    }

    fn observed_effect(&self) -> Option<f64> {
        self.observed_effect
    }

    fn minimum_effect(&self) -> f64 {
        self.minimum_effect
    }

    fn meets_minimum_effect(&self) -> bool {
        self.meets_minimum_effect
    }

    fn has_adequate_power(&self) -> bool {
        self.adequate_power
    }
}

fn prepare_w3_cohort_decisions_inner(
    prepared: &PreparedW2CohortRun,
    input: &CohortPublicationInput<'_>,
    decision_input: W3DecisionPreparationInput<'_>,
    history: ReplayedW3DecisionHistory,
) -> Result<PreparedW3DecisionBatch, LabError> {
    if decision_input.at_micros == 0
        || prepared.plan.family_id != input.family.id
        || prepared.cohort_output.multiple_testing.family_id != input.family.id
        || prepared.cohort_output.multiple_testing.policy_id != input.policy.id
    {
        return Err(owner_error(
            "W3 decision preparation",
            "cohort owners or checkpointed event time do not join",
        ));
    }

    #[cfg(test)]
    let transferred = decision_history_snapshot(
        &history.factor_events,
        &history.family_events,
        &history.candidate_aliases,
    );
    let ReplayedW3DecisionHistory {
        mut factor_events,
        mut family_events,
        mut candidate_aliases,
    } = history;
    if family_events.is_empty() {
        family_events.push(
            FamilyDecisionEvent::issue(FamilyDecisionInput {
                family_id: input.family.id.clone(),
                sequence: 1,
                predecessor_event_id: None,
                alias_id: None,
                prior_policy_id: None,
                policy_id: input.policy.id.clone(),
                decision: FamilyDecisionKind::Create,
                actor: decision_input.actor.to_string(),
                reason: decision_input.reason.to_string(),
                at_micros: decision_input.at_micros,
            })
            .map_err(|error| owner_error("family create decision", error.to_string()))?,
        );
    }
    let family_state = alfars_audit::replay_family_decisions(&family_events)
        .map_err(|error| owner_error("family decision replay", error.to_string()))?;
    if family_state.as_slice() != [(input.family.id.clone(), input.policy.id.clone())] {
        return Err(owner_error(
            "family decision preparation",
            "current family policy differs from the cohort policy",
        ));
    }
    if !family_events
        .iter()
        .any(|event| event.alias_id.as_ref() == Some(&input.family_alias.id))
    {
        let predecessor = family_events
            .last()
            .ok_or_else(|| owner_error("family alias decision", "family history is empty"))?;
        family_events.push(
            FamilyDecisionEvent::issue(FamilyDecisionInput {
                family_id: input.family.id.clone(),
                sequence: predecessor
                    .sequence
                    .checked_add(1)
                    .ok_or_else(|| owner_error("family alias decision", "sequence overflow"))?,
                predecessor_event_id: Some(predecessor.id.clone()),
                alias_id: Some(input.family_alias.id.clone()),
                prior_policy_id: Some(input.policy.id.clone()),
                policy_id: input.policy.id.clone(),
                decision: FamilyDecisionKind::AddAlias,
                actor: decision_input.actor.to_string(),
                reason: decision_input.reason.to_string(),
                at_micros: decision_input.at_micros,
            })
            .map_err(|error| owner_error("family alias decision", error.to_string()))?,
        );
    }

    let prior_states = alfars_audit::replay_factor_decisions(&factor_events)
        .map_err(|error| owner_error("prior factor decision replay", error.to_string()))?;

    let mut processed = BTreeSet::new();
    for potential in &input.ordered_potential_candidates {
        let release = &potential.release.release;
        if !processed.insert(release.id.clone()) {
            continue;
        }
        let link = prepared
            .cohort_output
            .finalized_links
            .iter()
            .find(|link| link.release_id == release.id)
            .ok_or_else(|| owner_error("W3 admission", "candidate link is absent"))?;
        let hypothesis = prepared
            .cohort_output
            .multiple_testing
            .hypotheses
            .iter()
            .find(|hypothesis| hypothesis.attempt_id == link.attempt_id)
            .ok_or_else(|| owner_error("W3 admission", "hypothesis result is absent"))?;
        let power = prepared
            .cohort_output
            .multiple_testing
            .powers
            .iter()
            .find(|power| power.attempt_id == link.attempt_id)
            .ok_or_else(|| owner_error("W3 admission", "power result is absent"))?;
        let oos = prepared
            .cohort_output
            .out_of_sample_entries
            .iter()
            .chain(input.prior_out_of_sample_entries)
            .find(|entry| entry.id == link.out_of_sample_entry_id)
            .ok_or_else(|| owner_error("W3 admission", "OOS result is absent"))?;
        let attempt = prepared
            .cohort_output
            .new_attempts
            .iter()
            .chain(input.prior_attempts)
            .find(|attempt| attempt.id == link.attempt_id)
            .ok_or_else(|| owner_error("W3 admission", "attempt owner is absent"))?;
        let evidence = proposed_admission_evidence(
            release,
            link,
            hypothesis,
            power,
            oos,
            &prepared.cohort_output.multiple_testing,
        );
        let mut chain = take_release_decisions(&mut factor_events, &release.id);
        let prior = prior_states
            .iter()
            .find(|state| state.release_id == release.id);
        if prior.is_none() {
            chain.push(issue_factor_decision(
                release,
                None,
                FactorDecisionKind::Reserve,
                None,
                None,
                None,
                &evidence,
                input,
                link,
                hypothesis,
                oos,
                attempt,
                &decision_input,
            )?);
        }
        if link.exact_alias_basis.is_none() {
            let state = alfars_audit::replay_factor_decisions(&chain)
                .map_err(|error| owner_error("factor proposal replay", error.to_string()))?
                .into_iter()
                .next()
                .ok_or_else(|| owner_error("factor proposal replay", "state is absent"))?;
            let verdict = decision_input
                .registry
                .admission_verdict(release, &evidence)
                .map_err(|error| owner_error("Expr admission verdict", format!("{error:?}")))?;
            let (decision, rejections, next_lifecycle, next_freshness) =
                proposed_transition(decision_input.registry, release, &evidence, &state, verdict)?;
            chain.push(issue_factor_decision(
                release,
                chain.last(),
                decision,
                Some(next_lifecycle),
                Some(next_freshness),
                Some(rejections),
                &evidence,
                input,
                link,
                hypothesis,
                oos,
                attempt,
                &decision_input,
            )?);
        }
        factor_events.extend(chain);
    }

    // A cohort changes the complete-family multiple-testing snapshot, not only
    // the submitted candidates. Re-evaluate every pre-existing registered
    // release against its pinned admission attempt so family growth cannot
    // leave a stale Valid registration behind.
    for state in prior_states.iter().filter(|state| {
        state.lifecycle == Some(FactorLifecycle::Registered)
            && !processed.contains(&state.release_id)
    }) {
        // Candidate processing only changes chains in `processed`. This prior
        // registered release still has its original predecessor in the owner.
        let prior = current_event_for_release(&factor_events, &state.release_id)?;
        let attempt_id = state.current_admission_attempt_id.as_ref().ok_or_else(|| {
            owner_error(
                "W3 family-growth decision",
                "registered release has no pinned admission attempt",
            )
        })?;
        let attempt = input
            .prior_attempts
            .iter()
            .find(|value| &value.id == attempt_id)
            .ok_or_else(|| {
                owner_error(
                    "W3 family-growth decision",
                    "pinned prior attempt owner is absent",
                )
            })?;
        let link = input
            .prior_links
            .iter()
            .find(|value| {
                value.release_id == state.release_id
                    && &value.attempt_id == attempt_id
                    && prior.value_id.as_ref() == Some(&value.value_id)
                    && prior.performance_id == value.performance_id
                    && prior.phase_one_incomplete_fingerprint
                        == value.phase_one_incomplete_fingerprint
            })
            .ok_or_else(|| {
                owner_error(
                    "W3 family-growth decision",
                    "pinned prior cohort link is absent",
                )
            })?;
        let hypothesis = prepared
            .cohort_output
            .multiple_testing
            .hypotheses
            .iter()
            .find(|value| &value.attempt_id == attempt_id)
            .ok_or_else(|| {
                owner_error(
                    "W3 family-growth decision",
                    "complete-family hypothesis is absent",
                )
            })?;
        let power = prepared
            .cohort_output
            .multiple_testing
            .powers
            .iter()
            .find(|value| &value.attempt_id == attempt_id)
            .ok_or_else(|| {
                owner_error(
                    "W3 family-growth decision",
                    "complete-family power evidence is absent",
                )
            })?;
        let oos = input
            .prior_out_of_sample_entries
            .iter()
            .find(|value| value.id == link.out_of_sample_entry_id)
            .ok_or_else(|| {
                owner_error(
                    "W3 family-growth decision",
                    "pinned prior OOS owner is absent",
                )
            })?;
        let release = decision_input
            .registry
            .release(&state.release_id)
            .ok_or_else(|| {
                owner_error(
                    "W3 family-growth decision",
                    "registered release is absent from the local stable registry",
                )
            })?;
        let evidence = proposed_admission_evidence(
            release,
            link,
            hypothesis,
            power,
            oos,
            &prepared.cohort_output.multiple_testing,
        );
        let verdict = decision_input
            .registry
            .admission_verdict(release, &evidence)
            .map_err(|error| {
                owner_error("W3 family-growth admission verdict", format!("{error:?}"))
            })?;
        let (decision, rejections, next_lifecycle, next_freshness) =
            proposed_transition(decision_input.registry, release, &evidence, state, verdict)?;
        factor_events.push(issue_factor_decision(
            release,
            Some(prior),
            decision,
            Some(next_lifecycle),
            Some(next_freshness),
            Some(rejections),
            &evidence,
            input,
            link,
            hypothesis,
            oos,
            attempt,
            &decision_input,
        )?);
    }
    factor_events.sort_unstable_by(|left, right| {
        left.release_id
            .cmp(&right.release_id)
            .then_with(|| left.sequence.cmp(&right.sequence))
    });

    candidate_aliases.extend(
        input
            .ordered_potential_candidates
            .iter()
            .map(|candidate| (input.cohort.sequence, candidate.candidate.clone())),
    );
    candidate_aliases.sort_unstable_by(|left, right| {
        left.1
            .release_id
            .cmp(&right.1.release_id)
            .then_with(|| left.0.cmp(&right.0))
            .then_with(|| left.1.id.cmp(&right.1.id))
    });
    candidate_aliases.dedup_by(|left, right| left.1.id == right.1.id);

    let states = alfars_audit::replay_factor_decisions(&factor_events)
        .map_err(|error| owner_error("factor decision proposal replay", error.to_string()))?;
    let mut current = Vec::new();
    current
        .try_reserve_exact(states.len())
        .map_err(|_| LabError::ResourceLimit {
            detail: "W3 current projection allocation failed".to_string(),
        })?;
    for state in states {
        let aliases = candidate_aliases
            .iter()
            .filter(|(_, candidate)| candidate.release_id == state.release_id)
            .cloned()
            .collect::<Vec<_>>();
        let projection = project_candidate_aliases(&state.release_id, &aliases)
            .map_err(|error| owner_error("Expr alias projection", format!("{error:?}")))?;
        let event = factor_events
            .iter()
            .find(|event| event.id == state.last_event_id)
            .cloned()
            .ok_or_else(|| owner_error("W3 current projection", "last event is absent"))?;
        current.push((event, projection));
    }
    #[cfg(test)]
    {
        let after = decision_history_snapshot(&factor_events, &family_events, &candidate_aliases);
        for (id, owner) in &transferred {
            assert_eq!(
                after.get(id),
                Some(owner),
                "history owner changed or cloned: {id}"
            );
        }
        println!("W3_HISTORY_TRANSFER prior_owners={}", transferred.len());
    }
    Ok(PreparedW3DecisionBatch {
        factor_events,
        family_events,
        candidate_aliases,
        current,
    })
}

fn take_release_decisions(
    events: &mut Vec<FactorDecisionEvent>,
    release_id: &FactorReleaseId,
) -> Vec<FactorDecisionEvent> {
    events
        .extract_if(.., |event| &event.release_id == release_id)
        .collect()
}

#[cfg(test)]
fn decision_history_snapshot(
    factors: &[FactorDecisionEvent],
    families: &[FamilyDecisionEvent],
    aliases: &[(u64, FactorCandidate)],
) -> BTreeMap<String, (Vec<u8>, usize)> {
    factors
        .iter()
        .map(|event| {
            (
                format!("factor:{}", event.id),
                (
                    event.encode_canonical().unwrap(),
                    event.actor.as_ptr() as usize,
                ),
            )
        })
        .chain(families.iter().map(|event| {
            (
                format!("family:{}", event.id),
                (
                    event.encode_canonical().unwrap(),
                    event.actor.as_ptr() as usize,
                ),
            )
        }))
        .chain(aliases.iter().map(|(sequence, candidate)| {
            (
                format!("alias:{}", candidate.id.as_str()),
                (
                    serde_json::to_vec(&(sequence, candidate)).unwrap(),
                    candidate.canonical_name.as_ptr() as usize,
                ),
            )
        }))
        .collect()
}

pub fn prepare_w3_policy_decisions(
    prepared: &PreparedW2PolicyRun,
    input: &W2PolicyResourcePlanInput<'_>,
    registry: &FactorRegistry,
    history: &ReplayedW3DecisionHistory,
    actor: &str,
    reason: &str,
    at_micros: u64,
) -> Result<PreparedW3DecisionBatch, LabError> {
    if actor.trim().is_empty()
        || reason.trim().is_empty()
        || at_micros == 0
        || prepared.plan.family_id != input.family.id
        || prepared.multiple_testing.family_id != input.family.id
        || prepared.multiple_testing.policy_id != input.revised_policy.id
    {
        return Err(owner_error(
            "W3 policy decision preparation",
            "policy owners or checkpointed event declaration do not join",
        ));
    }
    let prior_family_event = history
        .family_events
        .last()
        .ok_or_else(|| owner_error("W3 policy decision", "family history is empty"))?;
    if prior_family_event.family_id != input.family.id
        || prior_family_event.policy_id != input.prior_policy.id
    {
        return Err(owner_error(
            "W3 policy decision",
            "revised policy does not name the current family predecessor",
        ));
    }
    let mut family_events = history.family_events.clone();
    family_events.push(
        FamilyDecisionEvent::issue(FamilyDecisionInput {
            family_id: input.family.id.clone(),
            sequence: prior_family_event
                .sequence
                .checked_add(1)
                .ok_or_else(|| owner_error("W3 policy decision", "family sequence overflow"))?,
            predecessor_event_id: Some(prior_family_event.id.clone()),
            alias_id: None,
            prior_policy_id: Some(input.prior_policy.id.clone()),
            policy_id: input.revised_policy.id.clone(),
            decision: FamilyDecisionKind::RevisePolicy,
            actor: actor.to_string(),
            reason: reason.to_string(),
            at_micros,
        })
        .map_err(|error| owner_error("W3 policy family decision", error.to_string()))?,
    );
    alfars_audit::replay_family_decisions(&family_events)
        .map_err(|error| owner_error("W3 policy family replay", error.to_string()))?;

    let prior_states = alfars_audit::replay_factor_decisions(&history.factor_events)
        .map_err(|error| owner_error("W3 policy factor replay", error.to_string()))?;
    let mut factor_events = history.factor_events.clone();
    for state in prior_states
        .iter()
        .filter(|state| state.lifecycle == Some(FactorLifecycle::Registered))
    {
        let prior = current_event_for_release(&history.factor_events, &state.release_id)?;
        let attempt_id = state.current_admission_attempt_id.as_ref().ok_or_else(|| {
            owner_error(
                "W3 policy decision",
                "registered release has no current admission attempt",
            )
        })?;
        let attempt = input
            .prior_attempts
            .iter()
            .find(|value| &value.id == attempt_id)
            .ok_or_else(|| owner_error("W3 policy decision", "current attempt owner is absent"))?;
        let hypothesis = prepared
            .multiple_testing
            .hypotheses
            .iter()
            .find(|value| &value.attempt_id == attempt_id)
            .ok_or_else(|| owner_error("W3 policy decision", "policy hypothesis is absent"))?;
        let power = prepared
            .multiple_testing
            .powers
            .iter()
            .find(|value| &value.attempt_id == attempt_id)
            .ok_or_else(|| owner_error("W3 policy decision", "policy power evidence is absent"))?;
        let oos = input
            .prior_out_of_sample_entries
            .iter()
            .find(|value| &value.attempt_id == attempt_id)
            .ok_or_else(|| owner_error("W3 policy decision", "current OOS owner is absent"))?;
        let release = registry.release(&state.release_id).ok_or_else(|| {
            owner_error(
                "W3 policy decision",
                "registered release is absent from the local stable registry",
            )
        })?;
        let evidence = ProposedAdmissionEvidence {
            release_id: state.release_id.clone(),
            value_id: prior
                .value_id
                .clone()
                .ok_or_else(|| owner_error("W3 policy decision", "current value id is absent"))?,
            performance_id: Some(prior.performance_id.clone().ok_or_else(|| {
                owner_error("W3 policy decision", "current performance id is absent")
            })?),
            phase_one_incomplete_fingerprint: None,
            family_id: input.family.id.as_str().to_string(),
            policy_id: input.revised_policy.id.as_str().to_string(),
            cohort_id: prior
                .cohort_id
                .as_ref()
                .ok_or_else(|| owner_error("W3 policy decision", "current cohort id is absent"))?
                .as_str()
                .to_string(),
            attempt_id: attempt_id.as_str().to_string(),
            multiple_testing_fingerprint: prepared
                .multiple_testing
                .deterministic_fingerprint
                .clone(),
            oos_ledger_fingerprint: oos.deterministic_fingerprint.clone(),
            selected: hypothesis.selected,
            fresh_oos: oos.verdict == OutOfSampleVerdict::Fresh,
            observed_effect: hypothesis.observed_effect,
            minimum_effect: hypothesis.minimum_effect,
            meets_minimum_effect: hypothesis.meets_minimum_effect,
            adequate_power: power.status == PowerStatus::Adequate,
        };
        let freshness = registry
            .freshness_verdict(release, &evidence)
            .map_err(|error| owner_error("W3 policy freshness verdict", format!("{error:?}")))?;
        let (decision, next_freshness) = match (state.freshness, freshness) {
            (Some(FactorFreshness::Valid), FactorFreshnessVerdict::Keep) => {
                (FactorDecisionKind::ConfirmValid, FactorFreshness::Valid)
            }
            (Some(FactorFreshness::Valid), FactorFreshnessVerdict::MarkDue { .. }) => {
                (FactorDecisionKind::MarkDue, FactorFreshness::Due)
            }
            (Some(FactorFreshness::Due), FactorFreshnessVerdict::Revalidate) => {
                (FactorDecisionKind::Revalidate, FactorFreshness::Valid)
            }
            (Some(FactorFreshness::Due), FactorFreshnessVerdict::MarkDue { .. }) => {
                (FactorDecisionKind::ConfirmDue, FactorFreshness::Due)
            }
            _ => {
                return Err(owner_error(
                    "W3 policy freshness verdict",
                    "registered release cannot apply the revised-policy verdict",
                ));
            }
        };
        let mut evidence_fingerprints = vec![
            input.revised_policy.deterministic_fingerprint.clone(),
            attempt.deterministic_fingerprint.clone(),
            oos.deterministic_fingerprint.clone(),
            hypothesis.holdout_inference_fingerprint.clone(),
            prepared.multiple_testing.deterministic_fingerprint.clone(),
        ];
        evidence_fingerprints.sort_unstable();
        evidence_fingerprints.dedup();
        factor_events.push(
            FactorDecisionEvent::issue(FactorDecisionInput {
                phase_one_incomplete_fingerprint: None,
                release_id: state.release_id.clone(),
                sequence: prior
                    .sequence
                    .checked_add(1)
                    .ok_or_else(|| owner_error("W3 policy decision", "factor sequence overflow"))?,
                predecessor_event_id: Some(prior.id.clone()),
                value_id: Some(evidence.value_id.clone()),
                performance_id: evidence.performance_id.clone(),
                family_id: Some(input.family.id.clone()),
                policy_id: Some(input.revised_policy.id.clone()),
                cohort_id: prior.cohort_id.clone(),
                attempt_id: Some(attempt_id.clone()),
                from_lifecycle: state.lifecycle,
                to_lifecycle: FactorLifecycle::Registered,
                from_freshness: state.freshness,
                to_freshness: next_freshness,
                decision,
                admission_rejections: Vec::new(),
                evidence_fingerprints,
                actor: actor.to_string(),
                reason: reason.to_string(),
                at_micros,
            })
            .map_err(|error| owner_error("W3 policy factor decision", error.to_string()))?,
        );
    }
    factor_events.sort_unstable_by(|left, right| {
        left.release_id
            .cmp(&right.release_id)
            .then_with(|| left.sequence.cmp(&right.sequence))
    });
    let states = alfars_audit::replay_factor_decisions(&factor_events)
        .map_err(|error| owner_error("W3 policy factor replay", error.to_string()))?;
    let mut current = Vec::new();
    current
        .try_reserve_exact(states.len())
        .map_err(|_| LabError::ResourceLimit {
            detail: "W3 policy current projection allocation failed".to_string(),
        })?;
    for state in states {
        let aliases = history
            .candidate_aliases
            .iter()
            .filter(|(_, candidate)| candidate.release_id == state.release_id)
            .cloned()
            .collect::<Vec<_>>();
        let projection = project_candidate_aliases(&state.release_id, &aliases)
            .map_err(|error| owner_error("W3 policy alias projection", format!("{error:?}")))?;
        let event = factor_events
            .iter()
            .find(|event| event.id == state.last_event_id)
            .cloned()
            .ok_or_else(|| owner_error("W3 policy current projection", "event is absent"))?;
        current.push((event, projection));
    }
    Ok(PreparedW3DecisionBatch {
        factor_events,
        family_events,
        candidate_aliases: history.candidate_aliases.clone(),
        current,
    })
}

fn proposed_admission_evidence(
    release: &FactorRelease,
    link: &CohortAttemptLink,
    hypothesis: &AdjustedHypothesis,
    power: &PowerEvidence,
    oos: &OutOfSampleLedgerEntry,
    multiple_testing: &MultipleTestingSnapshot,
) -> ProposedAdmissionEvidence {
    ProposedAdmissionEvidence {
        release_id: release.id.clone(),
        value_id: link.value_id.clone(),
        performance_id: link.performance_id.clone(),
        phase_one_incomplete_fingerprint: link.phase_one_incomplete_fingerprint.clone(),
        family_id: multiple_testing.family_id.as_str().to_string(),
        policy_id: multiple_testing.policy_id.as_str().to_string(),
        cohort_id: link.cohort_id.as_str().to_string(),
        attempt_id: link.attempt_id.as_str().to_string(),
        multiple_testing_fingerprint: multiple_testing.deterministic_fingerprint.clone(),
        oos_ledger_fingerprint: oos.deterministic_fingerprint.clone(),
        selected: hypothesis.selected,
        fresh_oos: oos.verdict == OutOfSampleVerdict::Fresh,
        observed_effect: hypothesis.observed_effect,
        minimum_effect: hypothesis.minimum_effect,
        meets_minimum_effect: hypothesis.meets_minimum_effect,
        adequate_power: power.status == PowerStatus::Adequate,
    }
}

fn proposed_transition(
    registry: &FactorRegistry,
    release: &FactorRelease,
    evidence: &ProposedAdmissionEvidence,
    state: &alfars_audit::FactorCurrentState,
    verdict: FactorAdmissionVerdict,
) -> Result<
    (
        FactorDecisionKind,
        Vec<FactorAdmissionRejection>,
        FactorLifecycle,
        FactorFreshness,
    ),
    LabError,
> {
    match (state.lifecycle, state.freshness, verdict) {
        (
            Some(FactorLifecycle::Candidate),
            Some(FactorFreshness::Valid),
            FactorAdmissionVerdict::Register,
        ) => Ok((
            FactorDecisionKind::Register,
            Vec::new(),
            FactorLifecycle::Registered,
            FactorFreshness::Valid,
        )),
        (
            Some(FactorLifecycle::Candidate),
            Some(FactorFreshness::Valid),
            FactorAdmissionVerdict::Reject { reasons },
        ) => Ok((
            FactorDecisionKind::Reject,
            reasons,
            FactorLifecycle::Rejected,
            FactorFreshness::Valid,
        )),
        (Some(FactorLifecycle::Registered), Some(FactorFreshness::Valid), _) => match registry
            .freshness_verdict(release, evidence)
            .map_err(|error| owner_error("Expr freshness verdict", format!("{error:?}")))?
        {
            FactorFreshnessVerdict::Keep => Ok((
                FactorDecisionKind::ConfirmValid,
                Vec::new(),
                FactorLifecycle::Registered,
                FactorFreshness::Valid,
            )),
            FactorFreshnessVerdict::MarkDue { .. } => Ok((
                FactorDecisionKind::MarkDue,
                Vec::new(),
                FactorLifecycle::Registered,
                FactorFreshness::Due,
            )),
            FactorFreshnessVerdict::Revalidate => Err(owner_error(
                "Expr freshness verdict",
                "Valid release cannot revalidate without becoming Due",
            )),
        },
        (Some(FactorLifecycle::Registered), Some(FactorFreshness::Due), _) => match registry
            .freshness_verdict(release, evidence)
            .map_err(|error| owner_error("Expr freshness verdict", format!("{error:?}")))?
        {
            FactorFreshnessVerdict::Revalidate => Ok((
                FactorDecisionKind::Revalidate,
                Vec::new(),
                FactorLifecycle::Registered,
                FactorFreshness::Valid,
            )),
            FactorFreshnessVerdict::MarkDue { .. } | FactorFreshnessVerdict::Keep => Ok((
                FactorDecisionKind::ConfirmDue,
                Vec::new(),
                FactorLifecycle::Registered,
                FactorFreshness::Due,
            )),
        },
        _ => Err(owner_error(
            "W3 admission transition",
            "release state cannot accept this cohort result",
        )),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Legacy W2 factor decision issuer binds release, evidence, and policy inputs explicitly"
)]
fn issue_factor_decision(
    release: &FactorRelease,
    prior: Option<&FactorDecisionEvent>,
    decision: FactorDecisionKind,
    next_lifecycle: Option<FactorLifecycle>,
    next_freshness: Option<FactorFreshness>,
    rejections: Option<Vec<FactorAdmissionRejection>>,
    evidence: &ProposedAdmissionEvidence,
    input: &CohortPublicationInput<'_>,
    link: &CohortAttemptLink,
    hypothesis: &AdjustedHypothesis,
    oos: &OutOfSampleLedgerEntry,
    attempt: &HypothesisAttempt,
    preparation: &W3DecisionPreparationInput<'_>,
) -> Result<FactorDecisionEvent, LabError> {
    let reserve = decision == FactorDecisionKind::Reserve;
    let sequence = prior.map_or(Ok(1), |event| {
        event
            .sequence
            .checked_add(1)
            .ok_or_else(|| owner_error("factor decision", "sequence overflow"))
    })?;
    let (from_lifecycle, from_freshness) = prior
        .map(|event| (Some(event.to_lifecycle), Some(event.to_freshness)))
        .unwrap_or((None, None));
    let mut evidence_fingerprints = if reserve {
        Vec::new()
    } else {
        vec![
            input.cohort.deterministic_fingerprint.clone(),
            input.policy.deterministic_fingerprint.clone(),
            attempt.deterministic_fingerprint.clone(),
            link.id.as_str().to_string(),
            link.deterministic_fingerprint.clone(),
            oos.deterministic_fingerprint.clone(),
            hypothesis.holdout_inference_fingerprint.clone(),
            evidence.multiple_testing_fingerprint.clone(),
        ]
    };
    if !reserve && let Some(fingerprint) = &evidence.phase_one_incomplete_fingerprint {
        evidence_fingerprints.push(fingerprint.clone());
    }
    evidence_fingerprints.sort_unstable();
    evidence_fingerprints.dedup();
    FactorDecisionEvent::issue(FactorDecisionInput {
        phase_one_incomplete_fingerprint: if reserve {
            None
        } else {
            evidence.phase_one_incomplete_fingerprint.clone()
        },
        release_id: release.id.clone(),
        sequence,
        predecessor_event_id: prior.map(|event| event.id.clone()),
        value_id: (!reserve).then(|| evidence.value_id.clone()),
        performance_id: if reserve {
            None
        } else {
            evidence.performance_id.clone()
        },
        family_id: (!reserve).then(|| input.family.id.clone()),
        policy_id: (!reserve).then(|| input.policy.id.clone()),
        cohort_id: (!reserve).then(|| input.cohort.id.clone()),
        attempt_id: (!reserve).then(|| link.attempt_id.clone()),
        from_lifecycle,
        to_lifecycle: next_lifecycle.unwrap_or(FactorLifecycle::Candidate),
        from_freshness,
        to_freshness: next_freshness.unwrap_or(FactorFreshness::Valid),
        decision,
        admission_rejections: rejections.unwrap_or_default(),
        evidence_fingerprints,
        actor: preparation.actor.to_string(),
        reason: preparation.reason.to_string(),
        at_micros: preparation.at_micros,
    })
    .map_err(|error| owner_error("factor decision issue", error.to_string()))
}

pub(super) fn map_w3_replay_error(error: PersistenceError) -> LabError {
    match error {
        PersistenceError::LimitExceeded(detail) => LabError::ResourceLimit { detail },
        other => LabError::Internal(other.to_string()),
    }
}

fn w2_artifact_roster_fingerprint(artifacts: &[PreparedW2Artifact]) -> Result<String, LabError> {
    let mut ids = BTreeSet::new();
    let mut rows = Vec::new();
    rows.try_reserve_exact(artifacts.len())
        .map_err(|_| LabError::ResourceLimit {
            detail: "W2 artifact-roster fingerprint allocation failed".to_string(),
        })?;
    for artifact in artifacts {
        let manifest = artifact.artifact.manifest();
        let reconstructed = W2EvidenceArtifactRef::from_prepared_artifact(
            &artifact.artifact,
            artifact.evidence_ref.artifact_kind(),
            artifact.evidence_ref.artifact_semantic_version(),
            artifact.evidence_ref.owner_fingerprint(),
        )
        .map_err(|error| owner_error("W2 prepared artifact roster", format!("{error:?}")))?;
        if reconstructed != artifact.evidence_ref
            || !ids.insert(artifact.artifact.id().clone())
            || artifact.owner_id.len() != 64
        {
            return Err(owner_error(
                "W2 prepared artifact roster",
                "artifact/ref/owner identity is incomplete, duplicated, or mutated",
            ));
        }
        rows.push((
            artifact.artifact.id().as_str(),
            manifest.artifact_kind.as_str(),
            manifest.semantic_version.as_str(),
            artifact.evidence_ref.owner_fingerprint(),
            artifact.owner_id.as_str(),
        ));
    }
    let bytes = serde_json::to_vec(&rows)
        .map_err(|error| owner_error("W2 artifact-roster encode", error.to_string()))?;
    Ok(hash_bytes(&bytes))
}

pub struct ReplayedW2CohortRun {
    pub run: W2StatisticalRunRecord,
    pub plan: W2StatisticalResourcePlan,
    pub family: FactorFamily,
    pub family_alias: FactorFamilyAlias,
    pub policy: FactorFamilyPolicy,
    pub cohort: FactorCohort,
    pub multiple_testing: MultipleTestingSnapshot,
    pub attempts: Vec<HypothesisAttempt>,
    pub links: Vec<CohortAttemptLink>,
    pub out_of_sample_entries: Vec<OutOfSampleLedgerEntry>,
    pub similarity: Option<SimilarityMeasurementSet>,
}

pub struct ReplayedW2PolicyRun {
    pub run: W2StatisticalRunRecord,
    pub plan: W2StatisticalResourcePlan,
    pub family: FactorFamily,
    pub family_alias: FactorFamilyAlias,
    pub prior_policy: FactorFamilyPolicy,
    pub revised_policy: FactorFamilyPolicy,
    pub multiple_testing: MultipleTestingSnapshot,
    pub prior_attempts: Vec<HypothesisAttempt>,
    pub prior_out_of_sample_entries: Vec<OutOfSampleLedgerEntry>,
}

pub fn prepare_pre_admission_family_projection(
    draft: &WarehouseBatchDraft,
    predecessor: &NamespaceHeadRecord,
) -> Result<PreparedFamilyProjectionDelta, LabError> {
    let mut aliases = draft
        .rows
        .iter()
        .filter(|row| row.entity_kind == WarehouseEntityKind::CandidateAlias)
        .map(|row| {
            let mut key = row.subject_id.as_bytes().to_vec();
            key.extend_from_slice(row.entity_id.as_bytes());
            let value = FamilyQueryIndexValue::ImmutableRow {
                entity_kind: row.entity_kind,
                entity_id: row.entity_id.clone(),
                payload_sha256: row.payload_sha256.clone(),
            }
            .encode()
            .map_err(|error| owner_error("candidate alias projection", error.to_string()))?;
            Ok(FamilyQueryIndexEntry { key, value })
        })
        .collect::<Result<Vec<_>, LabError>>()?;
    aliases.sort_by(|left, right| left.key.cmp(&right.key));
    PreparedFamilyProjectionDelta::w1_empty_audit(draft, predecessor, aliases)
        .map_err(|error| owner_error("W1 family projection", error.to_string()))
}

pub fn prepare_admission_family_projection(
    draft: &WarehouseBatchDraft,
    predecessor: &NamespaceHeadRecord,
    current: &[(FactorDecisionEvent, FactorAliasProjection)],
) -> Result<PreparedFamilyProjectionDelta, LabError> {
    let mut aliases = draft
        .rows
        .iter()
        .filter(|row| row.entity_kind == WarehouseEntityKind::CandidateAlias)
        .map(|row| {
            let mut key = row.subject_id.as_bytes().to_vec();
            key.extend_from_slice(row.entity_id.as_bytes());
            let value = FamilyQueryIndexValue::ImmutableRow {
                entity_kind: row.entity_kind,
                entity_id: row.entity_id.clone(),
                payload_sha256: row.payload_sha256.clone(),
            }
            .encode()
            .map_err(|error| owner_error("candidate alias projection", error.to_string()))?;
            Ok(FamilyQueryIndexEntry { key, value })
        })
        .collect::<Result<Vec<_>, LabError>>()?;
    aliases.sort_by(|left, right| left.key.cmp(&right.key));

    let mut history = draft
        .rows
        .iter()
        .filter(|row| row.entity_kind == WarehouseEntityKind::DecisionEvent)
        .map(|row| {
            let mut key = row.subject_id.as_bytes().to_vec();
            key.extend_from_slice(&row.event_sequence.to_be_bytes());
            key.extend_from_slice(row.entity_id.as_bytes());
            let value = FamilyQueryIndexValue::ImmutableRow {
                entity_kind: row.entity_kind,
                entity_id: row.entity_id.clone(),
                payload_sha256: row.payload_sha256.clone(),
            }
            .encode()
            .map_err(|error| owner_error("decision history projection", error.to_string()))?;
            Ok(FamilyQueryIndexEntry { key, value })
        })
        .collect::<Result<Vec<_>, LabError>>()?;
    history.sort_by(|left, right| left.key.cmp(&right.key));

    let mut current_entries = current
        .iter()
        .map(|(event, projection)| {
            event
                .validate()
                .map_err(|error| owner_error("factor current projection", error.to_string()))?;
            if projection.release_id != event.release_id {
                return Err(owner_error(
                    "factor current projection",
                    "alias projection belongs to another release",
                ));
            }
            let event_bytes = event
                .encode_canonical()
                .map_err(|error| owner_error("factor current projection", error.to_string()))?;
            let decision_payload_sha256 = hash_bytes(&event_bytes);
            if let Some(row) = draft.rows.iter().find(|row| {
                row.entity_kind == WarehouseEntityKind::DecisionEvent
                    && row.entity_id == event.id.as_str()
            }) && (row.subject_id != event.release_id.as_str()
                || row.semantic_version != factor_decision_semantic_version(event.format_version)?
                || row.payload != event_bytes)
            {
                return Err(owner_error(
                    "factor current projection",
                    "pending event row differs from its Audit owner",
                ));
            }
            let value = FamilyQueryIndexValue::CurrentRelease {
                decision_event_id: event.id.as_str().to_string(),
                decision_payload_sha256,
                alias_count: projection.alias_count,
                display_candidate_id: projection.display_candidate_id.as_str().to_string(),
                sorted_tags: projection.sorted_tags.clone(),
                alias_projection_fingerprint: projection.deterministic_fingerprint.clone(),
            }
            .encode()
            .map_err(|error| owner_error("factor current projection", error.to_string()))?;
            Ok(FamilyQueryIndexEntry {
                key: event.release_id.as_str().as_bytes().to_vec(),
                value,
            })
        })
        .collect::<Result<Vec<_>, LabError>>()?;
    current_entries.sort_by(|left, right| left.key.cmp(&right.key));
    PreparedFamilyProjectionDelta::w3_owner_validated(
        draft,
        predecessor,
        current_entries,
        history,
        aliases,
    )
    .map_err(|error| owner_error("W3 family projection", error.to_string()))
}

fn append_w3_decision_rows(
    rows: &mut Vec<WarehouseRow>,
    decision_batch: &PreparedW3DecisionBatch,
    family_id: &WarehouseForeignId,
    cohort_id: Option<&str>,
    store: &FactorWarehouseStore,
    context: &ArtifactWriteContext,
) -> Result<(), LabError> {
    let factor_current = alfars_audit::replay_factor_decisions(&decision_batch.factor_events)
        .map_err(|error| owner_error("factor decision proposal replay", error.to_string()))?;
    let family_current = alfars_audit::replay_family_decisions(&decision_batch.family_events)
        .map_err(|error| owner_error("family decision proposal replay", error.to_string()))?;
    if factor_current.len() != decision_batch.current.len()
        || family_current
            .iter()
            .any(|(family, _)| family.as_str() != family_id.as_str())
    {
        return Err(owner_error(
            "W3 decision proposal",
            "current factor/family projection does not match replay",
        ));
    }
    for (event, projection) in &decision_batch.current {
        let replayed = factor_current
            .iter()
            .find(|state| state.release_id == event.release_id)
            .ok_or_else(|| owner_error("W3 current projection", "release replay is absent"))?;
        if replayed.last_event_id != event.id || projection.release_id != event.release_id {
            return Err(owner_error(
                "W3 current projection",
                "current event or alias projection is stale",
            ));
        }
    }

    for (cohort_sequence, candidate) in &decision_batch.candidate_aliases {
        let payload = CandidateAliasRowPayload::new(*cohort_sequence, candidate.clone())
            .map_err(map_w3_replay_error)?
            .encode_canonical()
            .map_err(map_w3_replay_error)?;
        push_immutable_row_if_new(
            rows,
            WarehouseRow::draft(
                store.config().research_namespace.clone(),
                WarehouseEntityKind::CandidateAlias,
                candidate.id.as_str(),
                candidate.release_id.as_str(),
                Some(family_id.as_str().to_string()),
                cohort_id.map(str::to_string),
                0,
                "factor-candidate-alias-1",
                payload,
                candidate.id.as_str(),
                context,
            )
            .map_err(|error| owner_error("candidate alias row", error.to_string()))?,
            store,
            "candidate alias reuse",
        )?;
    }
    for event in &decision_batch.factor_events {
        let payload = event
            .encode_canonical()
            .map_err(|error| owner_error("factor decision encode", error.to_string()))?;
        push_immutable_row_if_new(
            rows,
            WarehouseRow::draft(
                store.config().research_namespace.clone(),
                WarehouseEntityKind::DecisionEvent,
                event.id.as_str(),
                event.release_id.as_str(),
                Some(family_id.as_str().to_string()),
                cohort_id.map(str::to_string),
                event.sequence,
                factor_decision_semantic_version(event.format_version)?,
                payload,
                event.deterministic_fingerprint.clone(),
                context,
            )
            .map_err(|error| owner_error("factor decision row", error.to_string()))?,
            store,
            "factor decision reuse",
        )?;
    }
    for event in &decision_batch.family_events {
        let payload = event
            .encode_canonical()
            .map_err(|error| owner_error("family decision encode", error.to_string()))?;
        push_immutable_row_if_new(
            rows,
            WarehouseRow::draft(
                store.config().research_namespace.clone(),
                WarehouseEntityKind::DecisionEvent,
                event.id.as_str(),
                event.family_id.as_str(),
                Some(family_id.as_str().to_string()),
                cohort_id.map(str::to_string),
                event.sequence,
                "family-decision-event-1",
                payload,
                event.deterministic_fingerprint.clone(),
                context,
            )
            .map_err(|error| owner_error("family decision row", error.to_string()))?,
            store,
            "family decision reuse",
        )?;
    }
    Ok(())
}

/// Replay one release only after Persistence proves that its immutable bytes
/// are reachable from the current committed warehouse head. Expr remains the
/// sole decoder and stable-identity owner.
pub fn replay_committed_release(
    store: &FactorWarehouseStore,
    artifact_id: &WarehouseArtifactId,
    operators: &OperatorRegistry,
) -> Result<CheckedFactorReleaseInput, LabError> {
    let mut reader = store
        .open_owner_bound_artifact(
            artifact_id,
            WarehouseEntityKind::Release,
            "factor-release-input",
            "factor-release-input-1",
        )
        .map_err(|error| owner_error("committed release owner binding", error.to_string()))?;
    let mut bytes = Vec::new();
    reader
        .read_to_end(&mut bytes)
        .map_err(|error| owner_error("committed release read", error.to_string()))?;
    CheckedFactorReleaseInput::decode_canonical(&bytes, operators)
        .map_err(|error| owner_error("committed release decode", format!("{error:?}")))
}

struct StrictBindingEncoder<'a> {
    binding: &'a StrictFactorTestBinding,
}

impl CanonicalArtifactEncoder for StrictBindingEncoder<'_> {
    fn artifact_kind(&self) -> &str {
        "strict-factor-test-binding"
    }

    fn semantic_version(&self) -> &str {
        "strict-factor-test-binding-1"
    }

    fn source_fingerprint(&self) -> &str {
        &self.binding.deterministic_fingerprint
    }

    fn encode_canonical(
        &self,
        sink: &mut dyn Write,
    ) -> Result<(), alfars_persistence::PersistenceError> {
        self.binding.encode_canonical_to(sink).map_err(|error| {
            alfars_persistence::PersistenceError::Internal(format!(
                "strict binding streaming encode failed: {error:?}"
            ))
        })
    }
}

struct DiagOwnerEncoder<'a, 'execution> {
    owner: &'a W2PreparedOwnerEncoding<'execution>,
}

impl CanonicalArtifactEncoder for DiagOwnerEncoder<'_, '_> {
    fn artifact_kind(&self) -> &str {
        self.owner.artifact_kind()
    }

    fn semantic_version(&self) -> &str {
        self.owner.artifact_semantic_version()
    }

    fn source_fingerprint(&self) -> &str {
        self.owner.owner_fingerprint()
    }

    fn encode_canonical(
        &self,
        sink: &mut dyn Write,
    ) -> Result<(), alfars_persistence::PersistenceError> {
        self.owner.write_canonical(sink).map_err(|error| {
            alfars_persistence::PersistenceError::Internal(format!(
                "W2 owner payload write failed: {error:?}"
            ))
        })
    }
}

pub fn prepare_w2_owner_artifact(
    execution: &mut W2ResourceExecution,
    owner: W2OwnerEncodingInput<'_>,
    store: &FactorWarehouseStore,
    context: &ArtifactWriteContext,
) -> Result<PreparedW2Artifact, LabError> {
    let (encoding, receipt) = prepare_next_w2_owner_encoding(execution, owner)
        .map_err(|error| diag_error("W2 owner encoding", error))?;
    let artifact = match store.put_artifact(&DiagOwnerEncoder { owner: &encoding }, context) {
        Ok(artifact) => artifact,
        Err(error) => {
            drop(encoding);
            execution.poison_external();
            return Err(owner_error("W2 owner artifact", error.to_string()));
        }
    };
    let evidence_ref = W2EvidenceArtifactRef::from_prepared_artifact(
        &artifact,
        encoding.artifact_kind(),
        encoding.artifact_semantic_version(),
        encoding.owner_fingerprint(),
    )
    .map_err(|error| owner_error("W2 owner artifact ref", format!("{error:?}")))?;
    let owner_id = encoding.owner_id().to_string();
    drop(encoding);
    if let Err(error) = execution.register_prepared_owner_artifact(&owner_id, &evidence_ref) {
        execution.poison_external();
        return Err(diag_error("W2 prepared owner registration", error));
    }
    Ok(PreparedW2Artifact {
        artifact,
        evidence_ref,
        receipt,
        owner_id,
    })
}

pub fn prepare_w2_run_artifact(
    execution: &mut W2ResourceExecution,
    input: W2StatisticalRunInput,
    store: &FactorWarehouseStore,
    context: &ArtifactWriteContext,
) -> Result<PreparedW2Artifact, LabError> {
    let (encoding, receipt) = prepare_final_w2_statistical_run(execution, input)
        .map_err(|error| diag_error("W2 run encoding", error))?;
    let artifact = match store.put_artifact(&DiagOwnerEncoder { owner: &encoding }, context) {
        Ok(artifact) => artifact,
        Err(error) => {
            drop(encoding);
            execution.poison_external();
            return Err(owner_error("W2 run artifact", error.to_string()));
        }
    };
    let evidence_ref = W2EvidenceArtifactRef::from_prepared_artifact(
        &artifact,
        encoding.artifact_kind(),
        encoding.artifact_semantic_version(),
        encoding.owner_fingerprint(),
    )
    .map_err(|error| owner_error("W2 run artifact ref", format!("{error:?}")))?;
    let owner_id = encoding.owner_id().to_string();
    Ok(PreparedW2Artifact {
        artifact,
        evidence_ref,
        receipt,
        owner_id,
    })
}

fn preflight_w2_publication(
    plan: &W2StatisticalResourcePlan,
    cohort: impl ExactSizeIterator<Item = (u64, u64, Vec<WarehouseArtifactManifest>)>,
    store: &FactorWarehouseStore,
    context: &ArtifactWriteContext,
) -> Result<(), LabError> {
    let config = store.config();
    let mut prospective_rows = 0_usize;
    let mut prospective_bytes = 0_usize;
    let mut add_rows = |kind: &str, count: usize, payload_bytes: usize| -> Result<(), LabError> {
        if payload_bytes > config.max_inline_metadata_bytes {
            return Err(LabError::ResourceLimit {
                detail: format!(
                    "W2 prospective {kind} metadata payload exceeds inline bound: payload_bytes={payload_bytes}, max_inline_metadata_bytes={}",
                    config.max_inline_metadata_bytes
                ),
            });
        }
        prospective_rows =
            prospective_rows
                .checked_add(count)
                .ok_or_else(|| LabError::ResourceLimit {
                    detail: "W2 prospective row count overflow".to_string(),
                })?;
        let row_bytes = prospective_row_json_upper_bound(
            payload_bytes,
            config.research_namespace.len(),
            context.code_git_hash.len(),
        )?;
        prospective_bytes =
            prospective_bytes
                .checked_add(row_bytes.checked_mul(count).ok_or_else(|| {
                    LabError::ResourceLimit {
                        detail: "W2 prospective metadata byte multiplication overflow".to_string(),
                    }
                })?)
                .ok_or_else(|| LabError::ResourceLimit {
                    detail: "W2 prospective metadata bytes overflow".to_string(),
                })?;
        Ok(())
    };

    if matches!(plan.trigger, W2ResourceTrigger::Cohort { .. }) {
        if cohort.len() != plan.candidate_bounds.len() {
            return Err(owner_error(
                "W2 publication preflight",
                "Phase One bundle cardinality does not match cohort candidates",
            ));
        }
        for ((release_len, definition_len, artifacts), bound) in cohort.zip(&plan.candidate_bounds)
        {
            let expected_count = if bound.formation_incomplete.is_some() {
                5
            } else {
                7
            };
            if artifacts.len() != expected_count {
                return Err(owner_error(
                    "W2 publication preflight",
                    "candidate artifact count differs from its sealed Phase One variant",
                ));
            }
            let release_len =
                usize::try_from(release_len).map_err(|_| LabError::ResourceLimit {
                    detail: "W2 release preflight length exceeds addressable memory".to_string(),
                })?;
            let definition_len =
                usize::try_from(definition_len).map_err(|_| LabError::ResourceLimit {
                    detail: "W2 definition preflight length exceeds addressable memory".to_string(),
                })?;
            add_rows("definition", 1, definition_len)?;
            add_rows("release", 1, release_len)?;
            add_rows("factor-value-manifest-reference", 1, 512)?;
            if bound.performance_id.is_some() {
                add_rows("performance-snapshot-reference", 1, 512)?;
            }
            for artifact in &artifacts {
                add_rows(
                    "phase-one-artifact-manifest",
                    1,
                    json_encoded_len(artifact)?,
                )?;
            }
        }
    }

    let mut owner_count = 0_usize;
    let mut semantic_owner_count = 0_usize;
    for (kind, count) in &plan.encoding_bound.ordered_owner_kind_counts {
        let count = usize::try_from(*count).map_err(|_| LabError::ResourceLimit {
            detail: "W2 owner count exceeds addressable memory".to_string(),
        })?;
        owner_count = owner_count
            .checked_add(count)
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "W2 owner count overflow".to_string(),
            })?;
        if matches!(
            kind.as_str(),
            "factor-family"
                | "factor-family-alias"
                | "factor-family-policy"
                | "factor-cohort"
                | "factor-hypothesis-attempt"
                | "factor-cohort-attempt-link"
                | "factor-multiple-testing-snapshot"
                | "factor-oos-ledger-entry"
        ) {
            semantic_owner_count =
                semantic_owner_count
                    .checked_add(count)
                    .ok_or_else(|| LabError::ResourceLimit {
                        detail: "W2 semantic owner count overflow".to_string(),
                    })?;
        }
        let maximum_payload = plan
            .encoding_bound
            .ordered_owner_maximum_payload_bytes
            .iter()
            .find(|(candidate, _)| candidate == kind)
            .map(|(_, value)| *value)
            .ok_or_else(|| owner_error("W2 publication preflight", "owner bound absent"))?;
        if maximum_payload > config.max_artifact_bytes {
            return Err(LabError::ResourceLimit {
                detail: "W2 owner maximum exceeds warehouse artifact bound".to_string(),
            });
        }
        add_rows(
            "W2-owner-artifact-manifest",
            count,
            prospective_manifest_json_upper_bound(kind, maximum_payload)?,
        )?;
    }
    add_rows(
        "W2-owner-payload-reference",
        semantic_owner_count,
        usize::try_from(plan.encoding_bound.maximum_payload_ref_bytes).map_err(|_| {
            LabError::ResourceLimit {
                detail: "W2 payload-ref bound exceeds addressable memory".to_string(),
            }
        })?,
    )?;
    add_rows(
        "dependency-edge",
        prospective_w2_dependency_count(plan)?,
        1024,
    )?;

    if owner_count == 0
        || prospective_rows > config.max_batch_metadata_rows
        || prospective_bytes > config.max_batch_metadata_bytes
    {
        return Err(LabError::ResourceLimit {
            detail: format!(
                "W2 prospective batch exceeds warehouse bounds: rows={prospective_rows}, bytes={prospective_bytes}"
            ),
        });
    }
    Ok(())
}

fn prospective_w2_dependency_count(plan: &W2StatisticalResourcePlan) -> Result<usize, LabError> {
    let ledger = plan
        .ledger_bound
        .ordered_prior_attempt_ids
        .len()
        .checked_add(plan.ledger_bound.ordered_prior_link_ids.len())
        .and_then(|value| value.checked_add(plan.ledger_bound.ordered_prior_oos_entry_ids.len()))
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "W2 dependency ledger count overflow".to_string(),
        })?;
    match &plan.trigger {
        W2ResourceTrigger::Cohort { .. } => {
            let candidates = plan.candidate_bounds.len();
            let peers = plan.peer_bounds.len();
            let representatives = candidates
                .checked_sub(plan.alias_declarations.len())
                .ok_or_else(|| LabError::ResourceLimit {
                    detail: "W2 representative count underflow".to_string(),
                })?;
            12_usize
                .checked_add(
                    candidates
                        .checked_mul(4)
                        .ok_or_else(|| LabError::ResourceLimit {
                            detail: "W2 candidate dependency count overflow".to_string(),
                        })?,
                )
                .and_then(|value| value.checked_add(peers.checked_mul(3)?))
                .and_then(|value| value.checked_add(ledger))
                .and_then(|value| value.checked_add(representatives.checked_mul(2)?))
                .ok_or_else(|| LabError::ResourceLimit {
                    detail: "W2 cohort dependency count overflow".to_string(),
                })
        }
        W2ResourceTrigger::PolicyRevision { .. } => 9_usize
            .checked_add(plan.ledger_bound.ordered_prior_attempt_ids.len())
            .and_then(|value| {
                value.checked_add(plan.ledger_bound.ordered_prior_oos_entry_ids.len())
            })
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "W2 policy dependency count overflow".to_string(),
            }),
    }
}

fn prospective_manifest_json_upper_bound(
    artifact_kind: &str,
    payload_bytes: u64,
) -> Result<usize, LabError> {
    let chunks =
        usize::try_from(payload_bytes.div_ceil(ARTIFACT_CHUNK_BYTES as u64)).map_err(|_| {
            LabError::ResourceLimit {
                detail: "W2 artifact chunk count exceeds addressable memory".to_string(),
            }
        })?;
    2048_usize
        .checked_add(
            artifact_kind
                .len()
                .checked_mul(2)
                .ok_or_else(|| LabError::ResourceLimit {
                    detail: "W2 artifact-kind bound overflow".to_string(),
                })?,
        )
        .and_then(|value| value.checked_add(chunks.checked_mul(68)?))
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "W2 manifest bound overflow".to_string(),
        })
}

fn prospective_row_json_upper_bound(
    payload_bytes: usize,
    namespace_bytes: usize,
    code_hash_bytes: usize,
) -> Result<usize, LabError> {
    4096_usize
        .checked_add(
            payload_bytes
                .checked_mul(4)
                .ok_or_else(|| LabError::ResourceLimit {
                    detail: "W2 row payload bound overflow".to_string(),
                })?,
        )
        .and_then(|value| value.checked_add(namespace_bytes.checked_mul(2)?))
        .and_then(|value| value.checked_add(code_hash_bytes.checked_mul(2)?))
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "W2 row metadata bound overflow".to_string(),
        })
}

fn committed_artifact_exists(
    store: &FactorWarehouseStore,
    artifact_id: &WarehouseArtifactId,
) -> Result<bool, LabError> {
    let rows = committed_rows_for_identity(
        store,
        WarehouseEntityKind::ArtifactCommit,
        artifact_id.as_str(),
        "W2 retry lookup",
    )?;
    match rows.len() {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(owner_error(
            "W2 retry lookup",
            format!(
                "run artifact commitment is ambiguous: rows={}, identities={:?}",
                rows.len(),
                rows.iter()
                    .map(|row| (
                        &row.entity_kind,
                        row.entity_id.as_str(),
                        row.publication_id.as_str()
                    ))
                    .collect::<Vec<_>>()
            ),
        )),
    }
}

fn committed_artifact_batch_id(
    store: &FactorWarehouseStore,
    artifact_id: &WarehouseArtifactId,
) -> Result<WarehouseBatchId, LabError> {
    let rows = committed_rows_for_identity(
        store,
        WarehouseEntityKind::ArtifactCommit,
        artifact_id.as_str(),
        "W2 committed batch lookup",
    )?;
    let [row] = rows.as_slice() else {
        return Err(owner_error(
            "W2 committed batch lookup",
            "artifact commitment is absent or ambiguous",
        ));
    };
    WarehouseBatchId::parse(row.publication_id.clone())
        .map_err(|error| owner_error("W2 committed batch id", error.to_string()))
}

fn committed_rows_for_identity(
    store: &FactorWarehouseStore,
    entity_kind: WarehouseEntityKind,
    entity_id: &str,
    label: &str,
) -> Result<Vec<WarehouseRow>, LabError> {
    warehouse_committed_rows_for_identity(store, entity_kind, entity_id, label)
        .map_err(map_w3_replay_error)
}

pub fn prepare_w2_cohort_run(
    input: &W2CohortResourcePlanInput<'_>,
    phase_one: &[PreparedPhaseOneArtifacts],
    store: &FactorWarehouseStore,
    context: &ArtifactWriteContext,
) -> Result<PreparedW2CohortRun, LabError> {
    validate_w2_peer_inputs(input, store)?;
    let plan = plan_w2_cohort_resources(input)
        .map_err(|error| diag_error("W2 cohort resource plan", error))?;
    validate_w2_phase_one_inputs(input, phase_one)?;
    let publication_bounds = input
        .ordered_potential_candidates
        .iter()
        .zip(phase_one)
        .map(|(candidate, owner)| phase_one_publication_bound(candidate.release, &owner.artifacts))
        .collect::<Result<Vec<_>, _>>()?;
    preflight_w2_publication(&plan, publication_bounds.into_iter(), store, context)?;
    let mut execution = Arc::new(plan.clone())
        .begin_execution()
        .map_err(|error| diag_error("W2 execution", error))?;
    execution
        .bind_cohort_owner_inputs(input.family, input.family_alias, input.policy, input.cohort)
        .map_err(|error| diag_error("W2 cohort owner binding", error))?;
    let mut completions = Vec::new();
    completions
        .try_reserve_exact(input.ordered_potential_candidates.len())
        .map_err(|_| LabError::ResourceLimit {
            detail: "W2 holdout completion roster allocation failed".to_string(),
        })?;
    for (ordinal, potential) in input.ordered_potential_candidates.iter().enumerate() {
        if plan
            .requires_holdout(ordinal, &potential.candidate.id)
            .map_err(|error| diag_error("W2 holdout roster", error))?
        {
            let output = derive_holdout_attempt(
                &mut execution,
                HoldoutAttemptInput {
                    candidate: potential.candidate.clone(),
                    value: potential.value.clone(),
                    report: potential.report,
                    binding: potential.binding.clone(),
                },
            )
            .map_err(|error| diag_error("W2 holdout", error))?;
            completions.push(output.completion);
        } else {
            execution
                .skip_exact_alias_holdout(&potential.candidate.id)
                .map_err(|error| diag_error("W2 exact-alias holdout", error))?;
        }
    }
    let cohort_output = test_factor_cohort(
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
    .map_err(|error| diag_error("W2 cohort statistics", error))?;
    let similarity = if cohort_output.selected_similarity_candidates.is_empty() {
        execution
            .skip_no_selected_similarity(&cohort_output.multiple_testing)
            .map_err(|error| diag_error("W2 similarity skip", error))?;
        None
    } else {
        Some(
            measure_factor_similarity(
                &mut execution,
                SimilarityInput {
                    family: input.family.clone(),
                    cohort: input.cohort.clone(),
                    multiple_testing: cohort_output.multiple_testing.clone(),
                    candidates: cohort_output.selected_similarity_candidates.clone(),
                    peers: input.potential_peers.to_vec(),
                    reference_window: input.reference_window,
                    inference_declaration: input.inference_declaration.clone(),
                    code_git_hash: input.code_git_hash.to_string(),
                },
            )
            .map_err(|error| diag_error("W2 similarity", error))?
            .measurement,
        )
    };

    finish_w2_cohort_run(
        input.family,
        input.family_alias,
        input.policy,
        input.cohort,
        input.code_git_hash,
        plan,
        execution,
        cohort_output,
        similarity,
        store,
        context,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "Legacy W2 cohort completion aggregates family, policy, evidence, and decision outputs"
)]
fn finish_w2_cohort_run(
    family: &FactorFamily,
    family_alias: &FactorFamilyAlias,
    policy: &FactorFamilyPolicy,
    cohort: &FactorCohort,
    code_git_hash: &str,
    plan: W2StatisticalResourcePlan,
    mut execution: W2ResourceExecution,
    cohort_output: CohortTestOutput,
    similarity: Option<SimilarityMeasurementSet>,
    store: &FactorWarehouseStore,
    context: &ArtifactWriteContext,
) -> Result<PreparedW2CohortRun, LabError> {
    let mut artifacts = Vec::new();
    artifacts
        .try_reserve_exact(plan.stages.len())
        .map_err(|_| LabError::ResourceLimit {
            detail: "W2 prepared artifact roster allocation failed".to_string(),
        })?;
    for owner in [
        W2OwnerEncodingInput::Family(family),
        W2OwnerEncodingInput::FamilyAlias(family_alias),
        W2OwnerEncodingInput::FamilyPolicy(policy),
        W2OwnerEncodingInput::Cohort(cohort),
    ] {
        artifacts.push(prepare_w2_owner_artifact(
            &mut execution,
            owner,
            store,
            context,
        )?);
    }
    for attempt in &cohort_output.new_attempts {
        artifacts.push(prepare_w2_owner_artifact(
            &mut execution,
            W2OwnerEncodingInput::HypothesisAttempt(attempt),
            store,
            context,
        )?);
    }
    for link in &cohort_output.finalized_links {
        artifacts.push(prepare_w2_owner_artifact(
            &mut execution,
            W2OwnerEncodingInput::CohortAttemptLink(link),
            store,
            context,
        )?);
    }
    artifacts.push(prepare_w2_owner_artifact(
        &mut execution,
        W2OwnerEncodingInput::MultipleTesting(&cohort_output.multiple_testing),
        store,
        context,
    )?);
    for entry in &cohort_output.out_of_sample_entries {
        artifacts.push(prepare_w2_owner_artifact(
            &mut execution,
            W2OwnerEncodingInput::OutOfSample(entry),
            store,
            context,
        )?);
    }
    let similarity_ref = if let Some(measurement) = &similarity {
        let prepared = prepare_w2_owner_artifact(
            &mut execution,
            W2OwnerEncodingInput::SimilarityMeasurement(measurement),
            store,
            context,
        )?;
        let evidence_ref = prepared.evidence_ref.clone();
        artifacts.push(prepared);
        Some(evidence_ref)
    } else {
        execution
            .skip_absent_similarity_encoding(&cohort_output.multiple_testing)
            .map_err(|error| diag_error("W2 similarity owner skip", error))?;
        None
    };
    let prepared_plan = prepare_w2_owner_artifact(
        &mut execution,
        W2OwnerEncodingInput::ResourcePlan(&plan),
        store,
        context,
    )?;
    let resource_plan = prepared_plan.evidence_ref.clone();
    artifacts.push(prepared_plan);
    let run = prepare_w2_run_artifact(
        &mut execution,
        W2StatisticalRunInput {
            family_id: family.id.clone(),
            family_alias_id: family_alias.id.clone(),
            family_alias_fingerprint: family_alias.deterministic_fingerprint.clone(),
            trigger: W2StatisticalRunTrigger::Cohort {
                cohort_id: cohort.id.clone(),
                similarity_measurement: similarity_ref.clone(),
            },
            multiple_testing_snapshot_id: cohort_output.multiple_testing.id.clone(),
            multiple_testing_fingerprint: cohort_output
                .multiple_testing
                .deterministic_fingerprint
                .clone(),
            resource_plan: resource_plan.clone(),
            ordered_attempt_ids: cohort_output
                .new_attempts
                .iter()
                .map(|attempt| attempt.id.clone())
                .collect(),
            ordered_link_ids: cohort_output
                .finalized_links
                .iter()
                .map(|link| link.id.clone())
                .collect(),
            ordered_oos_entry_ids: cohort_output
                .out_of_sample_entries
                .iter()
                .map(|entry| entry.id.clone())
                .collect(),
            code_git_hash: code_git_hash.to_string(),
        },
        store,
        context,
    )?;
    let run_artifact_id = run.artifact.id().clone();
    let run_id = run.owner_id.clone();
    let run_ref = run.evidence_ref.clone();
    artifacts.push(run);
    let artifact_roster_fingerprint = w2_artifact_roster_fingerprint(&artifacts)?;
    Ok(PreparedW2CohortRun {
        plan,
        cohort_output,
        similarity,
        artifacts,
        run_artifact_id,
        run_id,
        resource_plan_ref: resource_plan,
        similarity_ref,
        run_ref,
        artifact_roster_fingerprint,
    })
}

fn validate_w2_peer_inputs(
    input: &W2CohortResourcePlanInput<'_>,
    store: &FactorWarehouseStore,
) -> Result<(), LabError> {
    for peer in input.potential_peers {
        let owner = replay_phase_one_owner(
            store,
            &peer.release_id,
            None,
            "",
            &peer.value.value_id,
            &peer.value.value_content_id,
            &peer.value.performance_id,
            None,
            None,
            None,
            Some(&peer.value.factor_panel_fingerprint),
            Some(&peer.value.participation_mask_fingerprint),
            Some(&peer.value.source_fingerprint),
            peer.value.research_scope_id.clone(),
        )?;
        if owner.value != peer.value {
            return Err(owner_error(
                "W2 peer owner input",
                "peer release/value/performance does not match the committed Phase One owner",
            ));
        }
    }
    Ok(())
}

fn validate_w2_phase_one_inputs(
    input: &W2CohortResourcePlanInput<'_>,
    phase_one: &[PreparedPhaseOneArtifacts],
) -> Result<(), LabError> {
    if phase_one.len() != input.ordered_potential_candidates.len() {
        return Err(owner_error(
            "W2 Phase One owner input",
            "candidate/owner capability cardinality mismatch",
        ));
    }
    for (candidate, owner) in input
        .ordered_potential_candidates
        .iter()
        .zip(phase_one.iter())
    {
        owner
            .value_manifest
            .validate()
            .map_err(|error| owner_error("W2 factor-value manifest", error.to_string()))?;
        owner
            .performance_snapshot
            .validate()
            .map_err(|error| owner_error("W2 performance snapshot", error.to_string()))?;
        let release_fingerprint = hash_bytes(
            &candidate
                .release
                .encode_canonical()
                .map_err(|error| owner_error("W2 release input", format!("{error:?}")))?,
        );
        let manifests_match = owner.artifacts.len() == 7
            && owner.artifacts[0].id().as_str() == owner.release_input_artifact_id
            && owner.artifacts[1].id().as_str() == owner.factor_value_artifact_id
            && owner.artifacts[2].id().as_str() == owner.backtest_artifact_id
            && owner.artifacts[3].id().as_str() == owner.strict_report_artifact_id
            && owner.artifacts[4].id().as_str() == owner.strict_binding_artifact_id
            && owner.artifacts[5].manifest().artifact_kind == "factor-value-manifest"
            && owner.artifacts[5].manifest().semantic_version == "factor-value-manifest-1"
            && owner.artifacts[5].manifest().source_fingerprint == owner.value_manifest.id.as_str()
            && owner.artifacts[6].manifest().artifact_kind == "performance-snapshot"
            && owner.artifacts[6].manifest().semantic_version == "performance-snapshot-2"
            && owner.artifacts[6].manifest().source_fingerprint
                == owner.performance_snapshot.id.as_str()
            && owner.value_manifest.factor_value_artifact_id.as_str()
                == owner.factor_value_artifact_id
            && owner.performance_snapshot.backtest_artifact_id.as_str()
                == owner.backtest_artifact_id
            && owner
                .performance_snapshot
                .strict_report_artifact_id
                .as_str()
                == owner.strict_report_artifact_id
            && owner
                .performance_snapshot
                .strict_binding_artifact_id
                .as_str()
                == owner.strict_binding_artifact_id;
        let owner_inputs_match = release_fingerprint == owner.release_input_fingerprint
            && candidate.release.release.id.as_str() == owner.value_manifest.release_id.as_str()
            && candidate.value_content_id == &owner.value_manifest.content_id
            && candidate.value == owner.similarity_value()
            && candidate.report == owner.strict_report.as_ref()
            && candidate.binding == owner.strict_binding.as_ref()
            && candidate.value.value_id == owner.value_manifest.id
            && candidate.value.performance_id == owner.performance_snapshot.id
            && candidate.report.deterministic_fingerprint
                == owner.performance_snapshot.strict_report_fingerprint
            && candidate.binding.deterministic_fingerprint
                == owner.performance_snapshot.strict_binding_fingerprint;
        if !manifests_match || !owner_inputs_match {
            return Err(owner_error(
                "W2 Phase One owner input",
                "candidate release/value/report/binding does not match its prepared owner capability",
            ));
        }
    }
    Ok(())
}

pub fn prepare_w2_policy_run(
    input: &W2PolicyResourcePlanInput<'_>,
    store: &FactorWarehouseStore,
    context: &ArtifactWriteContext,
) -> Result<PreparedW2PolicyRun, LabError> {
    let plan = plan_w2_policy_resources(input)
        .map_err(|error| diag_error("W2 policy resource plan", error))?;
    preflight_w2_publication(&plan, std::iter::empty(), store, context)?;
    let mut execution = Arc::new(plan.clone())
        .begin_execution()
        .map_err(|error| diag_error("W2 policy execution", error))?;
    execution
        .bind_policy_owner_inputs(
            input.family,
            input.family_alias,
            input.prior_policy,
            input.revised_policy,
        )
        .map_err(|error| diag_error("W2 policy owner binding", error))?;
    let policy_output = test_factor_policy_revision(
        &mut execution,
        PolicyRevisionTestInput {
            family: input.family.clone(),
            prior_policy: input.prior_policy.clone(),
            revised_policy: input.revised_policy.clone(),
            prior_attempts: input.prior_attempts.to_vec(),
            prior_out_of_sample_entries: input.prior_out_of_sample_entries.to_vec(),
        },
    )
    .map_err(|error| diag_error("W2 policy statistics", error))?;

    let mut artifacts = Vec::new();
    artifacts
        .try_reserve_exact(plan.stages.len())
        .map_err(|_| LabError::ResourceLimit {
            detail: "W2 policy artifact roster allocation failed".to_string(),
        })?;
    for owner in [
        W2OwnerEncodingInput::Family(input.family),
        W2OwnerEncodingInput::FamilyAlias(input.family_alias),
        W2OwnerEncodingInput::FamilyPolicy(input.revised_policy),
        W2OwnerEncodingInput::MultipleTesting(&policy_output.multiple_testing),
    ] {
        artifacts.push(prepare_w2_owner_artifact(
            &mut execution,
            owner,
            store,
            context,
        )?);
    }
    let prepared_plan = prepare_w2_owner_artifact(
        &mut execution,
        W2OwnerEncodingInput::ResourcePlan(&plan),
        store,
        context,
    )?;
    let resource_plan = prepared_plan.evidence_ref.clone();
    artifacts.push(prepared_plan);
    let run = prepare_w2_run_artifact(
        &mut execution,
        W2StatisticalRunInput {
            family_id: input.family.id.clone(),
            family_alias_id: input.family_alias.id.clone(),
            family_alias_fingerprint: input.family_alias.deterministic_fingerprint.clone(),
            trigger: W2StatisticalRunTrigger::PolicyRevision {
                revised_policy_id: input.revised_policy.id.clone(),
            },
            multiple_testing_snapshot_id: policy_output.multiple_testing.id.clone(),
            multiple_testing_fingerprint: policy_output
                .multiple_testing
                .deterministic_fingerprint
                .clone(),
            resource_plan: resource_plan.clone(),
            ordered_attempt_ids: Vec::new(),
            ordered_link_ids: Vec::new(),
            ordered_oos_entry_ids: Vec::new(),
            code_git_hash: input.code_git_hash.to_string(),
        },
        store,
        context,
    )?;
    let run_artifact_id = run.artifact.id().clone();
    let run_id = run.owner_id.clone();
    let run_ref = run.evidence_ref.clone();
    artifacts.push(run);
    let artifact_roster_fingerprint = w2_artifact_roster_fingerprint(&artifacts)?;
    Ok(PreparedW2PolicyRun {
        plan,
        multiple_testing: policy_output.multiple_testing,
        artifacts,
        run_artifact_id,
        run_id,
        resource_plan_ref: resource_plan,
        run_ref,
        artifact_roster_fingerprint,
    })
}

pub fn publish_pre_admission_w2_cohort_run(
    prepared: PreparedW2CohortRun,
    phase_one: Vec<PreparedPhaseOneArtifacts>,
    input: &W2CohortResourcePlanInput<'_>,
    store: &FactorWarehouseStore,
    context: &ArtifactWriteContext,
) -> Result<PublishedW2Run, LabError> {
    publish_w2_cohort_run_internal(prepared, phase_one, input, store, context, None)
}

// The owner-complete W3 boundary keeps each independently validated owner
// explicit; bundling them would weaken the call-site join audit.
#[allow(
    clippy::too_many_arguments,
    reason = "Legacy W3 cohort publish-and-apply preserves established public warehouse publication contract"
)]
pub fn publish_and_apply_w3_cohort_run(
    prepared: PreparedW2CohortRun,
    phase_one: Vec<PreparedPhaseOneArtifacts>,
    input: &W2CohortResourcePlanInput<'_>,
    store: &FactorWarehouseStore,
    context: &ArtifactWriteContext,
    registry: &mut FactorRegistry,
    history: ReplayedW3DecisionHistory,
    actor: &str,
    reason: &str,
) -> Result<PublishedW2Run, LabError> {
    let publication = CohortPublicationInput::eager(input, &prepared.plan)?;
    publish_and_apply_w3_cohort_owners(
        prepared,
        phase_one
            .into_iter()
            .map(PhaseOnePublication::from)
            .collect(),
        publication,
        store,
        context,
        registry,
        history,
        actor,
        reason,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "Legacy W3 cohort owner application threads prepared batch, registry, and audit context"
)]
fn publish_and_apply_w3_cohort_owners(
    prepared: PreparedW2CohortRun,
    phase_one: Vec<PhaseOnePublication>,
    input: CohortPublicationInput<'_>,
    store: &FactorWarehouseStore,
    context: &ArtifactWriteContext,
    registry: &mut FactorRegistry,
    history: ReplayedW3DecisionHistory,
    actor: &str,
    reason: &str,
) -> Result<PublishedW2Run, LabError> {
    let prior_event_ids = history
        .factor_events
        .iter()
        .map(|event| event.id.clone())
        .collect::<BTreeSet<_>>();
    let decisions = prepare_w3_cohort_decisions_inner(
        &prepared,
        &input,
        W3DecisionPreparationInput {
            registry,
            actor,
            reason,
            at_micros: context.attempted_at_micros,
        },
        history,
    )?;
    let committed_transitions = decisions
        .current
        .iter()
        .filter(|(event, _)| !prior_event_ids.contains(&event.id))
        .map(|(event, _)| event.clone())
        .collect::<Vec<_>>();
    drop(prior_event_ids);
    let published =
        publish_w2_cohort_owners(prepared, phase_one, &input, store, context, Some(decisions))?;
    let prior_links = input.prior_links;
    let prior_out_of_sample_entries = input.prior_out_of_sample_entries;
    // Publication has consumed the release/candidate joins. Committed replay
    // needs only these prior ledger references to apply registry transitions.
    drop(input);
    let replayed = replay_committed_w2_cohort_run(store, &published.run_artifact_id)?;
    for proposed_event in committed_transitions {
        let event =
            read_committed_factor_decision(store, &proposed_event, &published.warehouse_batch_id)?;
        match event.decision {
            FactorDecisionKind::Reserve => {}
            FactorDecisionKind::Register
            | FactorDecisionKind::Reject
            | FactorDecisionKind::Revalidate
            | FactorDecisionKind::ConfirmValid
            | FactorDecisionKind::ConfirmDue
            | FactorDecisionKind::MarkDue => {
                let release = registry
                    .release(&event.release_id)
                    .cloned()
                    .ok_or_else(|| owner_error("committed admission", "release owner is absent"))?;
                let link = replayed
                    .links
                    .iter()
                    .chain(prior_links.iter())
                    .find(|link| event.attempt_id.as_ref() == Some(&link.attempt_id))
                    .ok_or_else(|| owner_error("committed admission", "attempt link is absent"))?;
                let hypothesis = replayed
                    .multiple_testing
                    .hypotheses
                    .iter()
                    .find(|value| value.attempt_id == link.attempt_id)
                    .ok_or_else(|| {
                        owner_error("committed admission", "hypothesis result is absent")
                    })?;
                let power = replayed
                    .multiple_testing
                    .powers
                    .iter()
                    .find(|value| value.attempt_id == link.attempt_id)
                    .ok_or_else(|| owner_error("committed admission", "power result is absent"))?;
                let oos = replayed
                    .out_of_sample_entries
                    .iter()
                    .chain(prior_out_of_sample_entries)
                    .find(|value| value.id == link.out_of_sample_entry_id)
                    .ok_or_else(|| owner_error("committed admission", "OOS owner is absent"))?;
                let evidence_input = CommittedAdmissionInput {
                    release_id: event.release_id.clone(),
                    value_id: link.value_id.as_str().to_string(),
                    performance_id: link.performance_id.as_ref().map(ToString::to_string),
                    phase_one_incomplete_fingerprint: link.phase_one_incomplete_fingerprint.clone(),
                    family_id: replayed.family.id.as_str().to_string(),
                    policy_id: replayed.policy.id.as_str().to_string(),
                    cohort_id: replayed.cohort.id.as_str().to_string(),
                    attempt_id: link.attempt_id.as_str().to_string(),
                    multiple_testing_fingerprint: replayed
                        .multiple_testing
                        .deterministic_fingerprint
                        .clone(),
                    oos_ledger_fingerprint: oos.deterministic_fingerprint.clone(),
                    selected: hypothesis.selected,
                    fresh_oos: oos.verdict == OutOfSampleVerdict::Fresh,
                    observed_effect: hypothesis.observed_effect,
                    minimum_effect: hypothesis.minimum_effect,
                    meets_minimum_effect: hypothesis.meets_minimum_effect,
                    adequate_power: power.status == PowerStatus::Adequate,
                    warehouse_batch_id: published.warehouse_batch_id.as_str().to_string(),
                    decision_event_id: event.id.as_str().to_string(),
                    recorded_decision: match event.decision {
                        FactorDecisionKind::Register => FactorAdmissionDisposition::Register,
                        FactorDecisionKind::Reject => FactorAdmissionDisposition::Reject,
                        FactorDecisionKind::Revalidate => FactorAdmissionDisposition::Revalidate,
                        FactorDecisionKind::ConfirmValid
                        | FactorDecisionKind::ConfirmDue
                        | FactorDecisionKind::MarkDue => FactorAdmissionDisposition::Register,
                        other => {
                            return Err(owner_error(
                                "committed registry transition",
                                format!("unexpected registry admission decision {other:?}"),
                            ));
                        }
                    },
                    lifecycle: event.to_lifecycle,
                    freshness: event.to_freshness,
                };
                match event.decision {
                    FactorDecisionKind::Register | FactorDecisionKind::Revalidate => {
                        let evidence =
                            CommittedAdmissionEvidence::issue(evidence_input).map_err(|error| {
                                owner_error("committed admission", format!("{error:?}"))
                            })?;
                        registry.admit(&release, &evidence)
                    }
                    FactorDecisionKind::Reject => {
                        let evidence =
                            CommittedAdmissionEvidence::issue(evidence_input).map_err(|error| {
                                owner_error("committed admission", format!("{error:?}"))
                            })?;
                        registry.reject_committed(&release, &evidence)
                    }
                    FactorDecisionKind::ConfirmValid
                    | FactorDecisionKind::ConfirmDue
                    | FactorDecisionKind::MarkDue => {
                        let transition = match event.decision {
                            FactorDecisionKind::ConfirmValid => {
                                CommittedMaintenanceTransition::ConfirmValid
                            }
                            FactorDecisionKind::ConfirmDue => {
                                CommittedMaintenanceTransition::ConfirmDue
                            }
                            FactorDecisionKind::MarkDue => CommittedMaintenanceTransition::MarkDue,
                            other => {
                                return Err(owner_error(
                                    "committed maintenance",
                                    format!("unexpected maintenance decision {other:?}"),
                                ));
                            }
                        };
                        let evidence =
                            CommittedMaintenanceEvidence::issue(CommittedMaintenanceInput {
                                admission: evidence_input,
                                transition,
                            })
                            .map_err(|error| {
                                owner_error("committed maintenance", format!("{error:?}"))
                            })?;
                        registry.apply_committed_maintenance(&release, &evidence)
                    }
                    other => {
                        return Err(owner_error(
                            "committed registry transition",
                            format!("unexpected registry transition decision {other:?}"),
                        ));
                    }
                }
                .map_err(|error| {
                    owner_error("committed registry transition", format!("{error:?}"))
                })?;
            }
            FactorDecisionKind::Invalidate | FactorDecisionKind::Retire => {
                return Err(owner_error(
                    "committed registry transition",
                    "maintenance transition is not yet routed through the registry owner",
                ));
            }
        }
    }
    Ok(published)
}

fn factor_decision_semantic_version(version: u16) -> Result<&'static str, LabError> {
    warehouse_factor_decision_semantic_version(version).map_err(map_w3_replay_error)
}

fn decode_factor_decision_row(row: &WarehouseRow) -> Result<FactorDecisionEvent, LabError> {
    warehouse_decode_factor_decision_row(row).map_err(map_w3_replay_error)
}

fn read_committed_factor_decision(
    store: &FactorWarehouseStore,
    expected: &FactorDecisionEvent,
    batch_id: &WarehouseBatchId,
) -> Result<FactorDecisionEvent, LabError> {
    let rows = committed_rows_for_identity(
        store,
        WarehouseEntityKind::DecisionEvent,
        expected.id.as_str(),
        "committed factor decision lookup",
    )?;
    let [row] = rows.as_slice() else {
        return Err(owner_error(
            "committed factor decision lookup",
            "decision row is absent or ambiguous",
        ));
    };
    if row.publication_id != batch_id.as_str()
        || row.semantic_version != factor_decision_semantic_version(expected.format_version)?
        || row.subject_id != expected.release_id.as_str()
    {
        return Err(owner_error(
            "committed factor decision lookup",
            "decision row is outside the committed admission batch",
        ));
    }
    let event = decode_factor_decision_row(row)
        .map_err(|error| owner_error("committed factor decision decode", error.to_string()))?;
    if &event != expected {
        return Err(owner_error(
            "committed factor decision lookup",
            "committed event differs from the proposed owner",
        ));
    }
    Ok(event)
}

fn publish_w2_cohort_run_internal(
    prepared: PreparedW2CohortRun,
    phase_one: Vec<PreparedPhaseOneArtifacts>,
    input: &W2CohortResourcePlanInput<'_>,
    store: &FactorWarehouseStore,
    context: &ArtifactWriteContext,
    decisions: Option<PreparedW3DecisionBatch>,
) -> Result<PublishedW2Run, LabError> {
    let publication = CohortPublicationInput::eager(input, &prepared.plan)?;
    publish_w2_cohort_owners(
        prepared,
        phase_one
            .into_iter()
            .map(PhaseOnePublication::from)
            .collect(),
        &publication,
        store,
        context,
        decisions,
    )
}

fn publish_w2_cohort_owners(
    prepared: PreparedW2CohortRun,
    phase_one: Vec<PhaseOnePublication>,
    input: &CohortPublicationInput<'_>,
    store: &FactorWarehouseStore,
    context: &ArtifactWriteContext,
    decisions: Option<PreparedW3DecisionBatch>,
) -> Result<PublishedW2Run, LabError> {
    validate_prepared_w2_publication_roster(
        &prepared.artifacts,
        &prepared.plan,
        &prepared.resource_plan_ref,
        prepared.similarity_ref.as_ref(),
        &prepared.run_ref,
        &prepared.artifact_roster_fingerprint,
        &prepared.run_artifact_id,
        &prepared.run_id,
    )?;
    if prepared.plan.family_id != input.family.id
        || prepared.plan.family_alias_id != input.family_alias.id
        || prepared.plan.family_alias_fingerprint != input.family_alias.deterministic_fingerprint
        || prepared.cohort_output.multiple_testing.family_id != input.family.id
    {
        return Err(owner_error(
            "W2 publication",
            "prepared output does not join publication input".to_string(),
        ));
    }
    if committed_artifact_exists(store, &prepared.run_artifact_id)? {
        let replayed = replay_committed_w2_cohort_run(store, &prepared.run_artifact_id)?;
        if replayed.run.id.as_str() != prepared.run_id || replayed.plan != prepared.plan {
            return Err(owner_error(
                "W2 publication retry",
                "committed run differs from the identical retry",
            ));
        }
        let warehouse_batch_id = committed_artifact_batch_id(store, &prepared.run_artifact_id)?;
        return Ok(PublishedW2Run {
            run_artifact_id: prepared.run_artifact_id,
            run_id: prepared.run_id,
            warehouse_batch_id,
        });
    }
    let family_id = WarehouseForeignId::parse(input.family.id.as_str().to_string())
        .map_err(|error| owner_error("W2 family id", error.to_string()))?;
    let head = store
        .claim_namespace(&family_id, context)
        .map_err(|error| owner_error("W2 predecessor", error.to_string()))?;
    let cohort_id = input.cohort.id.as_str().to_string();
    let mut rows = Vec::new();
    let phase_one_owner_count = phase_one
        .iter()
        .try_fold(0_usize, |total, bundle| {
            total.checked_add(bundle.artifacts.len())
        })
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "W2 Phase One owner count overflow".to_string(),
        })?;
    let owner_count = prepared
        .artifacts
        .len()
        .checked_add(phase_one_owner_count)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "W2 owner count overflow".to_string(),
        })?;
    let row_capacity = owner_count
        .checked_mul(4)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "W2 publication row capacity overflow".to_string(),
        })?;
    rows.try_reserve_exact(row_capacity)
        .map_err(|_| LabError::ResourceLimit {
            detail: "W2 publication row roster allocation failed".to_string(),
        })?;

    let mut prepared_artifact_ids = BTreeSet::new();
    for bundle in &phase_one {
        bundle
            .value_manifest
            .validate()
            .map_err(|error| owner_error("W2 value manifest", error.to_string()))?;
        if let Some(performance) = &bundle.performance_snapshot {
            performance
                .validate()
                .map_err(|e| owner_error("W2 performance snapshot", e.to_string()))?;
        }
        let potential = input
            .ordered_potential_candidates
            .iter()
            .find(|candidate| {
                candidate.release.release.id.as_str() == bundle.value_manifest.release_id.as_str()
            })
            .ok_or_else(|| owner_error("W2 publication", "foreign Phase One bundle"))?;
        if potential.value.value_id != bundle.value_manifest.id
            || potential.value.value_content_id != bundle.value_manifest.content_id
            || potential.value.performance_id.as_ref()
                != bundle.performance_snapshot.as_ref().map(|p| &p.id)
        {
            return Err(owner_error(
                "W2 publication",
                "Phase One bundle identity drift",
            ));
        }
        if let Some(proof) = &potential.value.formation_incomplete {
            if bundle.performance_snapshot.is_some()
                || bundle.artifacts.len() != 5
                || bundle.artifacts[2].id() != &proof.label_source_artifact_id
                || bundle.artifacts[3].id() != &proof.declaration_artifact_id
                || bundle.artifacts[3].manifest().source_fingerprint != proof.owner_fingerprint
            {
                return Err(owner_error(
                    "W2 incomplete publication",
                    "sealed artifact provenance differs",
                ));
            }
        } else if bundle.performance_snapshot.is_none() {
            return Err(owner_error("W2 publication", "complete performance absent"));
        }
        let definition_bytes = potential
            .release
            .definition
            .encode_canonical()
            .map_err(|error| owner_error("W2 definition encode", format!("{error:?}")))?;
        let release_bytes = potential
            .release
            .encode_canonical()
            .map_err(|error| owner_error("W2 release encode", format!("{error:?}")))?;
        for (kind, id, subject_id, semantic_version, payload, source_fingerprint) in [
            (
                WarehouseEntityKind::Definition,
                potential.release.definition.id.as_str(),
                potential.release.definition.id.as_str(),
                "factor-definition-1",
                definition_bytes,
                potential.release.definition.id.as_str(),
            ),
            (
                WarehouseEntityKind::Release,
                potential.release.release.id.as_str(),
                potential.release.release.id.as_str(),
                "factor-release-input-1",
                release_bytes,
                potential.release.release.id.as_str(),
            ),
        ] {
            push_immutable_row_if_new(
                &mut rows,
                WarehouseRow::draft(
                    store.config().research_namespace.clone(),
                    kind,
                    id,
                    subject_id,
                    Some(family_id.as_str().to_string()),
                    Some(cohort_id.clone()),
                    0,
                    semantic_version,
                    payload,
                    source_fingerprint,
                    context,
                )
                .map_err(|error| owner_error("W2 Phase One release row", error.to_string()))?,
                store,
                "W2 Phase One release reuse",
            )?;
        }
        let value_manifest_artifact = bundle
            .artifacts
            .iter()
            .find(|artifact| artifact.manifest().artifact_kind == "factor-value-manifest")
            .ok_or_else(|| owner_error("W2 value manifest", "prepared artifact is absent"))?;
        let value_manifest_ref = WarehousePayloadRef::from_manifest(
            value_manifest_artifact.manifest(),
            bundle.value_manifest.id.as_str(),
        )
        .map_err(|error| owner_error("W2 value manifest ref", error.to_string()))?;
        push_immutable_row_if_new(
            &mut rows,
            WarehouseRow::draft(
                store.config().research_namespace.clone(),
                WarehouseEntityKind::ValueManifest,
                bundle.value_manifest.id.as_str(),
                potential.release.release.id.as_str(),
                Some(family_id.as_str().to_string()),
                Some(cohort_id.clone()),
                0,
                "factor-value-manifest-1",
                value_manifest_ref
                    .encode_canonical()
                    .map_err(|error| owner_error("W2 value manifest ref", error.to_string()))?,
                value_manifest_ref.owner_fingerprint.clone(),
                context,
            )
            .map_err(|error| owner_error("W2 value manifest row", error.to_string()))?,
            store,
            "W2 value manifest reuse",
        )?;
        if let Some(performance) = &bundle.performance_snapshot {
            let performance_artifact = bundle
                .artifacts
                .iter()
                .find(|artifact| artifact.manifest().artifact_kind == "performance-snapshot")
                .ok_or_else(|| {
                    owner_error("W2 performance snapshot", "prepared artifact is absent")
                })?;
            let performance_ref = WarehousePayloadRef::from_manifest(
                performance_artifact.manifest(),
                performance.id.as_str(),
            )
            .map_err(|error| owner_error("W2 performance ref", error.to_string()))?;
            push_immutable_row_if_new(
                &mut rows,
                WarehouseRow::draft(
                    store.config().research_namespace.clone(),
                    WarehouseEntityKind::PerformanceSnapshot,
                    performance.id.as_str(),
                    bundle.value_manifest.id.as_str(),
                    Some(family_id.as_str().to_string()),
                    Some(cohort_id.clone()),
                    0,
                    "performance-snapshot-2",
                    performance_ref
                        .encode_canonical()
                        .map_err(|error| owner_error("W2 performance ref", error.to_string()))?,
                    performance_ref.owner_fingerprint.clone(),
                    context,
                )
                .map_err(|error| owner_error("W2 performance row", error.to_string()))?,
                store,
                "W2 performance reuse",
            )?;
        }
        for artifact in &bundle.artifacts {
            if !prepared_artifact_ids.insert(artifact.id().clone()) {
                continue;
            }
            let commit = artifact_commit_from_prepared(
                artifact,
                potential.release.release.id.as_str(),
                &family_id,
                Some(&cohort_id),
                store,
                context,
            )?;
            push_artifact_commit_if_new(&mut rows, commit, store)?;
        }
    }

    for owner in &prepared.artifacts {
        let manifest = owner.artifact.manifest();
        if let Some(kind) = semantic_kind_for_artifact(&manifest.artifact_kind) {
            push_semantic_owner_row_if_new(
                &mut rows,
                owner,
                kind,
                semantic_subject(kind, input, &owner.owner_id),
                &family_id,
                Some(&cohort_id),
                store,
                context,
            )?;
        }
        let commit = artifact_commit_row(owner, &family_id, Some(&cohort_id), store, context)?;
        push_artifact_commit_if_new(&mut rows, commit, store)?;
    }

    let plan_artifact = prepared
        .artifacts
        .iter()
        .find(|artifact| {
            artifact.artifact.manifest().artifact_kind == "w2-statistical-resource-plan"
        })
        .ok_or_else(|| owner_error("W2 publication", "resource-plan artifact absent"))?;
    let run_artifact = prepared
        .artifacts
        .iter()
        .find(|artifact| artifact.artifact.manifest().artifact_kind == "w2-statistical-run")
        .ok_or_else(|| owner_error("W2 publication", "run artifact absent"))?;
    if run_artifact.artifact.id() != &prepared.run_artifact_id
        || run_artifact.owner_id != prepared.run_id
    {
        return Err(owner_error("W2 publication", "run artifact identity drift"));
    }

    {
        let mut edge_keys = BTreeSet::new();
        let mut add_edge = |from: &WarehouseArtifactId,
                            to: &str,
                            kind: &str,
                            source: &str|
         -> Result<(), LabError> {
            let key = (from.as_str().to_string(), to.to_string(), kind.to_string());
            if !edge_keys.insert(key) {
                return Ok(());
            }
            let edge = WarehouseDependencyEdge::derive(
                WarehouseForeignId::parse(from.as_str().to_string())
                    .map_err(|error| owner_error("W2 edge source", error.to_string()))?,
                WarehouseForeignId::parse(to.to_string())
                    .map_err(|error| owner_error("W2 edge target", error.to_string()))?,
                kind,
                source,
            )
            .map_err(|error| owner_error("W2 dependency", error.to_string()))?;
            let row = dependency_row(&edge, &family_id, Some(&cohort_id), store, context)?;
            push_dependency_row_if_new(&mut rows, row, store)?;
            Ok(())
        };

        let plan_source = prepared.plan.deterministic_fingerprint.as_str();
        add_edge(
            plan_artifact.artifact.id(),
            input.family.id.as_str(),
            "w2-plan-depends-on-family",
            plan_source,
        )?;
        add_edge(
            plan_artifact.artifact.id(),
            input.family_alias.id.as_str(),
            "w2-plan-depends-on-family-alias",
            plan_source,
        )?;
        add_edge(
            plan_artifact.artifact.id(),
            input.cohort.id.as_str(),
            "w2-plan-depends-on-cohort",
            plan_source,
        )?;
        add_edge(
            plan_artifact.artifact.id(),
            input.policy.id.as_str(),
            "w2-plan-depends-on-submitted-policy",
            plan_source,
        )?;
        for bound in &prepared.plan.candidate_bounds {
            for (to, kind) in bound
                .dependency_targets()
                .map_err(|e| diag_error("candidate dependencies", e))?
            {
                add_edge(plan_artifact.artifact.id(), to, kind, plan_source)?;
            }
        }
        for bound in &prepared.plan.peer_bounds {
            for (to, kind) in [
                (bound.release_id.as_str(), "w2-plan-depends-on-peer-release"),
                (bound.value_id.as_str(), "w2-plan-depends-on-peer-value"),
                (
                    bound.performance_id.as_str(),
                    "w2-plan-depends-on-peer-performance",
                ),
            ] {
                add_edge(plan_artifact.artifact.id(), to, kind, plan_source)?;
            }
        }
        for (ids, kind) in [
            (
                prepared
                    .plan
                    .ledger_bound
                    .ordered_prior_attempt_ids
                    .iter()
                    .map(|id| id.as_str())
                    .collect::<Vec<_>>(),
                "w2-plan-depends-on-prior-attempt",
            ),
            (
                prepared
                    .plan
                    .ledger_bound
                    .ordered_prior_link_ids
                    .iter()
                    .map(|id| id.as_str())
                    .collect::<Vec<_>>(),
                "w2-plan-depends-on-prior-link",
            ),
            (
                prepared
                    .plan
                    .ledger_bound
                    .ordered_prior_oos_entry_ids
                    .iter()
                    .map(|id| id.as_str())
                    .collect::<Vec<_>>(),
                "w2-plan-depends-on-prior-oos",
            ),
        ] {
            for id in ids {
                add_edge(plan_artifact.artifact.id(), id, kind, plan_source)?;
            }
        }

        if let Some(measurement) = &prepared.similarity {
            let measurement_artifact = prepared
                .artifacts
                .iter()
                .find(|artifact| {
                    artifact.artifact.manifest().artifact_kind == "factor-similarity-measurement"
                })
                .ok_or_else(|| owner_error("W2 publication", "measurement artifact absent"))?;
            add_edge(
                measurement_artifact.artifact.id(),
                measurement.cohort_id.as_str(),
                "similarity-measurement-depends-on-cohort",
                &measurement.deterministic_fingerprint,
            )?;
            add_edge(
                measurement_artifact.artifact.id(),
                measurement.multiple_testing_snapshot_id.as_str(),
                "similarity-measurement-depends-on-multiple-testing",
                &measurement.deterministic_fingerprint,
            )?;
        }

        let run_source = run_artifact.evidence_ref.owner_fingerprint();
        for (to, kind) in [
            (input.family.id.as_str(), "w2-run-depends-on-family"),
            (
                input.family_alias.id.as_str(),
                "w2-run-depends-on-family-alias",
            ),
            (input.cohort.id.as_str(), "w2-run-depends-on-cohort"),
            (
                plan_artifact.artifact.id().as_str(),
                "w2-run-depends-on-resource-plan",
            ),
            (
                prepared.cohort_output.multiple_testing.id.as_str(),
                "w2-run-depends-on-multiple-testing",
            ),
        ] {
            add_edge(run_artifact.artifact.id(), to, kind, run_source)?;
        }
        if let Some(measurement) = &prepared.similarity {
            let measurement_artifact = prepared
                .artifacts
                .iter()
                .find(|artifact| {
                    artifact.artifact.manifest().artifact_kind == "factor-similarity-measurement"
                })
                .ok_or_else(|| owner_error("W2 publication", "measurement artifact absent"))?;
            if prepared.similarity_ref.as_ref() != Some(&measurement_artifact.evidence_ref)
                || measurement_artifact.evidence_ref.owner_fingerprint()
                    != measurement.deterministic_fingerprint
            {
                return Err(owner_error(
                    "W2 publication",
                    "measurement artifact/ref does not match the completed run",
                ));
            }
            add_edge(
                run_artifact.artifact.id(),
                measurement_artifact.artifact.id().as_str(),
                "w2-run-depends-on-similarity-measurement",
                run_source,
            )?;
        }
        for (ids, kind) in [
            (
                prepared
                    .cohort_output
                    .new_attempts
                    .iter()
                    .map(|value| value.id.as_str())
                    .collect::<Vec<_>>(),
                "w2-run-depends-on-attempt",
            ),
            (
                prepared
                    .cohort_output
                    .finalized_links
                    .iter()
                    .map(|value| value.id.as_str())
                    .collect::<Vec<_>>(),
                "w2-run-depends-on-link",
            ),
            (
                prepared
                    .cohort_output
                    .out_of_sample_entries
                    .iter()
                    .map(|value| value.id.as_str())
                    .collect::<Vec<_>>(),
                "w2-run-depends-on-oos",
            ),
        ] {
            for id in ids {
                add_edge(run_artifact.artifact.id(), id, kind, run_source)?;
            }
        }
    }

    if let Some(decision_batch) = &decisions {
        append_w3_decision_rows(
            &mut rows,
            decision_batch,
            &family_id,
            Some(&cohort_id),
            store,
            context,
        )?;
    }
    let draft = WarehouseBatchDraft::assemble(
        &store.config().research_namespace,
        WarehouseBatchTrigger::Cohort,
        family_id,
        head.batch_id.clone(),
        head.deterministic_fingerprint.clone(),
        rows,
        store.config().max_batch_metadata_rows,
        store.config().max_batch_metadata_bytes,
    )
    .map_err(|error| owner_error("W2 batch", error.to_string()))?;
    let projection = match &decisions {
        Some(decision_batch) => {
            prepare_admission_family_projection(&draft, &head, &decision_batch.current)?
        }
        None => prepare_pre_admission_family_projection(&draft, &head)?,
    };
    // The draft and projection now own publication state. Release completed
    // statistical/decision owners before Persistence builds indexes and files.
    drop(decisions);
    drop(prepared.cohort_output);
    drop(prepared.similarity);
    drop(prepared.plan);
    let new_artifact_ids = draft
        .rows
        .iter()
        .filter(|row| row.entity_kind == WarehouseEntityKind::ArtifactCommit)
        .map(|row| row.entity_id.clone())
        .collect::<BTreeSet<_>>();
    let mut moved_artifact_ids = BTreeSet::new();
    let mut artifacts = phase_one
        .into_iter()
        .flat_map(|bundle| bundle.artifacts)
        .filter(|artifact| {
            new_artifact_ids.contains(artifact.id().as_str())
                && moved_artifact_ids.insert(artifact.id().clone())
        })
        .collect::<Vec<_>>();
    artifacts.extend(
        prepared
            .artifacts
            .into_iter()
            .map(|owner| owner.artifact)
            .filter(|artifact| {
                new_artifact_ids.contains(artifact.id().as_str())
                    && moved_artifact_ids.insert(artifact.id().clone())
            }),
    );
    drop(prepared_artifact_ids);
    drop(new_artifact_ids);
    drop(moved_artifact_ids);
    let batch = store
        .prepare_batch(draft, projection, &artifacts, context)
        .map_err(|error| owner_error("W2 batch preparation", error.to_string()))?;
    let warehouse_batch_id = batch.batch_id().clone();
    store
        .publish_batch(&batch)
        .map_err(|error| owner_error("W2 batch publication", error.to_string()))?;
    Ok(PublishedW2Run {
        run_artifact_id: prepared.run_artifact_id,
        run_id: prepared.run_id,
        warehouse_batch_id,
    })
}

#[allow(
    clippy::too_many_arguments,
    reason = "Legacy W2 publication roster validator checks all prepared artifacts against store policy"
)]
fn validate_prepared_w2_publication_roster(
    artifacts: &[PreparedW2Artifact],
    plan: &W2StatisticalResourcePlan,
    resource_plan_ref: &W2EvidenceArtifactRef,
    similarity_ref: Option<&W2EvidenceArtifactRef>,
    run_ref: &W2EvidenceArtifactRef,
    expected_roster_fingerprint: &str,
    run_artifact_id: &WarehouseArtifactId,
    run_id: &str,
) -> Result<(), LabError> {
    if w2_artifact_roster_fingerprint(artifacts)? != expected_roster_fingerprint {
        return Err(owner_error(
            "W2 publication roster",
            "prepared artifact vector changed after run construction",
        ));
    }
    let expected_kind_count = |kind: &str, count: u64| {
        if kind == "factor-similarity-measurement" && similarity_ref.is_none() {
            0
        } else {
            count
        }
    };
    let expected_count =
        plan.encoding_bound
            .ordered_owner_kind_counts
            .iter()
            .try_fold(0_usize, |total, (kind, count)| {
                total
                    .checked_add(usize::try_from(expected_kind_count(kind, *count)).map_err(
                        |_| LabError::ResourceLimit {
                            detail:
                                "W2 expected owner count exceeds addressable memory".to_string(),
                        },
                    )?)
                    .ok_or_else(|| LabError::ResourceLimit {
                        detail: "W2 expected owner count overflow".to_string(),
                    })
            })?;
    if artifacts.len() != expected_count
        || resource_plan_ref.artifact_kind() != "w2-statistical-resource-plan"
        || resource_plan_ref.artifact_semantic_version() != "w2-statistical-resource-plan-1"
        || resource_plan_ref.owner_fingerprint() != plan.deterministic_fingerprint
        || run_ref.artifact_kind() != "w2-statistical-run"
        || run_ref.artifact_semantic_version() != "w2-statistical-run-1"
        || run_ref.artifact_id() != run_artifact_id
    {
        return Err(owner_error(
            "W2 publication roster",
            format!(
                "prepared plan/run references do not match the completed run: artifact_count={}/{expected_count}, plan_kind={}, plan_version={}, plan_owner={}/{}, run_kind={}, run_version={}, run_artifact={}/{run_artifact_id}",
                artifacts.len(),
                resource_plan_ref.artifact_kind(),
                resource_plan_ref.artifact_semantic_version(),
                resource_plan_ref.owner_fingerprint(),
                plan.deterministic_fingerprint,
                run_ref.artifact_kind(),
                run_ref.artifact_semantic_version(),
                run_ref.artifact_id(),
            ),
        ));
    }
    let mut actual_counts = BTreeMap::<&str, u64>::new();
    for artifact in artifacts {
        let count = actual_counts
            .entry(artifact.evidence_ref.artifact_kind())
            .or_insert(0);
        *count = count
            .checked_add(1)
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "W2 prepared owner-kind count overflow".to_string(),
            })?;
    }
    if plan
        .encoding_bound
        .ordered_owner_kind_counts
        .iter()
        .any(|(kind, count)| {
            let expected = expected_kind_count(kind, *count);
            actual_counts.get(kind.as_str()).copied().unwrap_or(0) != expected
        })
        || actual_counts.len()
            != plan
                .encoding_bound
                .ordered_owner_kind_counts
                .iter()
                .filter(|(kind, count)| expected_kind_count(kind, *count) > 0)
                .count()
        || !artifacts
            .iter()
            .any(|artifact| artifact.evidence_ref == *resource_plan_ref)
        || !artifacts
            .iter()
            .any(|artifact| artifact.evidence_ref == *run_ref && artifact.owner_id == run_id)
    {
        return Err(owner_error(
            "W2 publication roster",
            "prepared owner kinds or exact plan/run artifacts do not match the plan",
        ));
    }
    match similarity_ref {
        Some(reference)
            if reference.artifact_kind() == "factor-similarity-measurement"
                && reference.artifact_semantic_version() == "factor-similarity-measurement-1"
                && artifacts
                    .iter()
                    .any(|artifact| artifact.evidence_ref == *reference) => {}
        None if !artifacts.iter().any(|artifact| {
            artifact.evidence_ref.artifact_kind() == "factor-similarity-measurement"
        }) => {}
        _ => {
            return Err(owner_error(
                "W2 publication roster",
                "prepared similarity artifact does not match the run reference",
            ));
        }
    }
    Ok(())
}

pub fn publish_pre_admission_w2_policy_run(
    prepared: PreparedW2PolicyRun,
    input: &W2PolicyResourcePlanInput<'_>,
    store: &FactorWarehouseStore,
    context: &ArtifactWriteContext,
) -> Result<PublishedW2Run, LabError> {
    publish_w2_policy_run_internal(prepared, input, store, context, None)
}

// The policy publication seam mirrors the frozen owner roster field by field.
#[allow(
    clippy::too_many_arguments,
    reason = "Legacy W3 policy publish-and-apply preserves established public warehouse publication contract"
)]
pub fn publish_and_apply_w3_policy_run(
    prepared: PreparedW2PolicyRun,
    input: &W2PolicyResourcePlanInput<'_>,
    store: &FactorWarehouseStore,
    context: &ArtifactWriteContext,
    registry: &mut FactorRegistry,
    history: &ReplayedW3DecisionHistory,
    actor: &str,
    reason: &str,
) -> Result<PublishedW2Run, LabError> {
    let decisions = prepare_w3_policy_decisions(
        &prepared,
        input,
        registry,
        history,
        actor,
        reason,
        context.attempted_at_micros,
    )?;
    let published =
        publish_w2_policy_run_internal(prepared, input, store, context, Some(decisions))?;
    let batch = store
        .committed_batch(&published.warehouse_batch_id)
        .map_err(|error| owner_error("W3 policy committed batch", error.to_string()))?;
    let mut events = batch
        .rows
        .iter()
        .filter(|row| {
            row.entity_kind == WarehouseEntityKind::DecisionEvent
                && matches!(
                    row.semantic_version.as_str(),
                    "factor-decision-event-1" | "factor-decision-event-2"
                )
        })
        .map(|row| {
            decode_factor_decision_row(row)
                .map_err(|error| owner_error("W3 policy committed event", error.to_string()))
        })
        .collect::<Result<Vec<_>, LabError>>()?;
    events.sort_unstable_by(|left, right| {
        left.release_id
            .cmp(&right.release_id)
            .then_with(|| left.sequence.cmp(&right.sequence))
    });
    for event in &events {
        apply_committed_factor_event(store, registry, event)?;
    }
    Ok(published)
}

fn publish_w2_policy_run_internal(
    prepared: PreparedW2PolicyRun,
    input: &W2PolicyResourcePlanInput<'_>,
    store: &FactorWarehouseStore,
    context: &ArtifactWriteContext,
    decisions: Option<PreparedW3DecisionBatch>,
) -> Result<PublishedW2Run, LabError> {
    validate_prepared_w2_publication_roster(
        &prepared.artifacts,
        &prepared.plan,
        &prepared.resource_plan_ref,
        None,
        &prepared.run_ref,
        &prepared.artifact_roster_fingerprint,
        &prepared.run_artifact_id,
        &prepared.run_id,
    )?;
    if prepared.plan.family_id != input.family.id
        || prepared.plan.family_alias_id != input.family_alias.id
        || prepared.plan.family_alias_fingerprint != input.family_alias.deterministic_fingerprint
        || prepared.multiple_testing.family_id != input.family.id
        || prepared.multiple_testing.policy_id != input.revised_policy.id
        || !matches!(
            &prepared.multiple_testing.trigger,
            alfars_warehouse::MultipleTestingTrigger::PolicyRevision(id)
                if id == &input.revised_policy.id
        )
    {
        return Err(owner_error(
            "W2 policy publication",
            "prepared output does not join policy input",
        ));
    }
    if committed_artifact_exists(store, &prepared.run_artifact_id)? {
        let replayed = replay_committed_w2_policy_run(store, &prepared.run_artifact_id)?;
        if replayed.run.id.as_str() != prepared.run_id || replayed.plan != prepared.plan {
            return Err(owner_error(
                "W2 policy publication retry",
                "committed run differs from the identical retry",
            ));
        }
        let warehouse_batch_id = committed_artifact_batch_id(store, &prepared.run_artifact_id)?;
        return Ok(PublishedW2Run {
            run_artifact_id: prepared.run_artifact_id,
            run_id: prepared.run_id,
            warehouse_batch_id,
        });
    }
    let family_id = WarehouseForeignId::parse(input.family.id.as_str().to_string())
        .map_err(|error| owner_error("W2 policy family id", error.to_string()))?;
    let head = store
        .claim_namespace(&family_id, context)
        .map_err(|error| owner_error("W2 policy predecessor", error.to_string()))?;
    let mut rows = Vec::new();
    let row_capacity =
        prepared
            .artifacts
            .len()
            .checked_mul(4)
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "W2 policy publication row capacity overflow".to_string(),
            })?;
    rows.try_reserve_exact(row_capacity)
        .map_err(|_| LabError::ResourceLimit {
            detail: "W2 policy publication row roster allocation failed".to_string(),
        })?;

    for owner in &prepared.artifacts {
        if let Some(kind) = semantic_kind_for_artifact(&owner.artifact.manifest().artifact_kind) {
            push_semantic_owner_row_if_new(
                &mut rows,
                owner,
                kind,
                input.family.id.as_str().to_string(),
                &family_id,
                None,
                store,
                context,
            )?;
        }
        let commit = artifact_commit_row(owner, &family_id, None, store, context)?;
        push_artifact_commit_if_new(&mut rows, commit, store)?;
    }

    let plan_artifact = prepared
        .artifacts
        .iter()
        .find(|artifact| {
            artifact.artifact.manifest().artifact_kind == "w2-statistical-resource-plan"
        })
        .ok_or_else(|| owner_error("W2 policy publication", "resource-plan artifact absent"))?;
    let run_artifact = prepared
        .artifacts
        .iter()
        .find(|artifact| artifact.artifact.manifest().artifact_kind == "w2-statistical-run")
        .ok_or_else(|| owner_error("W2 policy publication", "run artifact absent"))?;
    if run_artifact.artifact.id() != &prepared.run_artifact_id
        || run_artifact.owner_id != prepared.run_id
    {
        return Err(owner_error(
            "W2 policy publication",
            "run artifact identity drift",
        ));
    }

    {
        let mut edge_keys = BTreeSet::new();
        let mut add_edge = |from: &WarehouseArtifactId,
                            to: &str,
                            kind: &str,
                            source: &str|
         -> Result<(), LabError> {
            let key = (from.as_str().to_string(), to.to_string(), kind.to_string());
            if !edge_keys.insert(key) {
                return Err(owner_error(
                    "W2 policy dependency",
                    "duplicate dependency role endpoint in one publication",
                ));
            }
            let edge = WarehouseDependencyEdge::derive(
                WarehouseForeignId::parse(from.as_str().to_string())
                    .map_err(|error| owner_error("W2 policy edge source", error.to_string()))?,
                WarehouseForeignId::parse(to.to_string())
                    .map_err(|error| owner_error("W2 policy edge target", error.to_string()))?,
                kind,
                source,
            )
            .map_err(|error| owner_error("W2 policy dependency", error.to_string()))?;
            let row = dependency_row(&edge, &family_id, None, store, context)?;
            push_dependency_row_if_new(&mut rows, row, store)?;
            Ok(())
        };

        let plan_source = prepared.plan.deterministic_fingerprint.as_str();
        for (to, kind) in [
            (input.family.id.as_str(), "w2-plan-depends-on-family"),
            (
                input.family_alias.id.as_str(),
                "w2-plan-depends-on-family-alias",
            ),
            (
                input.prior_policy.id.as_str(),
                "w2-plan-depends-on-prior-policy",
            ),
            (
                input.revised_policy.id.as_str(),
                "w2-plan-depends-on-revised-policy",
            ),
        ] {
            add_edge(plan_artifact.artifact.id(), to, kind, plan_source)?;
        }
        for id in &prepared.plan.ledger_bound.ordered_prior_attempt_ids {
            add_edge(
                plan_artifact.artifact.id(),
                id.as_str(),
                "w2-plan-depends-on-prior-attempt",
                plan_source,
            )?;
        }
        for id in &prepared.plan.ledger_bound.ordered_prior_oos_entry_ids {
            add_edge(
                plan_artifact.artifact.id(),
                id.as_str(),
                "w2-plan-depends-on-prior-oos",
                plan_source,
            )?;
        }

        let run_source = run_artifact.evidence_ref.owner_fingerprint();
        for (to, kind) in [
            (input.family.id.as_str(), "w2-run-depends-on-family"),
            (
                input.family_alias.id.as_str(),
                "w2-run-depends-on-family-alias",
            ),
            (
                input.revised_policy.id.as_str(),
                "w2-run-depends-on-revised-policy",
            ),
            (
                plan_artifact.artifact.id().as_str(),
                "w2-run-depends-on-resource-plan",
            ),
            (
                prepared.multiple_testing.id.as_str(),
                "w2-run-depends-on-multiple-testing",
            ),
        ] {
            add_edge(run_artifact.artifact.id(), to, kind, run_source)?;
        }
    }

    if let Some(decision_batch) = &decisions {
        append_w3_decision_rows(&mut rows, decision_batch, &family_id, None, store, context)?;
    }
    let draft = WarehouseBatchDraft::assemble(
        &store.config().research_namespace,
        WarehouseBatchTrigger::PolicyRevision,
        family_id,
        head.batch_id.clone(),
        head.deterministic_fingerprint.clone(),
        rows,
        store.config().max_batch_metadata_rows,
        store.config().max_batch_metadata_bytes,
    )
    .map_err(|error| owner_error("W2 policy batch", error.to_string()))?;
    let projection = match &decisions {
        Some(decision_batch) => {
            prepare_admission_family_projection(&draft, &head, &decision_batch.current)?
        }
        None => prepare_pre_admission_family_projection(&draft, &head)?,
    };
    let new_artifact_ids = draft
        .rows
        .iter()
        .filter(|row| row.entity_kind == WarehouseEntityKind::ArtifactCommit)
        .map(|row| row.entity_id.clone())
        .collect::<BTreeSet<_>>();
    let artifacts = prepared
        .artifacts
        .into_iter()
        .map(|owner| owner.artifact)
        .filter(|artifact| new_artifact_ids.contains(artifact.id().as_str()))
        .collect::<Vec<_>>();
    let batch = store
        .prepare_batch(draft, projection, &artifacts, context)
        .map_err(|error| owner_error("W2 policy batch preparation", error.to_string()))?;
    let warehouse_batch_id = batch.batch_id().clone();
    store
        .publish_batch(&batch)
        .map_err(|error| owner_error("W2 policy batch publication", error.to_string()))?;
    Ok(PublishedW2Run {
        run_artifact_id: prepared.run_artifact_id,
        run_id: prepared.run_id,
        warehouse_batch_id,
    })
}

enum ReplayedStageExpectation {
    Completed(String),
    Skipped(W2StageSkipReason, String),
}

fn owner_stage_expectation(
    stage: &W2StatisticalStage,
    owner_id: &str,
    owner_fingerprint: &str,
    payload: &[u8],
) -> Result<ReplayedStageExpectation, LabError> {
    Ok(ReplayedStageExpectation::Completed(
        stage_actual_fingerprint(
            stage,
            &[
                owner_id,
                owner_fingerprint,
                &Sha256Hasher::digest_hex(payload),
            ],
        )
        .map_err(|error| owner_error("W2 replay owner receipt", format!("{error:?}")))?,
    ))
}

fn validate_replayed_outcomes(
    run: &W2StatisticalRunRecord,
    plan: &W2StatisticalResourcePlan,
    expected: &[ReplayedStageExpectation],
) -> Result<(), LabError> {
    if expected.len() != run.ordered_prior_stage_outcomes.len() {
        return Err(owner_error(
            "W2 replay receipts",
            "stage outcome cardinality mismatch",
        ));
    }
    for (expected, actual) in expected.iter().zip(&run.ordered_prior_stage_outcomes) {
        match (expected, actual) {
            (
                ReplayedStageExpectation::Completed(expected_fingerprint),
                W2StageOutcomeEvidence::Completed { evidence },
            ) if &evidence.actual_input_fingerprint == expected_fingerprint => {}
            (
                ReplayedStageExpectation::Skipped(expected_reason, expected_proof),
                W2StageOutcomeEvidence::Skipped { evidence },
            ) if &evidence.reason == expected_reason
                && &evidence.owner_proof_fingerprint == expected_proof => {}
            _ => {
                return Err(owner_error(
                    "W2 replay receipts",
                    "stage outcome does not recompute from committed owners",
                ));
            }
        }
    }
    run.validate_against_plan(plan)
        .map_err(|error| owner_error("W2 replay receipts", format!("{error:?}")))
}

fn require_dependency(
    store: &FactorWarehouseStore,
    from: &WarehouseArtifactId,
    to: &str,
    kind: &str,
    source_fingerprint: &str,
) -> Result<String, LabError> {
    let expected = WarehouseDependencyEdge::derive(
        WarehouseForeignId::parse(from.as_str().to_string())
            .map_err(|error| owner_error("W2 replay edge source", error.to_string()))?,
        WarehouseForeignId::parse(to.to_string())
            .map_err(|error| owner_error("W2 replay edge target", error.to_string()))?,
        kind,
        source_fingerprint,
    )
    .map_err(|error| owner_error("W2 replay edge", error.to_string()))?;
    let rows = committed_rows_for_identity(
        store,
        WarehouseEntityKind::DependencyEdge,
        expected.id.as_str(),
        "W2 replay edge lookup",
    )?;
    if rows.len() != 1 {
        return Err(owner_error(
            "W2 replay edge lookup",
            "dependency edge is absent or ambiguous",
        ));
    }
    let decoded: WarehouseDependencyEdge = serde_json::from_slice(&rows[0].payload)
        .map_err(|error| owner_error("W2 replay edge decode", error.to_string()))?;
    if decoded != expected
        || rows[0].entity_id != expected.id.as_str()
        || rows[0].subject_id != expected.to_id.as_str()
        || rows[0].source_fingerprint != source_fingerprint
    {
        return Err(owner_error(
            "W2 replay edge lookup",
            "dependency edge owner join failed",
        ));
    }
    Ok(expected.id.as_str().to_string())
}

fn validate_exact_outgoing_dependencies(
    store: &FactorWarehouseStore,
    source_ids: &BTreeSet<String>,
    expected_edge_ids: &BTreeSet<String>,
) -> Result<(), LabError> {
    let mut remaining = expected_edge_ids.clone();
    let mut after = None;
    loop {
        let page = store
            .rows(&WarehouseQuery {
                entity_kind: Some(WarehouseEntityKind::DependencyEdge),
                entity_id: None,
                subject_id: None,
                family_id: None,
                cohort_id: None,
                after,
                limit: store.config().max_query_rows,
            })
            .map_err(|error| owner_error("W2 dependency-set scan", error.to_string()))?;
        for row in &page.rows {
            let edge: WarehouseDependencyEdge = serde_json::from_slice(&row.payload)
                .map_err(|error| owner_error("W2 dependency-set decode", error.to_string()))?;
            edge.validate()
                .map_err(|error| owner_error("W2 dependency-set owner", error.to_string()))?;
            if source_ids.contains(edge.from_id.as_str())
                && (row.entity_id != edge.id.as_str()
                    || row.subject_id != edge.to_id.as_str()
                    || row.source_fingerprint != edge.owner_source_fingerprint
                    || !remaining.remove(edge.id.as_str()))
            {
                return Err(owner_error(
                    "W2 dependency-set replay",
                    "extra, duplicate, or malformed outgoing dependency",
                ));
            }
        }
        match page.next {
            Some(next) => after = Some(next),
            None => break,
        }
    }
    if !remaining.is_empty() {
        return Err(owner_error(
            "W2 dependency-set replay",
            "required outgoing dependency is absent",
        ));
    }
    Ok(())
}

fn validate_cohort_dependencies(
    store: &FactorWarehouseStore,
    run_artifact_id: &WarehouseArtifactId,
    run: &W2StatisticalRunRecord,
    plan: &W2StatisticalResourcePlan,
    similarity: Option<&SimilarityMeasurementSet>,
) -> Result<(), LabError> {
    let plan_id = run.resource_plan.artifact_id();
    let plan_source = &plan.deterministic_fingerprint;
    let (cohort_id, policy_id, similarity_ref) = match (&plan.trigger, &run.trigger) {
        (
            W2ResourceTrigger::Cohort {
                cohort_id,
                policy_id,
                ..
            },
            W2StatisticalRunTrigger::Cohort {
                similarity_measurement,
                ..
            },
        ) => (cohort_id, policy_id, similarity_measurement.as_ref()),
        _ => return Err(owner_error("W2 replay edges", "cohort trigger mismatch")),
    };
    let mut expected_edge_ids = BTreeSet::new();
    let mut source_ids = BTreeSet::new();
    {
        let mut track = |from: &WarehouseArtifactId,
                         to: &str,
                         kind: &str,
                         source: &str|
         -> Result<(), LabError> {
            source_ids.insert(from.as_str().to_string());
            expected_edge_ids.insert(require_dependency(store, from, to, kind, source)?);
            Ok(())
        };
        for (to, kind) in [
            (plan.family_id.as_str(), "w2-plan-depends-on-family"),
            (
                plan.family_alias_id.as_str(),
                "w2-plan-depends-on-family-alias",
            ),
            (cohort_id.as_str(), "w2-plan-depends-on-cohort"),
            (policy_id.as_str(), "w2-plan-depends-on-submitted-policy"),
        ] {
            track(plan_id, to, kind, plan_source)?;
        }
        for bound in &plan.candidate_bounds {
            for (to, kind) in bound
                .dependency_targets()
                .map_err(|e| diag_error("candidate dependencies", e))?
            {
                track(plan_id, to, kind, plan_source)?;
            }
        }
        for bound in &plan.peer_bounds {
            for (to, kind) in [
                (bound.release_id.as_str(), "w2-plan-depends-on-peer-release"),
                (bound.value_id.as_str(), "w2-plan-depends-on-peer-value"),
                (
                    bound.performance_id.as_str(),
                    "w2-plan-depends-on-peer-performance",
                ),
            ] {
                track(plan_id, to, kind, plan_source)?;
            }
        }
        for (ids, kind) in [
            (
                plan.ledger_bound
                    .ordered_prior_attempt_ids
                    .iter()
                    .map(|id| id.as_str())
                    .collect::<Vec<_>>(),
                "w2-plan-depends-on-prior-attempt",
            ),
            (
                plan.ledger_bound
                    .ordered_prior_link_ids
                    .iter()
                    .map(|id| id.as_str())
                    .collect::<Vec<_>>(),
                "w2-plan-depends-on-prior-link",
            ),
            (
                plan.ledger_bound
                    .ordered_prior_oos_entry_ids
                    .iter()
                    .map(|id| id.as_str())
                    .collect::<Vec<_>>(),
                "w2-plan-depends-on-prior-oos",
            ),
        ] {
            for id in ids {
                track(plan_id, id, kind, plan_source)?;
            }
        }

        if let (Some(measurement), Some(reference)) = (similarity, similarity_ref) {
            track(
                reference.artifact_id(),
                cohort_id.as_str(),
                "similarity-measurement-depends-on-cohort",
                &measurement.deterministic_fingerprint,
            )?;
            track(
                reference.artifact_id(),
                measurement.multiple_testing_snapshot_id.as_str(),
                "similarity-measurement-depends-on-multiple-testing",
                &measurement.deterministic_fingerprint,
            )?;
        }

        let run_source = &run.deterministic_fingerprint;
        for (to, kind) in [
            (run.family_id.as_str(), "w2-run-depends-on-family"),
            (
                run.family_alias_id.as_str(),
                "w2-run-depends-on-family-alias",
            ),
            (cohort_id.as_str(), "w2-run-depends-on-cohort"),
            (plan_id.as_str(), "w2-run-depends-on-resource-plan"),
            (
                run.multiple_testing_snapshot_id.as_str(),
                "w2-run-depends-on-multiple-testing",
            ),
        ] {
            track(run_artifact_id, to, kind, run_source)?;
        }
        if let Some(reference) = similarity_ref {
            track(
                run_artifact_id,
                reference.artifact_id().as_str(),
                "w2-run-depends-on-similarity-measurement",
                run_source,
            )?;
        }
        for (ids, kind) in [
            (
                run.ordered_attempt_ids
                    .iter()
                    .map(|id| id.as_str())
                    .collect::<Vec<_>>(),
                "w2-run-depends-on-attempt",
            ),
            (
                run.ordered_link_ids
                    .iter()
                    .map(|id| id.as_str())
                    .collect::<Vec<_>>(),
                "w2-run-depends-on-link",
            ),
            (
                run.ordered_oos_entry_ids
                    .iter()
                    .map(|id| id.as_str())
                    .collect::<Vec<_>>(),
                "w2-run-depends-on-oos",
            ),
        ] {
            for id in ids {
                track(run_artifact_id, id, kind, run_source)?;
            }
        }
    }
    validate_exact_outgoing_dependencies(store, &source_ids, &expected_edge_ids)
}

fn validate_policy_dependencies(
    store: &FactorWarehouseStore,
    run_artifact_id: &WarehouseArtifactId,
    run: &W2StatisticalRunRecord,
    plan: &W2StatisticalResourcePlan,
) -> Result<(), LabError> {
    let plan_id = run.resource_plan.artifact_id();
    let plan_source = &plan.deterministic_fingerprint;
    let (prior_policy_id, revised_policy_id) = match &plan.trigger {
        W2ResourceTrigger::PolicyRevision {
            prior_policy_id,
            revised_policy_id,
        } => (prior_policy_id, revised_policy_id),
        _ => return Err(owner_error("W2 replay policy edges", "trigger mismatch")),
    };
    let mut expected_edge_ids = BTreeSet::new();
    let mut source_ids = BTreeSet::new();
    {
        let mut track = |from: &WarehouseArtifactId,
                         to: &str,
                         kind: &str,
                         source: &str|
         -> Result<(), LabError> {
            source_ids.insert(from.as_str().to_string());
            expected_edge_ids.insert(require_dependency(store, from, to, kind, source)?);
            Ok(())
        };
        for (to, kind) in [
            (plan.family_id.as_str(), "w2-plan-depends-on-family"),
            (
                plan.family_alias_id.as_str(),
                "w2-plan-depends-on-family-alias",
            ),
            (prior_policy_id.as_str(), "w2-plan-depends-on-prior-policy"),
            (
                revised_policy_id.as_str(),
                "w2-plan-depends-on-revised-policy",
            ),
        ] {
            track(plan_id, to, kind, plan_source)?;
        }
        for id in &plan.ledger_bound.ordered_prior_attempt_ids {
            track(
                plan_id,
                id.as_str(),
                "w2-plan-depends-on-prior-attempt",
                plan_source,
            )?;
        }
        for id in &plan.ledger_bound.ordered_prior_oos_entry_ids {
            track(
                plan_id,
                id.as_str(),
                "w2-plan-depends-on-prior-oos",
                plan_source,
            )?;
        }
        let run_source = &run.deterministic_fingerprint;
        for (to, kind) in [
            (run.family_id.as_str(), "w2-run-depends-on-family"),
            (
                run.family_alias_id.as_str(),
                "w2-run-depends-on-family-alias",
            ),
            (
                revised_policy_id.as_str(),
                "w2-run-depends-on-revised-policy",
            ),
            (plan_id.as_str(), "w2-run-depends-on-resource-plan"),
            (
                run.multiple_testing_snapshot_id.as_str(),
                "w2-run-depends-on-multiple-testing",
            ),
        ] {
            track(run_artifact_id, to, kind, run_source)?;
        }
    }
    validate_exact_outgoing_dependencies(store, &source_ids, &expected_edge_ids)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Legacy W2 cohort replay expectation builder threads plan, policy, and statistical thresholds"
)]
fn cohort_replay_expectations(
    plan: &W2StatisticalResourcePlan,
    family: &FactorFamily,
    alias: &FactorFamilyAlias,
    policy: &FactorFamilyPolicy,
    cohort: &FactorCohort,
    multiple_testing: &MultipleTestingSnapshot,
    attempts: &[HypothesisAttempt],
    links: &[CohortAttemptLink],
    oos: &[OutOfSampleLedgerEntry],
    similarity: Option<&SimilarityMeasurementSet>,
) -> Result<Vec<ReplayedStageExpectation>, LabError> {
    let (has_selected_new_representative, selected_new_representative_proof) = plan
        .selected_new_representative_set_fingerprint(multiple_testing)
        .map_err(|error| {
            owner_error(
                "W2 replay selected-new representatives",
                format!("{error:?}"),
            )
        })?;
    if similarity.is_some() != has_selected_new_representative {
        return Err(owner_error(
            "W2 replay similarity presence",
            "measurement presence does not match selected new representatives",
        ));
    }
    let mut expected = Vec::new();
    expected
        .try_reserve_exact(plan.stages.len().saturating_sub(1))
        .map_err(|_| LabError::ResourceLimit {
            detail: "W2 replay expectation allocation failed".to_string(),
        })?;
    let mut attempt_index = 0_usize;
    let mut link_index = 0_usize;
    let mut oos_index = 0_usize;
    for stage in &plan.stages[..plan.stages.len().saturating_sub(1)] {
        match &stage.stage {
            W2StatisticalStage::HoldoutCandidate {
                candidate_ordinal, ..
            } => {
                let bound = plan
                    .candidate_bounds
                    .get(usize::try_from(*candidate_ordinal).map_err(|_| {
                        LabError::ResourceLimit {
                            detail: "W2 candidate ordinal exceeds addressable memory".to_string(),
                        }
                    })?)
                    .ok_or_else(|| owner_error("W2 replay receipts", "candidate bound absent"))?;
                if let Some(alias) = plan
                    .alias_declarations
                    .iter()
                    .find(|alias| alias.candidate_ordinal() == *candidate_ordinal)
                {
                    expected.push(ReplayedStageExpectation::Skipped(
                        W2StageSkipReason::ExactAlias,
                        alias.deterministic_fingerprint().to_string(),
                    ));
                } else {
                    expected.push(ReplayedStageExpectation::Completed(
                        bound
                            .holdout_owner_fingerprint(&stage.stage)
                            .map_err(|error| {
                                owner_error("W2 replay holdout receipt", format!("{error:?}"))
                            })?,
                    ));
                }
            }
            W2StatisticalStage::CohortStatistics => {
                expected.push(ReplayedStageExpectation::Completed(
                    stage_actual_fingerprint(
                        &stage.stage,
                        &[
                            family.id.as_str(),
                            policy.id.as_str(),
                            cohort.id.as_str(),
                            &multiple_testing.deterministic_fingerprint,
                        ],
                    )
                    .map_err(|error| {
                        owner_error("W2 replay cohort receipt", format!("{error:?}"))
                    })?,
                ))
            }
            W2StatisticalStage::SimilarityMeasurement => {
                if let Some(value) = similarity {
                    expected.push(ReplayedStageExpectation::Completed(
                        stage_actual_fingerprint(
                            &stage.stage,
                            &[
                                value.family_id.as_str(),
                                value.cohort_id.as_str(),
                                value.multiple_testing_snapshot_id.as_str(),
                                &value.deterministic_fingerprint,
                            ],
                        )
                        .map_err(|error| {
                            owner_error("W2 replay similarity receipt", format!("{error:?}"))
                        })?,
                    ));
                } else {
                    expected.push(ReplayedStageExpectation::Skipped(
                        W2StageSkipReason::NoSelectedSimilarity,
                        selected_new_representative_proof.clone(),
                    ));
                }
            }
            W2StatisticalStage::OwnerEncoding { owner_kind, .. } => {
                let expectation = match owner_kind.as_str() {
                    "factor-family" => owner_stage_expectation(
                        &stage.stage,
                        family.id.as_str(),
                        &family.deterministic_fingerprint,
                        &family.encode_canonical().map_err(|error| {
                            owner_error("W2 replay family encode", format!("{error:?}"))
                        })?,
                    )?,
                    "factor-family-alias" => owner_stage_expectation(
                        &stage.stage,
                        alias.id.as_str(),
                        &alias.deterministic_fingerprint,
                        &alias.encode_canonical().map_err(|error| {
                            owner_error("W2 replay alias encode", format!("{error:?}"))
                        })?,
                    )?,
                    "factor-family-policy" => owner_stage_expectation(
                        &stage.stage,
                        policy.id.as_str(),
                        &policy.deterministic_fingerprint,
                        &policy.encode_canonical().map_err(|error| {
                            owner_error("W2 replay policy encode", format!("{error:?}"))
                        })?,
                    )?,
                    "factor-cohort" => owner_stage_expectation(
                        &stage.stage,
                        cohort.id.as_str(),
                        &cohort.deterministic_fingerprint,
                        &cohort.encode_canonical().map_err(|error| {
                            owner_error("W2 replay cohort encode", format!("{error:?}"))
                        })?,
                    )?,
                    "factor-hypothesis-attempt" => {
                        let value = attempts.get(attempt_index).ok_or_else(|| {
                            owner_error("W2 replay receipts", "attempt owner absent")
                        })?;
                        attempt_index += 1;
                        owner_stage_expectation(
                            &stage.stage,
                            value.id.as_str(),
                            &value.deterministic_fingerprint,
                            &value.encode_canonical().map_err(|error| {
                                owner_error("W2 replay attempt encode", format!("{error:?}"))
                            })?,
                        )?
                    }
                    "factor-cohort-attempt-link" => {
                        let value = links.get(link_index).ok_or_else(|| {
                            owner_error("W2 replay receipts", "link owner absent")
                        })?;
                        link_index += 1;
                        owner_stage_expectation(
                            &stage.stage,
                            value.id.as_str(),
                            &value.deterministic_fingerprint,
                            &value.encode_canonical().map_err(|error| {
                                owner_error("W2 replay link encode", format!("{error:?}"))
                            })?,
                        )?
                    }
                    "factor-multiple-testing-snapshot" => owner_stage_expectation(
                        &stage.stage,
                        multiple_testing.id.as_str(),
                        &multiple_testing.deterministic_fingerprint,
                        &multiple_testing.encode_canonical().map_err(|error| {
                            owner_error("W2 replay multiple-testing encode", format!("{error:?}"))
                        })?,
                    )?,
                    "factor-oos-ledger-entry" => {
                        let value = oos
                            .get(oos_index)
                            .ok_or_else(|| owner_error("W2 replay receipts", "OOS owner absent"))?;
                        oos_index += 1;
                        owner_stage_expectation(
                            &stage.stage,
                            value.id.as_str(),
                            &value.deterministic_fingerprint,
                            &value.encode_canonical().map_err(|error| {
                                owner_error("W2 replay OOS encode", format!("{error:?}"))
                            })?,
                        )?
                    }
                    "factor-similarity-measurement" => match similarity {
                        Some(value) => owner_stage_expectation(
                            &stage.stage,
                            &value.deterministic_fingerprint,
                            &value.deterministic_fingerprint,
                            &value.encode_canonical().map_err(|error| {
                                owner_error("W2 replay similarity encode", format!("{error:?}"))
                            })?,
                        )?,
                        None => ReplayedStageExpectation::Skipped(
                            W2StageSkipReason::AbsentSimilarityEncoding,
                            selected_new_representative_proof.clone(),
                        ),
                    },
                    "w2-statistical-resource-plan" => owner_stage_expectation(
                        &stage.stage,
                        &plan.deterministic_fingerprint,
                        &plan.deterministic_fingerprint,
                        &plan.encode_canonical().map_err(|error| {
                            owner_error("W2 replay plan encode", format!("{error:?}"))
                        })?,
                    )?,
                    _ => {
                        return Err(owner_error(
                            "W2 replay receipts",
                            "unexpected cohort owner stage",
                        ));
                    }
                };
                expected.push(expectation);
            }
            W2StatisticalStage::PolicyRevision => {
                return Err(owner_error(
                    "W2 replay receipts",
                    "policy stage in cohort plan",
                ));
            }
        }
    }
    if attempt_index != attempts.len() || link_index != links.len() || oos_index != oos.len() {
        return Err(owner_error(
            "W2 replay receipts",
            "owner stage roster was not consumed exactly",
        ));
    }
    Ok(expected)
}

fn policy_replay_expectations(
    plan: &W2StatisticalResourcePlan,
    family: &FactorFamily,
    alias: &FactorFamilyAlias,
    prior_policy: &FactorFamilyPolicy,
    revised_policy: &FactorFamilyPolicy,
    multiple_testing: &MultipleTestingSnapshot,
) -> Result<Vec<ReplayedStageExpectation>, LabError> {
    let mut expected = Vec::new();
    expected
        .try_reserve_exact(plan.stages.len().saturating_sub(1))
        .map_err(|_| LabError::ResourceLimit {
            detail: "W2 policy replay expectation allocation failed".to_string(),
        })?;
    for stage in &plan.stages[..plan.stages.len().saturating_sub(1)] {
        let expectation = match &stage.stage {
            W2StatisticalStage::PolicyRevision => ReplayedStageExpectation::Completed(
                stage_actual_fingerprint(
                    &stage.stage,
                    &[
                        family.id.as_str(),
                        prior_policy.id.as_str(),
                        revised_policy.id.as_str(),
                        &plan.ledger_bound.prior_attempt_set_fingerprint,
                        &plan.ledger_bound.prior_oos_set_fingerprint,
                        &multiple_testing.deterministic_fingerprint,
                    ],
                )
                .map_err(|error| owner_error("W2 replay policy receipt", format!("{error:?}")))?,
            ),
            W2StatisticalStage::OwnerEncoding { owner_kind, .. } => match owner_kind.as_str() {
                "factor-family" => owner_stage_expectation(
                    &stage.stage,
                    family.id.as_str(),
                    &family.deterministic_fingerprint,
                    &family.encode_canonical().map_err(|error| {
                        owner_error("W2 replay policy family encode", format!("{error:?}"))
                    })?,
                )?,
                "factor-family-alias" => owner_stage_expectation(
                    &stage.stage,
                    alias.id.as_str(),
                    &alias.deterministic_fingerprint,
                    &alias.encode_canonical().map_err(|error| {
                        owner_error("W2 replay policy alias encode", format!("{error:?}"))
                    })?,
                )?,
                "factor-family-policy" => owner_stage_expectation(
                    &stage.stage,
                    revised_policy.id.as_str(),
                    &revised_policy.deterministic_fingerprint,
                    &revised_policy.encode_canonical().map_err(|error| {
                        owner_error("W2 replay revised policy encode", format!("{error:?}"))
                    })?,
                )?,
                "factor-multiple-testing-snapshot" => owner_stage_expectation(
                    &stage.stage,
                    multiple_testing.id.as_str(),
                    &multiple_testing.deterministic_fingerprint,
                    &multiple_testing.encode_canonical().map_err(|error| {
                        owner_error(
                            "W2 replay policy multiple-testing encode",
                            format!("{error:?}"),
                        )
                    })?,
                )?,
                "w2-statistical-resource-plan" => owner_stage_expectation(
                    &stage.stage,
                    &plan.deterministic_fingerprint,
                    &plan.deterministic_fingerprint,
                    &plan.encode_canonical().map_err(|error| {
                        owner_error("W2 replay policy plan encode", format!("{error:?}"))
                    })?,
                )?,
                _ => {
                    return Err(owner_error(
                        "W2 replay policy receipts",
                        "unexpected policy owner stage",
                    ));
                }
            },
            _ => {
                return Err(owner_error(
                    "W2 replay policy receipts",
                    "non-policy statistical stage in policy plan",
                ));
            }
        };
        expected.push(expectation);
    }
    Ok(expected)
}

pub fn replay_committed_w2_cohort_run(
    store: &FactorWarehouseStore,
    run_artifact_id: &WarehouseArtifactId,
) -> Result<ReplayedW2CohortRun, LabError> {
    let run_bytes = read_committed_artifact(
        store,
        run_artifact_id,
        "w2-statistical-run",
        "w2-statistical-run-1",
        None,
    )?;
    let run = W2StatisticalRunRecord::decode_canonical(&run_bytes)
        .map_err(|error| owner_error("W2 run decode", format!("{error:?}")))?;
    let plan_bytes = read_evidence_ref(
        store,
        &run.resource_plan,
        "w2-statistical-resource-plan",
        "w2-statistical-resource-plan-1",
    )?;
    let plan = W2StatisticalResourcePlan::decode_canonical(&plan_bytes)
        .map_err(|error| owner_error("W2 plan decode", format!("{error:?}")))?;
    run.validate_against_plan(&plan)
        .map_err(|error| owner_error("W2 run/plan join", format!("{error:?}")))?;

    let family = FactorFamily::decode_canonical(&read_semantic_owner(
        store,
        WarehouseEntityKind::Family,
        run.family_id.as_str(),
        "factor-family",
        "factor-family-1",
    )?)
    .map_err(|error| owner_error("W2 family decode", format!("{error:?}")))?;
    let family_alias = FactorFamilyAlias::decode_canonical(&read_semantic_owner(
        store,
        WarehouseEntityKind::FamilyAlias,
        run.family_alias_id.as_str(),
        "factor-family-alias",
        "factor-family-alias-1",
    )?)
    .map_err(|error| owner_error("W2 family alias decode", format!("{error:?}")))?;
    if family.id != run.family_id
        || family_alias.id != run.family_alias_id
        || family_alias.family_id != family.id
        || family_alias.deterministic_fingerprint != run.family_alias_fingerprint
    {
        return Err(owner_error("W2 run owners", "family/alias join failed"));
    }
    let (cohort_id, policy_id) = match (&run.trigger, &plan.trigger) {
        (
            W2StatisticalRunTrigger::Cohort { cohort_id, .. },
            W2ResourceTrigger::Cohort { policy_id, .. },
        ) => (cohort_id, policy_id),
        _ => return Err(owner_error("W2 run", "run is not a cohort trigger")),
    };
    let policy = FactorFamilyPolicy::decode_canonical(&read_semantic_owner(
        store,
        WarehouseEntityKind::FamilyPolicy,
        policy_id.as_str(),
        "factor-family-policy",
        "factor-family-policy-1",
    )?)
    .map_err(|error| owner_error("W2 policy decode", format!("{error:?}")))?;
    let cohort = FactorCohort::decode_canonical(&read_semantic_owner(
        store,
        WarehouseEntityKind::Cohort,
        cohort_id.as_str(),
        "factor-cohort",
        "factor-cohort-1",
    )?)
    .map_err(|error| owner_error("W2 cohort decode", format!("{error:?}")))?;
    cohort
        .validate(&family, &policy)
        .map_err(|error| owner_error("W2 cohort join", format!("{error:?}")))?;
    let multiple_testing = MultipleTestingSnapshot::decode_canonical(&read_semantic_owner(
        store,
        WarehouseEntityKind::MultipleTestingSnapshot,
        run.multiple_testing_snapshot_id.as_str(),
        "factor-multiple-testing-snapshot",
        "factor-multiple-testing-snapshot-1",
    )?)
    .map_err(|error| owner_error("W2 multiple-testing decode", format!("{error:?}")))?;
    if multiple_testing.family_id != family.id
        || multiple_testing.policy_id != policy.id
        || multiple_testing.deterministic_fingerprint != run.multiple_testing_fingerprint
    {
        return Err(owner_error("W2 run owners", "multiple-testing join failed"));
    }

    let mut prior_attempts = Vec::new();
    prior_attempts
        .try_reserve_exact(plan.ledger_bound.ordered_prior_attempt_ids.len())
        .map_err(|_| LabError::ResourceLimit {
            detail: "W2 replay prior-attempt roster allocation failed".to_string(),
        })?;
    for id in &plan.ledger_bound.ordered_prior_attempt_ids {
        let value = HypothesisAttempt::decode_canonical(&read_semantic_owner(
            store,
            WarehouseEntityKind::HypothesisAttempt,
            id.as_str(),
            "factor-hypothesis-attempt",
            "factor-hypothesis-attempt-1",
        )?)
        .map_err(|error| owner_error("W2 prior attempt decode", format!("{error:?}")))?;
        if value.id != *id || value.family_id != family.id {
            return Err(owner_error(
                "W2 prior attempt replay",
                "prior attempt owner join failed",
            ));
        }
        prior_attempts.push(value);
    }
    let mut prior_links = Vec::new();
    prior_links
        .try_reserve_exact(plan.ledger_bound.ordered_prior_link_ids.len())
        .map_err(|_| LabError::ResourceLimit {
            detail: "W2 replay prior-link roster allocation failed".to_string(),
        })?;
    for id in &plan.ledger_bound.ordered_prior_link_ids {
        let value = CohortAttemptLink::decode_canonical(&read_semantic_owner(
            store,
            WarehouseEntityKind::CohortAttemptLink,
            id.as_str(),
            "factor-cohort-attempt-link",
            "factor-cohort-attempt-link-1",
        )?)
        .map_err(|error| owner_error("W2 prior link decode", format!("{error:?}")))?;
        if value.id != *id {
            return Err(owner_error(
                "W2 prior link replay",
                "prior link owner join failed",
            ));
        }
        prior_links.push(value);
    }
    let mut prior_oos = Vec::new();
    prior_oos
        .try_reserve_exact(plan.ledger_bound.ordered_prior_oos_entry_ids.len())
        .map_err(|_| LabError::ResourceLimit {
            detail: "W2 replay prior-OOS roster allocation failed".to_string(),
        })?;
    for id in &plan.ledger_bound.ordered_prior_oos_entry_ids {
        let value = OutOfSampleLedgerEntry::decode_canonical(&read_semantic_owner(
            store,
            WarehouseEntityKind::OutOfSampleLedgerEntry,
            id.as_str(),
            "factor-oos-ledger-entry",
            "factor-oos-ledger-entry-1",
        )?)
        .map_err(|error| owner_error("W2 prior OOS decode", format!("{error:?}")))?;
        if value.id != *id || value.family_id != family.id {
            return Err(owner_error(
                "W2 prior OOS replay",
                "prior OOS owner join failed",
            ));
        }
        prior_oos.push(value);
    }

    let mut replay_execution = Arc::new(plan.clone())
        .begin_execution()
        .map_err(|error| owner_error("W2 statistical replay", format!("{error:?}")))?;
    replay_execution
        .bind_cohort_owner_inputs(&family, &family_alias, &policy, &cohort)
        .map_err(|error| owner_error("W2 cohort owner replay", format!("{error:?}")))?;
    let is_streamed = plan.streamed_allocation.is_some();
    let (recomputed_cohort, streamed_similarity) = if is_streamed {
        recompute_streamed_committed_cohort(
            store,
            &plan,
            &mut replay_execution,
            &family,
            &policy,
            &cohort,
            &prior_attempts,
            &prior_links,
            &prior_oos,
        )?
    } else {
        let mut holdout_completions = Vec::new();
        holdout_completions
            .try_reserve_exact(plan.candidate_bounds.len())
            .map_err(|_| LabError::ResourceLimit {
                detail: "W2 replay holdout roster allocation failed".to_string(),
            })?;
        for bound in &plan.candidate_bounds {
            let owner =
                replay_phase_one_candidate_owner(store, bound, family.research_scope_id.clone())?;
            if plan
                .alias_declarations
                .iter()
                .any(|alias| alias.candidate_ordinal() == bound.candidate_ordinal)
            {
                replay_execution
                    .skip_exact_alias_holdout(&bound.candidate_id)
                    .map_err(|error| {
                        owner_error("W2 replay alias holdout", format!("{error:?}"))
                    })?;
                continue;
            }
            holdout_completions.push(
                replay_holdout_from_committed_bound(
                    &mut replay_execution,
                    bound.candidate_ordinal,
                    owner.value,
                    &owner.report,
                    owner.binding,
                )
                .map_err(|error| owner_error("W2 holdout recompute", format!("{error:?}")))?
                .completion,
            );
        }
        let recomputed_cohort = test_factor_cohort(
            &mut replay_execution,
            CohortTestInput {
                family: family.clone(),
                policy: policy.clone(),
                cohort: cohort.clone(),
                holdout_completions,
                prior_attempts: prior_attempts.clone(),
                prior_links: prior_links.clone(),
                prior_out_of_sample_entries: prior_oos.clone(),
            },
        )
        .map_err(|error| owner_error("W2 cohort recompute", format!("{error:?}")))?;
        (recomputed_cohort, None)
    };
    if recomputed_cohort.multiple_testing != multiple_testing {
        return Err(owner_error(
            "W2 cohort recompute",
            "persisted multiple-testing result differs from owner recomputation",
        ));
    }

    let mut attempts = Vec::new();
    attempts
        .try_reserve_exact(run.ordered_attempt_ids.len())
        .map_err(|_| LabError::ResourceLimit {
            detail: "W2 replay attempt roster allocation failed".to_string(),
        })?;
    for id in &run.ordered_attempt_ids {
        let value = HypothesisAttempt::decode_canonical(&read_semantic_owner(
            store,
            WarehouseEntityKind::HypothesisAttempt,
            id.as_str(),
            "factor-hypothesis-attempt",
            "factor-hypothesis-attempt-1",
        )?)
        .map_err(|error| owner_error("W2 attempt decode", format!("{error:?}")))?;
        if value.id != *id || value.family_id != family.id {
            return Err(owner_error("W2 run owners", "attempt join failed"));
        }
        attempts.push(value);
    }
    let mut links = Vec::new();
    links
        .try_reserve_exact(run.ordered_link_ids.len())
        .map_err(|_| LabError::ResourceLimit {
            detail: "W2 replay link roster allocation failed".to_string(),
        })?;
    for id in &run.ordered_link_ids {
        let value = CohortAttemptLink::decode_canonical(&read_semantic_owner(
            store,
            WarehouseEntityKind::CohortAttemptLink,
            id.as_str(),
            "factor-cohort-attempt-link",
            "factor-cohort-attempt-link-1",
        )?)
        .map_err(|error| owner_error("W2 link decode", format!("{error:?}")))?;
        if value.id != *id || value.cohort_id != cohort.id {
            return Err(owner_error("W2 run owners", "link join failed"));
        }
        links.push(value);
    }
    let mut out_of_sample_entries = Vec::new();
    out_of_sample_entries
        .try_reserve_exact(run.ordered_oos_entry_ids.len())
        .map_err(|_| LabError::ResourceLimit {
            detail: "W2 replay OOS roster allocation failed".to_string(),
        })?;
    for id in &run.ordered_oos_entry_ids {
        let value = OutOfSampleLedgerEntry::decode_canonical(&read_semantic_owner(
            store,
            WarehouseEntityKind::OutOfSampleLedgerEntry,
            id.as_str(),
            "factor-oos-ledger-entry",
            "factor-oos-ledger-entry-1",
        )?)
        .map_err(|error| owner_error("W2 OOS decode", format!("{error:?}")))?;
        if value.id != *id || value.family_id != family.id || value.cohort_id != cohort.id {
            return Err(owner_error("W2 run owners", "OOS join failed"));
        }
        out_of_sample_entries.push(value);
    }
    for link in &links {
        if !(attempts.iter().chain(prior_attempts.iter()))
            .any(|attempt| attempt.id == link.attempt_id)
            || !(out_of_sample_entries.iter().chain(prior_oos.iter()))
                .any(|entry| entry.id == link.out_of_sample_entry_id)
        {
            return Err(owner_error("W2 run owners", "link endpoint join failed"));
        }
    }
    if recomputed_cohort.new_attempts != attempts
        || recomputed_cohort.finalized_links != links
        || recomputed_cohort.out_of_sample_entries != out_of_sample_entries
    {
        return Err(owner_error(
            "W2 cohort recompute",
            "persisted attempt/link/OOS owners differ from statistical recomputation",
        ));
    }
    let similarity = match &run.trigger {
        W2StatisticalRunTrigger::Cohort {
            similarity_measurement: Some(reference),
            ..
        } => {
            let value = SimilarityMeasurementSet::decode_canonical(&read_evidence_ref(
                store,
                reference,
                "factor-similarity-measurement",
                "factor-similarity-measurement-1",
            )?)
            .map_err(|error| owner_error("W2 similarity decode", format!("{error:?}")))?;
            if value.family_id != family.id
                || value.cohort_id != cohort.id
                || value.multiple_testing_snapshot_id != multiple_testing.id
                || value.multiple_testing_fingerprint != multiple_testing.deterministic_fingerprint
            {
                return Err(owner_error("W2 run owners", "similarity join failed"));
            }
            Some(value)
        }
        W2StatisticalRunTrigger::Cohort {
            similarity_measurement: None,
            ..
        } => None,
        W2StatisticalRunTrigger::PolicyRevision { .. } => {
            return Err(owner_error("W2 run", "run is not a cohort trigger"));
        }
    };
    let recomputed_similarity = if is_streamed {
        streamed_similarity
    } else if recomputed_cohort.selected_similarity_candidates.is_empty() {
        replay_execution
            .skip_no_selected_similarity(&multiple_testing)
            .map_err(|error| owner_error("W2 similarity skip replay", format!("{error:?}")))?;
        None
    } else {
        let mut peers = Vec::new();
        peers
            .try_reserve_exact(plan.peer_bounds.len())
            .map_err(|_| LabError::ResourceLimit {
                detail: "W2 replay peer roster allocation failed".to_string(),
            })?;
        for bound in &plan.peer_bounds {
            let owner = replay_phase_one_peer_owner(store, bound)?;
            peers.push(PeerSimilarityInput {
                release_id: bound.release_id.clone(),
                value: owner.value,
            });
        }
        let (reference_window, inference_declaration) = match &plan.trigger {
            W2ResourceTrigger::Cohort {
                reference_window,
                inference_declaration,
                ..
            } => (*reference_window, inference_declaration.clone()),
            W2ResourceTrigger::PolicyRevision { .. } => {
                return Err(owner_error("W2 similarity replay", "cohort plan is absent"));
            }
        };
        Some(
            measure_factor_similarity(
                &mut replay_execution,
                SimilarityInput {
                    family: family.clone(),
                    cohort: cohort.clone(),
                    multiple_testing: multiple_testing.clone(),
                    candidates: recomputed_cohort.selected_similarity_candidates.clone(),
                    peers,
                    reference_window,
                    inference_declaration,
                    code_git_hash: plan.code_git_hash.clone(),
                },
            )
            .map_err(|error| owner_error("W2 similarity recompute", format!("{error:?}")))?
            .measurement,
        )
    };
    if recomputed_similarity != similarity {
        return Err(owner_error(
            "W2 similarity recompute",
            "persisted similarity result differs from owner recomputation",
        ));
    }
    let expected_outcomes = cohort_replay_expectations(
        &plan,
        &family,
        &family_alias,
        &policy,
        &cohort,
        &multiple_testing,
        &attempts,
        &links,
        &out_of_sample_entries,
        similarity.as_ref(),
    )?;
    validate_replayed_outcomes(&run, &plan, &expected_outcomes)?;
    validate_cohort_dependencies(store, run_artifact_id, &run, &plan, similarity.as_ref())?;
    Ok(ReplayedW2CohortRun {
        run,
        plan,
        family,
        family_alias,
        policy,
        cohort,
        multiple_testing,
        attempts,
        links,
        out_of_sample_entries,
        similarity,
    })
}

pub fn replay_committed_release_input(
    store: &FactorWarehouseStore,
    release_id: &FactorReleaseId,
) -> Result<CheckedFactorReleaseInput, LabError> {
    let row = read_unique_inline_owner(
        store,
        WarehouseEntityKind::Release,
        release_id.as_str(),
        "factor-release-input-1",
    )?;
    if row.source_fingerprint != release_id.as_str() {
        return Err(owner_error(
            "factor release projection",
            "release row source does not equal the stable release id",
        ));
    }
    CheckedFactorReleaseInput::decode_canonical(&row.payload, &OperatorRegistry::platform())
        .map_err(|error| owner_error("factor release projection", format!("{error:?}")))
}

pub fn replay_current_release_inputs(
    store: &FactorWarehouseStore,
) -> Result<Vec<CheckedFactorReleaseInput>, LabError> {
    let view = match store.committed_view() {
        Ok(view) => view,
        Err(PersistenceError::NotFound) => return Ok(Vec::new()),
        Err(error) => return Err(owner_error("factor restart view", error.to_string())),
    };
    let mut inputs = Vec::new();
    let mut after = None;
    loop {
        let page = view
            .query_family_index(
                &view.head().family_id,
                FamilyQueryIndexKind::CurrentReleases,
                after.as_ref(),
                store.config().max_query_rows,
            )
            .map_err(|error| owner_error("factor restart current index", error.to_string()))?;
        inputs
            .try_reserve(page.entries.len())
            .map_err(|_| LabError::ResourceLimit {
                detail: "factor restart release allocation failed".to_string(),
            })?;
        for entry in &page.entries {
            let release_id = FactorReleaseId::parse(
                std::str::from_utf8(&entry.key)
                    .map_err(|_| owner_error("factor restart release", "id is not UTF-8"))?
                    .to_string(),
            )
            .map_err(|error| owner_error("factor restart release", format!("{error:?}")))?;
            inputs.push(replay_committed_release_input(store, &release_id)?);
        }
        after = page.next;
        if after.is_none() {
            break;
        }
    }
    inputs.sort_unstable_by(|left, right| {
        left.release()
            .revision
            .cmp(&right.release().revision)
            .then_with(|| left.release().id.cmp(&right.release().id))
    });
    Ok(inputs)
}

pub fn restore_registry_from_committed_w3(
    store: &FactorWarehouseStore,
    registry: &mut FactorRegistry,
) -> Result<(), LabError> {
    let view = match store.committed_view() {
        Ok(view) => view,
        Err(PersistenceError::NotFound) => return Ok(()),
        Err(error) => return Err(owner_error("W3 restart view", error.to_string())),
    };
    let family_id = HypothesisFamilyId::parse(view.head().family_id.as_str().to_string())
        .map_err(|error| owner_error("W3 restart family", format!("{error:?}")))?;
    let replay = replay_w3_decision_history(store, &family_id).map_err(map_w3_replay_error)?;
    for event in &replay.factor_events {
        apply_committed_factor_event(store, registry, event)?;
    }
    Ok(())
}

fn factor_batch_resource_plan(plan: &W2StatisticalResourcePlan) -> FactorBatchResourcePlan {
    let stage_budgets = plan
        .stages
        .iter()
        .map(|stage| FactorBatchAllocationBudget {
            stage: match stage.stage {
                W2StatisticalStage::HoldoutCandidate { .. } => {
                    FactorBatchAllocationStage::PhaseOneRepresentative
                }
                W2StatisticalStage::CohortStatistics | W2StatisticalStage::PolicyRevision => {
                    FactorBatchAllocationStage::MultipleTesting
                }
                W2StatisticalStage::SimilarityMeasurement => {
                    FactorBatchAllocationStage::SimilarityStreaming
                }
                W2StatisticalStage::OwnerEncoding { .. } => {
                    FactorBatchAllocationStage::ArtifactWritePass
                }
            },
            requested_bytes: stage.planned_peak_bytes,
            allocation_budget_bytes: stage.allocation_budget_bytes,
        })
        .collect::<Vec<_>>();
    let per_representative_peak_bytes = plan
        .stages
        .iter()
        .filter_map(|stage| {
            matches!(stage.stage, W2StatisticalStage::HoldoutCandidate { .. })
                .then_some(stage.planned_peak_bytes)
        })
        .max()
        .unwrap_or(0);
    let shared_peak_bytes = plan
        .stages
        .iter()
        .filter_map(|stage| {
            (!matches!(stage.stage, W2StatisticalStage::HoldoutCandidate { .. }))
                .then_some(stage.planned_peak_bytes)
        })
        .max()
        .unwrap_or(0);
    FactorBatchResourcePlan {
        max_task_allocation_bytes: plan.max_task_allocation_bytes,
        stage_budgets,
        shared_peak_bytes,
        per_representative_peak_bytes,
        planned_parallel_representatives: 1,
        cpu_permits: 1,
        planned_peak_bytes: plan
            .stages
            .iter()
            .map(|stage| stage.planned_peak_bytes)
            .max()
            .unwrap_or(0),
        deterministic_fingerprint: plan.deterministic_fingerprint.clone(),
    }
}

fn current_event_for_release<'a>(
    events: &'a [FactorDecisionEvent],
    release_id: &FactorReleaseId,
) -> Result<&'a FactorDecisionEvent, LabError> {
    events
        .iter()
        .filter(|event| &event.release_id == release_id)
        .max_by_key(|event| event.sequence)
        .ok_or_else(|| owner_error("factor batch report", "release decision history is absent"))
}

// Projection inputs deliberately remain explicit so every persisted owner
// join is visible at the only record-construction site.
#[allow(
    clippy::too_many_arguments,
    reason = "Legacy factor warehouse record projection threads store, registry, and view metadata"
)]
fn projected_record(
    store: &FactorWarehouseStore,
    registry: &FactorRegistry,
    history: &ReplayedW3DecisionHistory,
    event: &FactorDecisionEvent,
    publication_id: &WarehouseBatchId,
    current_event_id: &alfars_contracts::domain_ids::audit::DecisionEventId,
    hypothesis: Option<&AdjustedHypothesis>,
    power: Option<&PowerEvidence>,
    oos: Option<&OutOfSampleLedgerEntry>,
) -> Result<FactorWarehouseRecord, LabError> {
    let release = replay_committed_release_input(store, &event.release_id)?;
    let local_factor_id = registry
        .local_id(&event.release_id)
        .cloned()
        .ok_or_else(|| owner_error("factor batch report", "release has no process-local id"))?;
    let aliases = history
        .candidate_aliases
        .iter()
        .filter(|(_, candidate)| candidate.release_id == event.release_id)
        .cloned()
        .collect::<Vec<_>>();
    let aliases = project_candidate_aliases(&event.release_id, &aliases)
        .map_err(|error| owner_error("factor batch alias projection", format!("{error:?}")))?;
    Ok(FactorWarehouseRecord {
        release_id: event.release_id.clone(),
        definition_id: release.definition().id.clone(),
        display_name: aliases.display_name,
        alias_count: usize::try_from(aliases.alias_count).map_err(|_| LabError::ResourceLimit {
            detail: "factor alias count exceeds addressable memory".to_string(),
        })?,
        tags: aliases.sorted_tags,
        local_factor_id,
        family_id: event
            .family_id
            .clone()
            .or_else(|| {
                history
                    .family_events
                    .last()
                    .map(|value| value.family_id.clone())
            })
            .ok_or_else(|| owner_error("factor batch report", "current decision has no family"))?,
        policy_id: event
            .policy_id
            .clone()
            .or_else(|| {
                history
                    .family_events
                    .last()
                    .map(|value| value.policy_id.clone())
            })
            .ok_or_else(|| owner_error("factor batch report", "current decision has no policy"))?,
        cohort_id: event.cohort_id.clone(),
        attempt_id: event.attempt_id.clone(),
        value_id: event.value_id.clone(),
        performance_id: event.performance_id.clone(),
        warehouse_batch_id: publication_id.clone(),
        decision_event_id: event.id.clone(),
        decision: event.decision,
        admission_rejections: event.admission_rejections.clone(),
        lifecycle: event.to_lifecycle,
        freshness: event.to_freshness,
        adjusted_q_value: hypothesis.map(|value| value.adjusted_q_value),
        observed_effect: hypothesis.and_then(|value| value.observed_effect),
        power_status: power.map(|value| value.status.clone()),
        out_of_sample_verdict: oos.map(|value| value.verdict),
        actor: event.actor.clone(),
        reason: event.reason.clone(),
        event_sequence: event.sequence,
        at_micros: event.at_micros,
        is_current: &event.id == current_event_id,
    })
}

pub fn reconstruct_factor_batch_report(
    store: &FactorWarehouseStore,
    registry: &FactorRegistry,
    batch_id: &WarehouseBatchId,
) -> Result<FactorBatchReport, LabError> {
    let batch = store
        .committed_batch(batch_id)
        .map_err(|error| owner_error("factor batch report", error.to_string()))?;
    let mut run_artifacts = batch
        .rows
        .iter()
        .filter(|row| row.entity_kind == WarehouseEntityKind::ArtifactCommit)
        .filter_map(|row| {
            let manifest: WarehouseArtifactManifest = serde_json::from_slice(&row.payload).ok()?;
            (manifest.artifact_kind == "w2-statistical-run"
                && manifest.semantic_version == "w2-statistical-run-1")
                .then_some(manifest.id)
        })
        .collect::<Vec<_>>();
    run_artifacts.sort_unstable();
    run_artifacts.dedup();
    let [run_artifact_id] = run_artifacts.as_slice() else {
        return Err(owner_error(
            "factor batch report",
            "batch does not contain exactly one W2 statistical run artifact",
        ));
    };
    let run = W2StatisticalRunRecord::decode_canonical(&read_committed_artifact(
        store,
        run_artifact_id,
        "w2-statistical-run",
        "w2-statistical-run-1",
        None,
    )?)
    .map_err(|error| owner_error("factor batch run dispatch", format!("{error:?}")))?;
    match run.trigger {
        W2StatisticalRunTrigger::Cohort { .. } => {
            reconstruct_factor_cohort_report(store, registry, batch_id)
        }
        W2StatisticalRunTrigger::PolicyRevision { .. } => {
            reconstruct_factor_policy_report(store, registry, batch_id)
        }
    }
}

fn reconstruct_factor_cohort_report(
    store: &FactorWarehouseStore,
    registry: &FactorRegistry,
    batch_id: &WarehouseBatchId,
) -> Result<FactorBatchReport, LabError> {
    let batch = store
        .committed_batch(batch_id)
        .map_err(|error| owner_error("factor batch report", error.to_string()))?;
    let mut run_artifacts = batch
        .rows
        .iter()
        .filter(|row| row.entity_kind == WarehouseEntityKind::ArtifactCommit)
        .filter_map(|row| {
            let manifest: WarehouseArtifactManifest = serde_json::from_slice(&row.payload).ok()?;
            (manifest.artifact_kind == "w2-statistical-run"
                && manifest.semantic_version == "w2-statistical-run-1")
                .then_some(manifest.id)
        })
        .collect::<Vec<_>>();
    run_artifacts.sort_unstable();
    run_artifacts.dedup();
    let [run_artifact_id] = run_artifacts.as_slice() else {
        return Err(owner_error(
            "factor batch report",
            "batch does not contain exactly one W2 statistical run artifact",
        ));
    };
    let replayed = replay_committed_w2_cohort_run(store, run_artifact_id)?;
    let history =
        replay_w3_decision_history(store, &replayed.family.id).map_err(map_w3_replay_error)?;
    let factor_events = batch
        .rows
        .iter()
        .filter(|row| {
            row.entity_kind == WarehouseEntityKind::DecisionEvent
                && matches!(
                    row.semantic_version.as_str(),
                    "factor-decision-event-1" | "factor-decision-event-2"
                )
        })
        .map(|row| {
            decode_factor_decision_row(row)
                .map_err(|error| owner_error("factor batch decision", error.to_string()))
        })
        .collect::<Result<Vec<_>, LabError>>()?;

    let mut entries = Vec::new();
    entries
        .try_reserve_exact(replayed.links.len())
        .map_err(|_| LabError::ResourceLimit {
            detail: "factor batch report entry allocation failed".to_string(),
        })?;
    for link in &replayed.links {
        let release = replay_committed_release_input(store, &link.release_id)?;
        let local_factor_id = registry
            .local_id(&link.release_id)
            .cloned()
            .ok_or_else(|| owner_error("factor batch report", "release has no local id"))?;
        let hypothesis = replayed
            .multiple_testing
            .hypotheses
            .iter()
            .find(|value| value.attempt_id == link.attempt_id)
            .ok_or_else(|| owner_error("factor batch report", "hypothesis is absent"))?;
        let power = replayed
            .multiple_testing
            .powers
            .iter()
            .find(|value| value.attempt_id == link.attempt_id)
            .ok_or_else(|| owner_error("factor batch report", "power evidence is absent"))?;
        let oos = match replayed
            .out_of_sample_entries
            .iter()
            .find(|value| value.id == link.out_of_sample_entry_id)
        {
            Some(value) => value.clone(),
            None => OutOfSampleLedgerEntry::decode_canonical(&read_semantic_owner(
                store,
                WarehouseEntityKind::OutOfSampleLedgerEntry,
                link.out_of_sample_entry_id.as_str(),
                "factor-oos-ledger-entry",
                "factor-oos-ledger-entry-1",
            )?)
            .map_err(|error| owner_error("factor batch prior OOS", format!("{error:?}")))?,
        };
        let current = current_event_for_release(&history.factor_events, &link.release_id)?;
        let disposition = if let Some(basis) = link.exact_alias_basis {
            CandidateDisposition::ExactAlias {
                basis,
                representative_attempt_id: link.attempt_id.clone(),
            }
        } else {
            let event = factor_events
                .iter()
                .filter(|event| event.release_id == link.release_id)
                .max_by_key(|event| event.sequence)
                .ok_or_else(|| owner_error("factor batch report", "batch decision is absent"))?;
            match event.decision {
                FactorDecisionKind::Register => CandidateDisposition::Registered,
                FactorDecisionKind::Reject => CandidateDisposition::Rejected {
                    reasons: event.admission_rejections.clone(),
                },
                FactorDecisionKind::ConfirmValid => CandidateDisposition::KeptValid,
                FactorDecisionKind::MarkDue => CandidateDisposition::MarkedDue {
                    reason: alfars_contracts::domain_ids::expr::FactorDueReason::FamilyPolicyNoLongerPasses,
                },
                FactorDecisionKind::Revalidate => CandidateDisposition::Revalidated,
                FactorDecisionKind::ConfirmDue => CandidateDisposition::RemainsDue,
                _ => {
                    return Err(owner_error(
                        "factor batch report",
                        "candidate decision is not a cohort disposition",
                    ));
                }
            }
        };
        entries.push(FactorBatchEntry {
            candidate_id: link.candidate_id.clone(),
            definition_id: release.definition().id.clone(),
            release_id: link.release_id.clone(),
            local_factor_id,
            value_id: link.value_id.clone(),
            performance_id: link.performance_id.clone(),
            attempt_id: link.attempt_id.clone(),
            representative_id: link.attempt_id.clone(),
            disposition,
            lifecycle: current.to_lifecycle,
            freshness: current.to_freshness,
            p_value: hypothesis.p_value.clone(),
            effective_p_value: hypothesis.effective_p_value,
            adjusted_q_value: hypothesis.adjusted_q_value,
            observed_effect: hypothesis.observed_effect,
            minimum_effect: hypothesis.minimum_effect,
            meets_minimum_effect: hypothesis.meets_minimum_effect,
            power_status: power.status.clone(),
            out_of_sample_verdict: oos.verdict,
        });
    }
    entries.sort_unstable_by(|left, right| left.candidate_id.cmp(&right.candidate_id));

    let mut lifecycle_updates = Vec::new();
    for event in factor_events
        .iter()
        .filter(|event| event.decision != FactorDecisionKind::Reserve)
    {
        let hypothesis = event.attempt_id.as_ref().and_then(|id| {
            replayed
                .multiple_testing
                .hypotheses
                .iter()
                .find(|value| &value.attempt_id == id)
        });
        let power = event.attempt_id.as_ref().and_then(|id| {
            replayed
                .multiple_testing
                .powers
                .iter()
                .find(|value| &value.attempt_id == id)
        });
        let (_, _, pinned_oos, _) = event_statistics(store, event)?;
        let current = current_event_for_release(&history.factor_events, &event.release_id)?;
        lifecycle_updates.push(projected_record(
            store,
            registry,
            &history,
            event,
            batch_id,
            &current.id,
            hypothesis,
            power,
            pinned_oos.as_ref(),
        )?);
    }
    lifecycle_updates.sort_unstable_by(|left, right| left.release_id.cmp(&right.release_id));
    let mut decision_event_ids = factor_events
        .iter()
        .map(|event| event.id.clone())
        .collect::<Vec<_>>();
    decision_event_ids.sort_unstable();
    Ok(FactorBatchReport {
        family_id: replayed.family.id,
        policy_id: replayed.policy.id,
        trigger: replayed.multiple_testing.trigger,
        cohort_id: Some(replayed.cohort.id),
        warehouse_batch_id: batch.id,
        entries,
        lifecycle_updates,
        resource_plan: factor_batch_resource_plan(&replayed.plan),
        multiple_testing_fingerprint: replayed.multiple_testing.deterministic_fingerprint,
        similarity_fingerprint: replayed
            .similarity
            .map(|value| value.deterministic_fingerprint),
        decision_event_ids,
        source_batch_digest: batch.semantic_batch_digest,
    })
}

fn reconstruct_factor_policy_report(
    store: &FactorWarehouseStore,
    registry: &FactorRegistry,
    batch_id: &WarehouseBatchId,
) -> Result<FactorBatchReport, LabError> {
    let batch = store
        .committed_batch(batch_id)
        .map_err(|error| owner_error("factor policy report", error.to_string()))?;
    let mut run_artifacts = batch
        .rows
        .iter()
        .filter(|row| row.entity_kind == WarehouseEntityKind::ArtifactCommit)
        .filter_map(|row| {
            let manifest: WarehouseArtifactManifest = serde_json::from_slice(&row.payload).ok()?;
            (manifest.artifact_kind == "w2-statistical-run"
                && manifest.semantic_version == "w2-statistical-run-1")
                .then_some(manifest.id)
        })
        .collect::<Vec<_>>();
    run_artifacts.sort_unstable();
    run_artifacts.dedup();
    let [run_artifact_id] = run_artifacts.as_slice() else {
        return Err(owner_error(
            "factor policy report",
            "batch does not contain exactly one policy run artifact",
        ));
    };
    let replayed = replay_committed_w2_policy_run(store, run_artifact_id)?;
    let history =
        replay_w3_decision_history(store, &replayed.family.id).map_err(map_w3_replay_error)?;
    let mut factor_events = batch
        .rows
        .iter()
        .filter(|row| {
            row.entity_kind == WarehouseEntityKind::DecisionEvent
                && matches!(
                    row.semantic_version.as_str(),
                    "factor-decision-event-1" | "factor-decision-event-2"
                )
        })
        .map(|row| {
            decode_factor_decision_row(row)
                .map_err(|error| owner_error("factor policy decision", error.to_string()))
        })
        .collect::<Result<Vec<_>, LabError>>()?;
    factor_events.sort_unstable_by(|left, right| left.release_id.cmp(&right.release_id));
    let mut lifecycle_updates = Vec::new();
    lifecycle_updates
        .try_reserve_exact(factor_events.len())
        .map_err(|_| LabError::ResourceLimit {
            detail: "factor policy report update allocation failed".to_string(),
        })?;
    for event in &factor_events {
        let attempt_id = event
            .attempt_id
            .as_ref()
            .ok_or_else(|| owner_error("factor policy report", "attempt id is absent"))?;
        let hypothesis = replayed
            .multiple_testing
            .hypotheses
            .iter()
            .find(|value| &value.attempt_id == attempt_id)
            .ok_or_else(|| owner_error("factor policy report", "hypothesis is absent"))?;
        let power = replayed
            .multiple_testing
            .powers
            .iter()
            .find(|value| &value.attempt_id == attempt_id)
            .ok_or_else(|| owner_error("factor policy report", "power evidence is absent"))?;
        let oos = replayed
            .prior_out_of_sample_entries
            .iter()
            .find(|value| &value.attempt_id == attempt_id)
            .ok_or_else(|| owner_error("factor policy report", "OOS owner is absent"))?;
        let current = current_event_for_release(&history.factor_events, &event.release_id)?;
        lifecycle_updates.push(projected_record(
            store,
            registry,
            &history,
            event,
            batch_id,
            &current.id,
            Some(hypothesis),
            Some(power),
            Some(oos),
        )?);
    }
    let mut decision_event_ids = batch
        .rows
        .iter()
        .filter(|row| row.entity_kind == WarehouseEntityKind::DecisionEvent)
        .map(|row| {
            alfars_contracts::domain_ids::audit::DecisionEventId::parse(row.entity_id.clone())
                .map_err(|error| owner_error("factor policy event id", error.to_string()))
        })
        .collect::<Result<Vec<_>, LabError>>()?;
    decision_event_ids.sort_unstable();
    decision_event_ids.dedup();
    Ok(FactorBatchReport {
        family_id: replayed.family.id,
        policy_id: replayed.revised_policy.id,
        trigger: replayed.multiple_testing.trigger,
        cohort_id: None,
        warehouse_batch_id: batch.id,
        entries: Vec::new(),
        lifecycle_updates,
        resource_plan: factor_batch_resource_plan(&replayed.plan),
        multiple_testing_fingerprint: replayed.multiple_testing.deterministic_fingerprint,
        similarity_fingerprint: None,
        decision_event_ids,
        source_batch_digest: batch.semantic_batch_digest,
    })
}

fn factor_event_row(
    store: &FactorWarehouseStore,
    event_id: &alfars_contracts::domain_ids::audit::DecisionEventId,
) -> Result<WarehouseRow, LabError> {
    let rows = committed_rows_for_identity(
        store,
        WarehouseEntityKind::DecisionEvent,
        event_id.as_str(),
        "factor decision projection",
    )?;
    let [row] = rows.as_slice() else {
        return Err(owner_error(
            "factor decision projection",
            "decision row is absent or ambiguous",
        ));
    };
    Ok(row.clone())
}

pub fn packaged_admission_evidence(
    store: &FactorWarehouseStore,
    registry: &FactorRegistry,
    input: &alfars_expr::legacy::factor_warehouse::CheckedFactorReleaseInput,
) -> Result<PackagedAdmissionEvidence, LabError> {
    let operators = alfars_expr::OperatorRegistry::platform();
    input
        .validate(&operators)
        .map_err(|error| owner_error("package release input", format!("{error:?}")))?;
    let committed = replay_committed_release_input(store, &input.release().id)?;
    if committed
        .encode_canonical(&operators)
        .map_err(|error| owner_error("package committed release", format!("{error:?}")))?
        != input
            .encode_canonical(&operators)
            .map_err(|error| owner_error("package supplied release", format!("{error:?}")))?
    {
        return Err(owner_error(
            "package release input",
            "supplied release differs from the committed owner",
        ));
    }
    let record = factor_warehouse_get(store, registry, &input.release().id)?;
    if record.lifecycle != FactorLifecycle::Registered || record.freshness != FactorFreshness::Valid
    {
        return Err(owner_error(
            "package admission",
            "package publication requires Registered + Valid",
        ));
    }
    let scope = alfars_expr::legacy::factor_warehouse::FactorUseScope {
        market_params: input.release().market_params.clone(),
        universe: input.release().universe.clone(),
        output_frequency: input.definition().output_frequency,
        direction: input.release().direction,
    };
    let active = registry
        .resolve_active_for(&input.release().id, &scope)
        .map_err(|error| owner_error("package active scope", format!("{error:?}")))?;
    if active.release_id() != &input.release().id {
        return Err(owner_error(
            "package active scope",
            "active release identity differs from the package release",
        ));
    }
    let row = factor_event_row(store, &record.decision_event_id)?;
    let event = decode_factor_decision_row(&row)
        .map_err(|error| owner_error("package decision", error.to_string()))?;
    if event.id != record.decision_event_id
        || event.release_id != input.release().id
        || event.to_lifecycle != FactorLifecycle::Registered
        || event.to_freshness != FactorFreshness::Valid
    {
        return Err(owner_error(
            "package decision",
            "current admission decision does not match the package release",
        ));
    }
    let (_, _, oos, snapshot) = event_statistics(store, &event)?;
    let snapshot = snapshot
        .ok_or_else(|| owner_error("package admission", "multiple-testing snapshot is absent"))?;
    let oos = oos
        .ok_or_else(|| owner_error("package admission", "out-of-sample ledger entry is absent"))?;
    Ok(PackagedAdmissionEvidence {
        family_id: event
            .family_id
            .ok_or_else(|| owner_error("package admission", "family id is absent"))?,
        policy_id: event
            .policy_id
            .ok_or_else(|| owner_error("package admission", "policy id is absent"))?,
        attempt_id: event
            .attempt_id
            .ok_or_else(|| owner_error("package admission", "attempt id is absent"))?,
        value_id: event
            .value_id
            .ok_or_else(|| owner_error("package admission", "value id is absent"))?,
        performance_id: event
            .performance_id
            .ok_or_else(|| owner_error("package admission", "performance id is absent"))?,
        multiple_testing_snapshot_id: snapshot.id,
        out_of_sample_entry_id: oos.id,
        decision_event_id: event.id,
        warehouse_batch_id: WarehouseBatchId::parse(row.publication_id)
            .map_err(|error| owner_error("package publication", error.to_string()))?,
        source_batch_digest: row.batch_digest,
    })
}

type EventStatistics = (
    Option<AdjustedHypothesis>,
    Option<PowerEvidence>,
    Option<OutOfSampleLedgerEntry>,
    Option<MultipleTestingSnapshot>,
);

fn event_statistics(
    store: &FactorWarehouseStore,
    event: &FactorDecisionEvent,
) -> Result<EventStatistics, LabError> {
    let (Some(family_id), Some(policy_id), Some(cohort_id), Some(attempt_id)) = (
        event.family_id.as_ref(),
        event.policy_id.as_ref(),
        event.cohort_id.as_ref(),
        event.attempt_id.as_ref(),
    ) else {
        return Ok((None, None, None, None));
    };
    let mut snapshot = None;
    let mut after = None;
    loop {
        let page = store
            .rows(&WarehouseQuery {
                entity_kind: Some(WarehouseEntityKind::MultipleTestingSnapshot),
                entity_id: None,
                subject_id: None,
                family_id: Some(family_id.as_str().to_string()),
                cohort_id: Some(cohort_id.as_str().to_string()),
                after,
                limit: store.config().max_query_rows,
            })
            .map_err(|error| owner_error("factor statistics query", error.to_string()))?;
        for row in page.rows {
            let candidate = MultipleTestingSnapshot::decode_canonical(&read_semantic_owner(
                store,
                WarehouseEntityKind::MultipleTestingSnapshot,
                &row.entity_id,
                "factor-multiple-testing-snapshot",
                "factor-multiple-testing-snapshot-1",
            )?)
            .map_err(|error| owner_error("factor statistics decode", format!("{error:?}")))?;
            if candidate.family_id == *family_id
                && candidate.policy_id == *policy_id
                && matches!(&candidate.trigger, alfars_warehouse::MultipleTestingTrigger::Cohort(id) if id == cohort_id)
                && snapshot.replace(candidate).is_some()
            {
                return Err(owner_error(
                    "factor statistics projection",
                    "cohort multiple-testing snapshot is ambiguous",
                ));
            }
        }
        let Some(next) = page.next else {
            break;
        };
        after = Some(next);
    }
    let snapshot = snapshot.ok_or_else(|| {
        owner_error(
            "factor statistics projection",
            "cohort multiple-testing snapshot is absent",
        )
    })?;
    let hypothesis = snapshot
        .hypotheses
        .iter()
        .find(|value| &value.attempt_id == attempt_id)
        .cloned()
        .ok_or_else(|| owner_error("factor statistics projection", "hypothesis is absent"))?;
    let power = snapshot
        .powers
        .iter()
        .find(|value| &value.attempt_id == attempt_id)
        .cloned()
        .ok_or_else(|| owner_error("factor statistics projection", "power evidence is absent"))?;
    let mut matched_link: Option<CohortAttemptLink> = None;
    // Cohort decisions include the exact pinned CohortAttemptLink id in their
    // bounded evidence roster. Resolve it through the exact entity index, so a
    // current get/list never scans historical family cohorts.
    for evidence_id in &event.evidence_fingerprints {
        let rows = committed_rows_for_identity(
            store,
            WarehouseEntityKind::CohortAttemptLink,
            evidence_id,
            "factor pinned-link lookup",
        )?;
        if let [row] = rows.as_slice() {
            let link = CohortAttemptLink::decode_canonical(&read_semantic_owner(
                store,
                WarehouseEntityKind::CohortAttemptLink,
                &row.entity_id,
                "factor-cohort-attempt-link",
                "factor-cohort-attempt-link-1",
            )?)
            .map_err(|error| owner_error("factor pinned-link decode", format!("{error:?}")))?;
            join_event_attempt_link(&mut matched_link, link, event, attempt_id)?;
        } else if !rows.is_empty() {
            return Err(owner_error(
                "factor pinned-link lookup",
                "pinned link identity is ambiguous",
            ));
        }
    }
    if matched_link.is_none() {
        // Policy-maintenance events predate the cohort-growth link pin and use
        // their already bounded exact cohort page. W3 cohort events must take
        // the exact-index branch above.
        let mut after = None;
        loop {
            let page = store
                .rows(&WarehouseQuery {
                    entity_kind: Some(WarehouseEntityKind::CohortAttemptLink),
                    entity_id: None,
                    subject_id: None,
                    family_id: Some(family_id.as_str().to_string()),
                    cohort_id: Some(cohort_id.as_str().to_string()),
                    after,
                    limit: store.config().max_query_rows,
                })
                .map_err(|error| owner_error("factor link query", error.to_string()))?;
            for row in page.rows {
                let link = CohortAttemptLink::decode_canonical(&read_semantic_owner(
                    store,
                    WarehouseEntityKind::CohortAttemptLink,
                    &row.entity_id,
                    "factor-cohort-attempt-link",
                    "factor-cohort-attempt-link-1",
                )?)
                .map_err(|error| owner_error("factor link decode", format!("{error:?}")))?;
                join_event_attempt_link(&mut matched_link, link, event, attempt_id)?;
            }
            let Some(next) = page.next else {
                break;
            };
            after = Some(next);
        }
    }
    let link = matched_link.ok_or_else(|| {
        owner_error(
            "factor statistics projection",
            "release attempt link is absent",
        )
    })?;
    let oos = OutOfSampleLedgerEntry::decode_canonical(&read_semantic_owner(
        store,
        WarehouseEntityKind::OutOfSampleLedgerEntry,
        link.out_of_sample_entry_id.as_str(),
        "factor-oos-ledger-entry",
        "factor-oos-ledger-entry-1",
    )?)
    .map_err(|error| owner_error("factor OOS decode", format!("{error:?}")))?;
    Ok((Some(hypothesis), Some(power), Some(oos), Some(snapshot)))
}

fn join_event_attempt_link(
    matched: &mut Option<CohortAttemptLink>,
    link: CohortAttemptLink,
    event: &FactorDecisionEvent,
    attempt_id: &alfars_warehouse::HypothesisAttemptId,
) -> Result<(), LabError> {
    if &link.attempt_id != attempt_id
        || link.release_id != event.release_id
        || event.value_id.as_ref() != Some(&link.value_id)
        || event.performance_id != link.performance_id
        || event.phase_one_incomplete_fingerprint != link.phase_one_incomplete_fingerprint
    {
        return Ok(());
    }
    if let Some(existing) = matched {
        if existing.value_id != link.value_id
            || existing.performance_id != link.performance_id
            || existing.out_of_sample_entry_id != link.out_of_sample_entry_id
        {
            return Err(owner_error(
                "factor statistics projection",
                "alias links disagree on their statistical owner basis",
            ));
        }
    } else {
        *matched = Some(link);
    }
    Ok(())
}

fn apply_committed_factor_event(
    store: &FactorWarehouseStore,
    registry: &mut FactorRegistry,
    event: &FactorDecisionEvent,
) -> Result<(), LabError> {
    if event.decision == FactorDecisionKind::Reserve {
        return Ok(());
    }
    if matches!(
        event.decision,
        FactorDecisionKind::Invalidate | FactorDecisionKind::Retire
    ) {
        return Err(owner_error(
            "W3 restart transition",
            "invalidate/retire restoration is not implemented",
        ));
    }
    let release_input = replay_committed_release_input(store, &event.release_id)?;
    let row = factor_event_row(store, &event.id)?;
    let publication = WarehouseBatchId::parse(row.publication_id)
        .map_err(|error| owner_error("W3 restart publication", error.to_string()))?;
    let (hypothesis, power, oos, snapshot) = event_statistics(store, event)?;
    let hypothesis = hypothesis
        .as_ref()
        .ok_or_else(|| owner_error("W3 restart admission", "hypothesis is absent"))?;
    let power = power
        .as_ref()
        .ok_or_else(|| owner_error("W3 restart admission", "power evidence is absent"))?;
    let oos = oos
        .as_ref()
        .ok_or_else(|| owner_error("W3 restart admission", "OOS evidence is absent"))?;
    let snapshot = snapshot
        .as_ref()
        .ok_or_else(|| owner_error("W3 restart admission", "multiple testing is absent"))?;
    let evidence_input = CommittedAdmissionInput {
        release_id: event.release_id.clone(),
        value_id: event
            .value_id
            .as_ref()
            .ok_or_else(|| owner_error("W3 restart admission", "value id is absent"))?
            .as_str()
            .to_string(),
        performance_id: event.performance_id.as_ref().map(ToString::to_string),
        phase_one_incomplete_fingerprint: event.phase_one_incomplete_fingerprint.clone(),
        family_id: event
            .family_id
            .as_ref()
            .ok_or_else(|| owner_error("W3 restart admission", "family id is absent"))?
            .as_str()
            .to_string(),
        policy_id: event
            .policy_id
            .as_ref()
            .ok_or_else(|| owner_error("W3 restart admission", "policy id is absent"))?
            .as_str()
            .to_string(),
        cohort_id: event
            .cohort_id
            .as_ref()
            .ok_or_else(|| owner_error("W3 restart admission", "cohort id is absent"))?
            .as_str()
            .to_string(),
        attempt_id: event
            .attempt_id
            .as_ref()
            .ok_or_else(|| owner_error("W3 restart admission", "attempt id is absent"))?
            .as_str()
            .to_string(),
        multiple_testing_fingerprint: snapshot.deterministic_fingerprint.clone(),
        oos_ledger_fingerprint: oos.deterministic_fingerprint.clone(),
        selected: hypothesis.selected,
        fresh_oos: oos.verdict == OutOfSampleVerdict::Fresh,
        observed_effect: hypothesis.observed_effect,
        minimum_effect: hypothesis.minimum_effect,
        meets_minimum_effect: hypothesis.meets_minimum_effect,
        adequate_power: power.status == PowerStatus::Adequate,
        warehouse_batch_id: publication.as_str().to_string(),
        decision_event_id: event.id.as_str().to_string(),
        recorded_decision: match event.decision {
            FactorDecisionKind::Register => FactorAdmissionDisposition::Register,
            FactorDecisionKind::Reject => FactorAdmissionDisposition::Reject,
            FactorDecisionKind::Revalidate => FactorAdmissionDisposition::Revalidate,
            FactorDecisionKind::ConfirmValid
            | FactorDecisionKind::ConfirmDue
            | FactorDecisionKind::MarkDue => FactorAdmissionDisposition::Register,
            other => {
                return Err(owner_error(
                    "W3 restart registry",
                    format!("unexpected restart admission decision {other:?}"),
                ));
            }
        },
        lifecycle: event.to_lifecycle,
        freshness: event.to_freshness,
    };
    match event.decision {
        FactorDecisionKind::Register | FactorDecisionKind::Revalidate => {
            let evidence = CommittedAdmissionEvidence::issue(evidence_input)
                .map_err(|error| owner_error("W3 restart admission", format!("{error:?}")))?;
            registry.admit(release_input.release(), &evidence)
        }
        FactorDecisionKind::Reject => {
            let evidence = CommittedAdmissionEvidence::issue(evidence_input)
                .map_err(|error| owner_error("W3 restart admission", format!("{error:?}")))?;
            registry.reject_committed(release_input.release(), &evidence)
        }
        FactorDecisionKind::ConfirmValid
        | FactorDecisionKind::ConfirmDue
        | FactorDecisionKind::MarkDue => {
            let transition = match event.decision {
                FactorDecisionKind::ConfirmValid => CommittedMaintenanceTransition::ConfirmValid,
                FactorDecisionKind::ConfirmDue => CommittedMaintenanceTransition::ConfirmDue,
                FactorDecisionKind::MarkDue => CommittedMaintenanceTransition::MarkDue,
                other => {
                    return Err(owner_error(
                        "W3 restart maintenance",
                        format!("unexpected restart maintenance decision {other:?}"),
                    ));
                }
            };
            let evidence = CommittedMaintenanceEvidence::issue(CommittedMaintenanceInput {
                admission: evidence_input,
                transition,
            })
            .map_err(|error| owner_error("W3 restart maintenance", format!("{error:?}")))?;
            registry.apply_committed_maintenance(release_input.release(), &evidence)
        }
        other => {
            return Err(owner_error(
                "W3 restart registry",
                format!("unexpected restart registry transition decision {other:?}"),
            ));
        }
    }
    .map(|_| ())
    .map_err(|error| owner_error("W3 restart registry", format!("{error:?}")))
}

pub fn factor_warehouse_get(
    store: &FactorWarehouseStore,
    registry: &FactorRegistry,
    release_id: &FactorReleaseId,
) -> Result<FactorWarehouseRecord, LabError> {
    let view = store
        .committed_view()
        .map_err(|error| owner_error("factor current view", error.to_string()))?;
    let family_id = view.head().family_id.clone();
    let entry = view
        .lookup_family_index(
            &family_id,
            FamilyQueryIndexKind::CurrentReleases,
            release_id.as_str().as_bytes(),
        )
        .map_err(|error| owner_error("factor current lookup", error.to_string()))?
        .ok_or_else(|| owner_error("factor current lookup", "release is absent"))?;
    let FamilyQueryIndexValue::CurrentRelease {
        decision_event_id, ..
    } = FamilyQueryIndexValue::decode(&entry.value)
        .map_err(|error| owner_error("factor current lookup", error.to_string()))?
    else {
        return Err(owner_error(
            "factor current lookup",
            "current index value has the wrong kind",
        ));
    };
    let decision_id =
        alfars_contracts::domain_ids::audit::DecisionEventId::parse(decision_event_id)
            .map_err(|error| owner_error("factor current decision", error.to_string()))?;
    let row = factor_event_row(store, &decision_id)?;
    let event = decode_factor_decision_row(&row)
        .map_err(|error| owner_error("factor current decision", error.to_string()))?;
    if event.release_id != *release_id || row.subject_id != release_id.as_str() {
        return Err(owner_error(
            "factor current decision",
            "current index points at another release",
        ));
    }
    let publication_id = WarehouseBatchId::parse(row.publication_id.clone())
        .map_err(|error| owner_error("factor current publication", error.to_string()))?;
    let history = replay_w3_decision_history(
        store,
        &HypothesisFamilyId::parse(family_id.as_str().to_string())
            .map_err(|error| owner_error("factor family identity", format!("{error:?}")))?,
    )
    .map_err(map_w3_replay_error)?;
    let (hypothesis, power, oos, _) = event_statistics(store, &event)?;
    projected_record(
        store,
        registry,
        &history,
        &event,
        &publication_id,
        &decision_id,
        hypothesis.as_ref(),
        power.as_ref(),
        oos.as_ref(),
    )
}

pub fn factor_warehouse_history(
    store: &FactorWarehouseStore,
    registry: &FactorRegistry,
    release_id: &FactorReleaseId,
    after_event_id: Option<&alfars_contracts::domain_ids::audit::DecisionEventId>,
    limit: usize,
) -> Result<FactorHistory, LabError> {
    if limit == 0 || limit > store.config().max_query_rows {
        return Err(LabError::ResourceLimit {
            detail: "factor history limit is outside the configured bound".to_string(),
        });
    }
    let view = store
        .committed_view()
        .map_err(|error| owner_error("factor history view", error.to_string()))?;
    let after_key = match after_event_id {
        Some(id) => Some({
            let row = factor_event_row(store, id)?;
            if row.subject_id != release_id.as_str() {
                return Err(owner_error(
                    "factor history cursor",
                    "event cursor belongs to another release",
                ));
            }
            let mut key = release_id.as_str().as_bytes().to_vec();
            key.extend_from_slice(&row.event_sequence.to_be_bytes());
            key.extend_from_slice(id.as_str().as_bytes());
            key
        }),
        None => Some({
            let mut key = release_id.as_str().as_bytes().to_vec();
            key.extend_from_slice(&0_u64.to_be_bytes());
            key.extend_from_slice(&[b'0'; 64]);
            key
        }),
    };
    let page = view
        .query_family_index_after_key(
            &view.head().family_id,
            FamilyQueryIndexKind::DecisionHistory,
            after_key,
            limit,
        )
        .map_err(|error| owner_error("factor history query", error.to_string()))?;
    let family_id = HypothesisFamilyId::parse(view.head().family_id.as_str().to_string())
        .map_err(|error| owner_error("factor family identity", format!("{error:?}")))?;
    let replay = replay_w3_decision_history(store, &family_id).map_err(map_w3_replay_error)?;
    let current_event = current_event_for_release(&replay.factor_events, release_id)?;
    let mut records = Vec::new();
    let mut last = None;
    for entry in page.entries {
        if !entry.key.starts_with(release_id.as_str().as_bytes()) {
            break;
        }
        let FamilyQueryIndexValue::ImmutableRow { entity_id, .. } =
            FamilyQueryIndexValue::decode(&entry.value)
                .map_err(|error| owner_error("factor history value", error.to_string()))?
        else {
            return Err(owner_error(
                "factor history value",
                "wrong index value kind",
            ));
        };
        let id = alfars_contracts::domain_ids::audit::DecisionEventId::parse(entity_id)
            .map_err(|error| owner_error("factor history decision", error.to_string()))?;
        let row = factor_event_row(store, &id)?;
        let event = decode_factor_decision_row(&row)
            .map_err(|error| owner_error("factor history decision", error.to_string()))?;
        let publication = WarehouseBatchId::parse(row.publication_id)
            .map_err(|error| owner_error("factor history publication", error.to_string()))?;
        let (hypothesis, power, oos, _) = event_statistics(store, &event)?;
        records.push(projected_record(
            store,
            registry,
            &replay,
            &event,
            &publication,
            &current_event.id,
            hypothesis.as_ref(),
            power.as_ref(),
            oos.as_ref(),
        )?);
        last = Some(id);
    }
    let current = factor_warehouse_get(store, registry, release_id)?;
    Ok(FactorHistory {
        release_id: release_id.clone(),
        records,
        current,
        next_event_id: page.next.is_some().then_some(last).flatten(),
    })
}

#[allow(
    clippy::too_many_arguments,
    reason = "Legacy factor_warehouse_list preserves established multi-axis query API for alfars-py"
)]
pub fn factor_warehouse_list(
    store: &FactorWarehouseStore,
    registry: &FactorRegistry,
    lifecycle: Option<FactorLifecycle>,
    freshness: Option<FactorFreshness>,
    family_filter: Option<&HypothesisFamilyId>,
    required_tags: &[String],
    after_release_id: Option<&FactorReleaseId>,
    limit: usize,
) -> Result<FactorWarehousePage, LabError> {
    if limit == 0
        || limit > store.config().max_query_rows
        || required_tags.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err(LabError::ResourceLimit {
            detail: "factor list declaration is outside the configured bound".to_string(),
        });
    }
    let view = match store.committed_view() {
        Ok(view) => view,
        // Discovery and reservation do not create a committed cohort. An
        // initialized warehouse with no publication therefore has no releases.
        Err(PersistenceError::NotFound) => {
            return Ok(FactorWarehousePage {
                records: Vec::new(),
                next_after_release_id: None,
            });
        }
        Err(error) => return Err(owner_error("factor list view", error.to_string())),
    };
    let family_id = HypothesisFamilyId::parse(view.head().family_id.as_str().to_string())
        .map_err(|error| owner_error("factor family identity", format!("{error:?}")))?;
    if family_filter.is_some_and(|wanted| wanted != &family_id) {
        return Err(owner_error(
            "factor list family",
            "requested family differs from the namespace family",
        ));
    }
    let page = view
        .query_family_index_after_key(
            &view.head().family_id,
            FamilyQueryIndexKind::CurrentReleases,
            after_release_id.map(|id| id.as_str().as_bytes().to_vec()),
            limit,
        )
        .map_err(|error| owner_error("factor list query", error.to_string()))?;
    let mut records = Vec::new();
    let mut last_raw = None;
    let raw_len = page.entries.len();
    let mut examined = 0_usize;
    for entry in page.entries {
        examined += 1;
        let release = FactorReleaseId::parse(
            std::str::from_utf8(&entry.key)
                .map_err(|_| owner_error("factor list key", "release id is not UTF-8"))?
                .to_string(),
        )
        .map_err(|error| owner_error("factor list key", format!("{error:?}")))?;
        last_raw = Some(release.clone());
        let FamilyQueryIndexValue::CurrentRelease { sorted_tags, .. } =
            FamilyQueryIndexValue::decode(&entry.value)
                .map_err(|error| owner_error("factor list value", error.to_string()))?
        else {
            return Err(owner_error("factor list value", "wrong index value kind"));
        };
        let record = factor_warehouse_get(store, registry, &release)?;
        if lifecycle.is_none_or(|value| value == record.lifecycle)
            && freshness.is_none_or(|value| value == record.freshness)
            && required_tags
                .iter()
                .all(|tag| sorted_tags.binary_search(tag).is_ok())
        {
            records.push(record);
            if records.len() == limit {
                break;
            }
        }
    }
    let stopped_early = records.len() == limit && examined < raw_len;
    Ok(FactorWarehousePage {
        records,
        next_after_release_id: (stopped_early || page.next.is_some())
            .then_some(last_raw)
            .flatten(),
    })
}

pub fn replay_committed_w2_policy_run(
    store: &FactorWarehouseStore,
    run_artifact_id: &WarehouseArtifactId,
) -> Result<ReplayedW2PolicyRun, LabError> {
    let run = W2StatisticalRunRecord::decode_canonical(&read_committed_artifact(
        store,
        run_artifact_id,
        "w2-statistical-run",
        "w2-statistical-run-1",
        None,
    )?)
    .map_err(|error| owner_error("W2 policy run decode", format!("{error:?}")))?;
    let plan = W2StatisticalResourcePlan::decode_canonical(&read_evidence_ref(
        store,
        &run.resource_plan,
        "w2-statistical-resource-plan",
        "w2-statistical-resource-plan-1",
    )?)
    .map_err(|error| owner_error("W2 policy plan decode", format!("{error:?}")))?;
    run.validate_against_plan(&plan)
        .map_err(|error| owner_error("W2 policy run/plan join", format!("{error:?}")))?;
    let (prior_policy_id, revised_policy_id) = match (&run.trigger, &plan.trigger) {
        (
            W2StatisticalRunTrigger::PolicyRevision { revised_policy_id },
            W2ResourceTrigger::PolicyRevision {
                prior_policy_id,
                revised_policy_id: planned,
            },
        ) if revised_policy_id == planned => (prior_policy_id, revised_policy_id),
        _ => return Err(owner_error("W2 policy run", "run is not a policy trigger")),
    };
    let family = FactorFamily::decode_canonical(&read_semantic_owner(
        store,
        WarehouseEntityKind::Family,
        run.family_id.as_str(),
        "factor-family",
        "factor-family-1",
    )?)
    .map_err(|error| owner_error("W2 policy family decode", format!("{error:?}")))?;
    let family_alias = FactorFamilyAlias::decode_canonical(&read_semantic_owner(
        store,
        WarehouseEntityKind::FamilyAlias,
        run.family_alias_id.as_str(),
        "factor-family-alias",
        "factor-family-alias-1",
    )?)
    .map_err(|error| owner_error("W2 policy alias decode", format!("{error:?}")))?;
    let prior_policy = FactorFamilyPolicy::decode_canonical(&read_semantic_owner(
        store,
        WarehouseEntityKind::FamilyPolicy,
        prior_policy_id.as_str(),
        "factor-family-policy",
        "factor-family-policy-1",
    )?)
    .map_err(|error| owner_error("W2 prior policy decode", format!("{error:?}")))?;
    let revised_policy = FactorFamilyPolicy::decode_canonical(&read_semantic_owner(
        store,
        WarehouseEntityKind::FamilyPolicy,
        revised_policy_id.as_str(),
        "factor-family-policy",
        "factor-family-policy-1",
    )?)
    .map_err(|error| owner_error("W2 revised policy decode", format!("{error:?}")))?;
    revised_policy
        .validate_revision(
            &prior_policy,
            !plan.ledger_bound.ordered_prior_attempt_ids.is_empty(),
        )
        .map_err(|error| owner_error("W2 policy predecessor", format!("{error:?}")))?;
    let multiple_testing = MultipleTestingSnapshot::decode_canonical(&read_semantic_owner(
        store,
        WarehouseEntityKind::MultipleTestingSnapshot,
        run.multiple_testing_snapshot_id.as_str(),
        "factor-multiple-testing-snapshot",
        "factor-multiple-testing-snapshot-1",
    )?)
    .map_err(|error| owner_error("W2 policy multiple-testing decode", format!("{error:?}")))?;
    if family.id != run.family_id
        || family_alias.id != run.family_alias_id
        || family_alias.family_id != family.id
        || family_alias.deterministic_fingerprint != run.family_alias_fingerprint
        || prior_policy.family_id != family.id
        || revised_policy.family_id != family.id
        || multiple_testing.family_id != family.id
        || multiple_testing.policy_id != revised_policy.id
        || multiple_testing.deterministic_fingerprint != run.multiple_testing_fingerprint
        || !matches!(
            &multiple_testing.trigger,
            alfars_warehouse::MultipleTestingTrigger::PolicyRevision(id)
                if id == &revised_policy.id
        )
    {
        return Err(owner_error("W2 policy owners", "policy owner join failed"));
    }
    let mut prior_attempts = Vec::new();
    prior_attempts
        .try_reserve_exact(plan.ledger_bound.ordered_prior_attempt_ids.len())
        .map_err(|_| LabError::ResourceLimit {
            detail: "W2 policy replay prior-attempt allocation failed".to_string(),
        })?;
    for id in &plan.ledger_bound.ordered_prior_attempt_ids {
        let value = HypothesisAttempt::decode_canonical(&read_semantic_owner(
            store,
            WarehouseEntityKind::HypothesisAttempt,
            id.as_str(),
            "factor-hypothesis-attempt",
            "factor-hypothesis-attempt-1",
        )?)
        .map_err(|error| owner_error("W2 policy prior attempt", format!("{error:?}")))?;
        if value.id != *id || value.family_id != family.id {
            return Err(owner_error(
                "W2 policy prior attempt",
                "prior attempt owner join failed",
            ));
        }
        prior_attempts.push(value);
    }
    let mut prior_oos = Vec::new();
    prior_oos
        .try_reserve_exact(plan.ledger_bound.ordered_prior_oos_entry_ids.len())
        .map_err(|_| LabError::ResourceLimit {
            detail: "W2 policy replay prior-OOS allocation failed".to_string(),
        })?;
    for id in &plan.ledger_bound.ordered_prior_oos_entry_ids {
        let value = OutOfSampleLedgerEntry::decode_canonical(&read_semantic_owner(
            store,
            WarehouseEntityKind::OutOfSampleLedgerEntry,
            id.as_str(),
            "factor-oos-ledger-entry",
            "factor-oos-ledger-entry-1",
        )?)
        .map_err(|error| owner_error("W2 policy prior OOS", format!("{error:?}")))?;
        if value.id != *id || value.family_id != family.id {
            return Err(owner_error(
                "W2 policy prior OOS",
                "prior OOS owner join failed",
            ));
        }
        prior_oos.push(value);
    }
    let mut replay_execution = Arc::new(plan.clone())
        .begin_execution()
        .map_err(|error| owner_error("W2 policy statistical replay", format!("{error:?}")))?;
    replay_execution
        .bind_policy_owner_inputs(&family, &family_alias, &prior_policy, &revised_policy)
        .map_err(|error| owner_error("W2 policy owner replay", format!("{error:?}")))?;
    let recomputed = test_factor_policy_revision(
        &mut replay_execution,
        PolicyRevisionTestInput {
            family: family.clone(),
            prior_policy: prior_policy.clone(),
            revised_policy: revised_policy.clone(),
            prior_attempts: prior_attempts.clone(),
            prior_out_of_sample_entries: prior_oos.clone(),
        },
    )
    .map_err(|error| owner_error("W2 policy statistical recompute", format!("{error:?}")))?;
    if recomputed.multiple_testing != multiple_testing {
        return Err(owner_error(
            "W2 policy statistical recompute",
            "persisted multiple-testing snapshot differs from owner recomputation",
        ));
    }
    let expected_outcomes = policy_replay_expectations(
        &plan,
        &family,
        &family_alias,
        &prior_policy,
        &revised_policy,
        &multiple_testing,
    )?;
    validate_replayed_outcomes(&run, &plan, &expected_outcomes)?;
    validate_policy_dependencies(store, run_artifact_id, &run, &plan)?;
    Ok(ReplayedW2PolicyRun {
        run,
        plan,
        family,
        family_alias,
        prior_policy,
        revised_policy,
        multiple_testing,
        prior_attempts,
        prior_out_of_sample_entries: prior_oos,
    })
}

fn read_evidence_ref(
    store: &FactorWarehouseStore,
    reference: &W2EvidenceArtifactRef,
    expected_kind: &str,
    expected_version: &str,
) -> Result<Vec<u8>, LabError> {
    if reference.artifact_kind() != expected_kind
        || reference.artifact_semantic_version() != expected_version
    {
        return Err(owner_error("W2 evidence ref", "artifact dispatch mismatch"));
    }
    read_committed_artifact(
        store,
        reference.artifact_id(),
        expected_kind,
        expected_version,
        Some(reference.owner_fingerprint()),
    )
}

fn read_semantic_owner(
    store: &FactorWarehouseStore,
    entity_kind: WarehouseEntityKind,
    entity_id: &str,
    expected_artifact_kind: &str,
    expected_artifact_version: &str,
) -> Result<Vec<u8>, LabError> {
    warehouse_read_semantic_owner(
        store,
        entity_kind,
        entity_id,
        expected_artifact_kind,
        expected_artifact_version,
    )
    .map_err(map_w3_replay_error)
}

fn read_committed_artifact(
    store: &FactorWarehouseStore,
    artifact_id: &WarehouseArtifactId,
    expected_kind: &str,
    expected_version: &str,
    expected_source: Option<&str>,
) -> Result<Vec<u8>, LabError> {
    warehouse_read_committed_artifact(
        store,
        artifact_id,
        expected_kind,
        expected_version,
        expected_source,
    )
    .map_err(map_w3_replay_error)
}

struct ReplayedPhaseOneOwner {
    factor: FactorValueRecord,
    report: StrictFactorTestReport,
    binding: StrictFactorTestBinding,
    value: SimilarityValuePanel,
}

fn read_unique_inline_owner(
    store: &FactorWarehouseStore,
    entity_kind: WarehouseEntityKind,
    entity_id: &str,
    expected_semantic_version: &str,
) -> Result<WarehouseRow, LabError> {
    warehouse_read_unique_inline_owner(store, entity_kind, entity_id, expected_semantic_version)
        .map_err(map_w3_replay_error)
}

fn replay_phase_one_candidate_owner(
    store: &FactorWarehouseStore,
    bound: &W2CandidateResourceBound,
    research_scope_id: FactorResearchScopeId,
) -> Result<ReplayedPhaseOneOwner, LabError> {
    let (performance, report, binding) = bound
        .complete_provenance()
        .map_err(|e| diag_error("complete owner provenance", e))?;
    replay_phase_one_owner(
        store,
        &bound.release_id,
        Some(&bound.evaluation_id),
        &bound.release_input_fingerprint,
        &bound.value_id,
        &bound.value_content_id,
        performance,
        Some(report),
        Some(binding),
        Some(&bound.test_declaration_fingerprint),
        Some(&bound.factor_panel_fingerprint),
        Some(&bound.participation_mask_fingerprint),
        Some(&bound.value_source_fingerprint),
        research_scope_id,
    )
}

fn replay_phase_one_peer_owner(
    store: &FactorWarehouseStore,
    bound: &W2PeerResourceBound,
) -> Result<ReplayedPhaseOneOwner, LabError> {
    replay_phase_one_owner(
        store,
        &bound.release_id,
        None,
        "",
        &bound.value_id,
        &bound.value_content_id,
        &bound.performance_id,
        None,
        None,
        None,
        None,
        None,
        Some(&bound.value_source_fingerprint),
        bound.research_scope_id.clone(),
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "Legacy phase-one owner replay threads store, context, and expected statistical digests"
)]
fn replay_phase_one_owner(
    store: &FactorWarehouseStore,
    release_id: &alfars_contracts::domain_ids::expr::FactorReleaseId,
    expected_evaluation_id: Option<&alfars_contracts::domain_ids::expr::FactorEvaluationId>,
    expected_release_input_fingerprint: &str,
    value_id: &FactorValueId,
    value_content_id: &FactorValueContentId,
    performance_id: &alfars_warehouse::PerformanceSnapshotId,
    expected_report_fingerprint: Option<&str>,
    expected_binding_fingerprint: Option<&str>,
    expected_test_declaration_fingerprint: Option<&str>,
    expected_factor_panel_fingerprint: Option<&str>,
    expected_participation_mask_fingerprint: Option<&str>,
    expected_value_source_fingerprint: Option<&str>,
    research_scope_id: FactorResearchScopeId,
) -> Result<ReplayedPhaseOneOwner, LabError> {
    let release_row = read_unique_inline_owner(
        store,
        WarehouseEntityKind::Release,
        release_id.as_str(),
        "factor-release-input-1",
    )?;
    if release_row.source_fingerprint != release_id.as_str()
        || (!expected_release_input_fingerprint.is_empty()
            && hash_bytes(&release_row.payload) != expected_release_input_fingerprint)
    {
        return Err(owner_error(
            "Phase One release replay",
            "release row identity/fingerprint mismatch",
        ));
    }

    let value_bytes = read_semantic_owner(
        store,
        WarehouseEntityKind::ValueManifest,
        value_id.as_str(),
        "factor-value-manifest",
        "factor-value-manifest-1",
    )?;
    let value_manifest: FactorValueManifest = serde_json::from_slice(&value_bytes)
        .map_err(|error| owner_error("factor-value manifest decode", error.to_string()))?;
    value_manifest
        .validate()
        .map_err(|error| owner_error("factor-value manifest", error.to_string()))?;
    if value_manifest.id != *value_id
        || value_manifest.content_id != *value_content_id
        || value_manifest.release_id.as_str() != release_id.as_str()
    {
        return Err(owner_error(
            "factor-value manifest replay",
            "manifest/row/bound identity mismatch",
        ));
    }

    let performance_bytes = read_semantic_owner(
        store,
        WarehouseEntityKind::PerformanceSnapshot,
        performance_id.as_str(),
        "performance-snapshot",
        "performance-snapshot-2",
    )?;
    let performance: PerformanceSnapshot = serde_json::from_slice(&performance_bytes)
        .map_err(|error| owner_error("performance snapshot decode", error.to_string()))?;
    performance
        .validate()
        .map_err(|error| owner_error("performance snapshot", error.to_string()))?;
    if performance.id != *performance_id
        || performance.value_id != *value_id
        || expected_report_fingerprint
            .is_some_and(|value| performance.strict_report_fingerprint != value)
        || expected_binding_fingerprint
            .is_some_and(|value| performance.strict_binding_fingerprint != value)
        || expected_test_declaration_fingerprint
            .is_some_and(|value| performance.test_declaration_fingerprint != value)
    {
        return Err(owner_error(
            "performance snapshot replay",
            "performance row/bound identity mismatch",
        ));
    }

    let factor_bytes = read_committed_artifact(
        store,
        &value_manifest.factor_value_artifact_id,
        "factor-value-record",
        "factor-value-record-2",
        Some(&value_manifest.factor_value_fingerprint),
    )?;
    let factor_json = std::str::from_utf8(&factor_bytes)
        .map_err(|error| owner_error("factor-value UTF-8", error.to_string()))?;
    let factor = FactorValueRecord::decode_committed(factor_json)
        .map_err(|error| owner_error("factor-value committed decode", format!("{error:?}")))?;
    if factor.deterministic_fingerprint() != value_manifest.factor_value_fingerprint
        || factor.stable_release_id() != Some(release_id.as_str())
        || expected_evaluation_id
            .is_some_and(|value| factor.stable_evaluation_id() != Some(value.as_str()))
    {
        return Err(owner_error(
            "factor-value committed replay",
            "factor owner stable identity mismatch",
        ));
    }

    let backtest_bytes = read_committed_artifact(
        store,
        &performance.backtest_artifact_id,
        "factor-backtest-record",
        "serial-signed-factor-1",
        Some(&performance.backtest_fingerprint),
    )?;
    let backtest = FactorBacktestRecord::decode(
        std::str::from_utf8(&backtest_bytes)
            .map_err(|error| owner_error("factor-backtest UTF-8", error.to_string()))?,
    )
    .map_err(|error| owner_error("factor-backtest committed decode", format!("{error:?}")))?;
    let report_bytes = read_committed_artifact(
        store,
        &performance.strict_report_artifact_id,
        "strict-factor-test-report",
        "strict-factor-test-1",
        Some(&performance.strict_report_fingerprint),
    )?;
    let report = StrictFactorTestReport::decode(
        std::str::from_utf8(&report_bytes)
            .map_err(|error| owner_error("strict report UTF-8", error.to_string()))?,
    )
    .map_err(|error| owner_error("strict report committed decode", format!("{error:?}")))?;
    let binding_bytes = read_committed_artifact(
        store,
        &performance.strict_binding_artifact_id,
        "strict-factor-test-binding",
        "strict-factor-test-binding-1",
        Some(&performance.strict_binding_fingerprint),
    )?;
    let binding = StrictFactorTestBinding::decode_canonical(&binding_bytes)
        .map_err(|error| owner_error("strict binding committed decode", format!("{error:?}")))?;

    let stable_panel_bytes = serde_json::to_vec(factor.stable_input_version())
        .map_err(|error| owner_error("factor panel replay encode", error.to_string()))?;
    let quality_bytes = serde_json::to_vec(factor.provenance())
        .map_err(|error| owner_error("factor provenance replay encode", error.to_string()))?;
    let value_semantics_fingerprint = hash_json(&(
        "lagged-factor-value-semantics-1",
        factor.direction(),
        factor.normalization(),
        factor.lag_sessions(),
    ))?;
    let missing = factor
        .panel_wire()
        .missing
        .iter()
        .map(|reason| reason.as_ref().map(canonical_missing_reason))
        .collect::<Vec<_>>();
    let recomputed_content = FactorValueContentId::derive(&CanonicalFactorValueInput {
        value_semantics_fingerprint: &value_semantics_fingerprint,
        stable_panel_version: &stable_panel_bytes,
        quality_evidence: &quality_bytes,
        values: &factor.panel_wire().values,
        missing: &missing,
    })
    .map_err(|error| owner_error("factor-value content replay", error.to_string()))?;
    let revision_bytes = serde_json::to_vec(factor.revision_chain())
        .map_err(|error| owner_error("factor revision replay encode", error.to_string()))?;
    let evaluation_id = factor.stable_evaluation_id().ok_or_else(|| {
        owner_error(
            "factor-value committed replay",
            "stable evaluation id is absent",
        )
    })?;
    let recomputed_value_id = FactorValueId::derive(
        &value_manifest.release_id,
        &recomputed_content,
        evaluation_id.as_bytes(),
        &revision_bytes,
        value_manifest.build_fingerprint.as_bytes(),
    )
    .map_err(|error| owner_error("factor-value id replay", error.to_string()))?;
    if recomputed_content != value_manifest.content_id
        || recomputed_value_id != value_manifest.id
        || value_semantics_fingerprint != value_manifest.value_semantics_fingerprint
        || hash_bytes(backtest.code_git_hash.as_bytes()) != value_manifest.build_fingerprint
        || backtest.deterministic_fingerprint != performance.backtest_fingerprint
        || report.deterministic_fingerprint != performance.strict_report_fingerprint
        || binding.deterministic_fingerprint != performance.strict_binding_fingerprint
        || binding.test_declaration_fingerprint != performance.test_declaration_fingerprint
        || backtest.factor_instance != factor.deterministic_fingerprint()
        || report.factor_instance != factor.deterministic_fingerprint()
        || report.backtest_fingerprint != backtest.deterministic_fingerprint
        || binding.strict_report_fingerprint != report.deterministic_fingerprint
        || binding.factor_panel_fingerprint != factor.deterministic_fingerprint()
        || binding.label.source_input_version != report.label_input_version
        || binding.label.caliber != report.label_caliber
        || expected_factor_panel_fingerprint
            .is_some_and(|value| binding.factor_panel_fingerprint != value)
        || expected_participation_mask_fingerprint
            .is_some_and(|value| binding.participation_mask_fingerprint != value)
    {
        return Err(owner_error(
            "Phase One committed owner replay",
            "value/backtest/report/binding join mismatch",
        ));
    }

    let participation = factor
        .panel_wire()
        .missing
        .iter()
        .map(|reason| !matches!(reason, Some(MissingReason::NotInUniverse)))
        .collect::<Vec<_>>();
    let value = SimilarityValuePanel {
        value_id: value_manifest.id,
        value_content_id: value_manifest.content_id,
        performance_id: performance.id,
        research_scope_id,
        dates: factor.dates().to_vec(),
        instruments: factor.instruments().to_vec(),
        values: factor.values().to_vec(),
        participation,
        factor_panel_fingerprint: binding.factor_panel_fingerprint.clone(),
        participation_mask_fingerprint: binding.participation_mask_fingerprint.clone(),
        source_fingerprint: String::new(),
    }
    .seal_from_owner(factor.deterministic_fingerprint())
    .map_err(|error| owner_error("similarity value replay", format!("{error:?}")))?;
    if expected_value_source_fingerprint
        .is_some_and(|expected| value.source_fingerprint != expected)
    {
        return Err(owner_error(
            "similarity value replay",
            "owner-derived value source fingerprint mismatch",
        ));
    }
    Ok(ReplayedPhaseOneOwner {
        factor,
        report,
        binding,
        value,
    })
}

pub struct ReplayedStratFactor {
    pub input: alfars_strat::legacy::factor_warehouse::StratFactorInput,
    pub panel: alfars_strat::legacy::factor_warehouse::OwnerFactorPanel,
    pub binding: StrictFactorTestBinding,
    pub research_scope_id: FactorResearchScopeId,
    pub calendar_fingerprint: String,
    pub decision_event_id: alfars_contracts::domain_ids::audit::DecisionEventId,
}

/// CR-082 owner-complete Phase-One replay for Strat. This deliberately uses
/// the committed lagged FactorValueRecord; there is no downstream lag seam.
pub fn replay_strat_factor(
    store: &FactorWarehouseStore,
    registry: &FactorRegistry,
    release_id: &FactorReleaseId,
) -> Result<ReplayedStratFactor, LabError> {
    let current = factor_warehouse_get(store, registry, release_id)?;
    if current.lifecycle != alfars_contracts::domain_ids::expr::FactorLifecycle::Registered
        || current.freshness != alfars_contracts::domain_ids::expr::FactorFreshness::Valid
        || !current.is_current
    {
        return Err(owner_error(
            "Strat scoped factor replay",
            "release is not current Registered+Valid",
        ));
    }
    let value_id = current.value_id.as_ref().ok_or_else(|| {
        owner_error(
            "Strat scoped factor replay",
            "current release has no value owner",
        )
    })?;
    let performance_id = current.performance_id.as_ref().ok_or_else(|| {
        owner_error(
            "Strat scoped factor replay",
            "current release has no performance owner",
        )
    })?;
    let release = replay_committed_release_input(store, release_id)?;
    let operators = OperatorRegistry::platform();
    let release_bytes = release
        .encode_canonical(&operators)
        .map_err(|error| owner_error("Strat release encode", format!("{error:?}")))?;
    let value_bytes = read_semantic_owner(
        store,
        WarehouseEntityKind::ValueManifest,
        value_id.as_str(),
        "factor-value-manifest",
        "factor-value-manifest-1",
    )?;
    let manifest: FactorValueManifest = serde_json::from_slice(&value_bytes)
        .map_err(|error| owner_error("Strat value manifest decode", error.to_string()))?;
    manifest
        .validate()
        .map_err(|error| owner_error("Strat value manifest", error.to_string()))?;
    let owner = replay_phase_one_owner(
        store,
        release_id,
        Some(&release.release().evaluation_id),
        &hash_bytes(&release_bytes),
        value_id,
        &manifest.content_id,
        performance_id,
        None,
        None,
        None,
        None,
        None,
        None,
        release
            .research_scope_id(&operators)
            .map_err(|error| owner_error("Strat research scope", format!("{error:?}")))?,
    )?;
    if owner.factor.lag_sessions() != 1 {
        return Err(owner_error(
            "Strat factor lag",
            "factor owner must carry exactly one upstream lag",
        ));
    }
    let evaluation_id = FactorEvaluationId::parse(
        owner
            .factor
            .stable_evaluation_id()
            .ok_or_else(|| owner_error("Strat factor", "stable evaluation id absent"))?
            .to_string(),
    )
    .map_err(|error| owner_error("Strat evaluation id", format!("{error:?}")))?;
    let research_scope_id = owner.value.research_scope_id.clone();
    let input = alfars_strat::legacy::factor_warehouse::StratFactorInput {
        release_id: release_id.clone(),
        evaluation_id,
        value_id: owner.value.value_id.clone(),
        value_content_id: owner.value.value_content_id.clone(),
        performance_id: owner.value.performance_id.clone(),
        factor_value_fingerprint: owner.factor.deterministic_fingerprint().to_string(),
        strict_binding_fingerprint: owner.binding.deterministic_fingerprint.clone(),
    };
    let values = owner
        .factor
        .values()
        .iter()
        .map(|value| {
            value.map(|value| {
                if owner.factor.direction() == "reverse" {
                    -value
                } else {
                    value
                }
            })
        })
        .collect();
    let panel = alfars_strat::legacy::factor_warehouse::OwnerFactorPanel {
        release_id: release_id.clone(),
        local_factor_id: current.local_factor_id.clone(),
        dates: owner.factor.dates().to_vec(),
        instruments: owner.factor.instruments().to_vec(),
        values,
        missing: owner.factor.panel_wire().missing.clone(),
    };
    Ok(ReplayedStratFactor {
        input,
        panel,
        binding: owner.binding,
        research_scope_id,
        calendar_fingerprint: owner
            .factor
            .stable_input_version()
            .calendar
            .content_fingerprint
            .clone(),
        decision_event_id: current.decision_event_id,
    })
}

fn semantic_kind_for_artifact(artifact_kind: &str) -> Option<WarehouseEntityKind> {
    match artifact_kind {
        "factor-family" => Some(WarehouseEntityKind::Family),
        "factor-family-alias" => Some(WarehouseEntityKind::FamilyAlias),
        "factor-family-policy" => Some(WarehouseEntityKind::FamilyPolicy),
        "factor-cohort" => Some(WarehouseEntityKind::Cohort),
        "factor-hypothesis-attempt" => Some(WarehouseEntityKind::HypothesisAttempt),
        "factor-cohort-attempt-link" => Some(WarehouseEntityKind::CohortAttemptLink),
        "factor-multiple-testing-snapshot" => Some(WarehouseEntityKind::MultipleTestingSnapshot),
        "factor-oos-ledger-entry" => Some(WarehouseEntityKind::OutOfSampleLedgerEntry),
        _ => None,
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Legacy semantic owner row builder threads deduplication index and provenance metadata"
)]
fn push_semantic_owner_row_if_new(
    rows: &mut Vec<WarehouseRow>,
    owner: &PreparedW2Artifact,
    entity_kind: WarehouseEntityKind,
    subject_id: String,
    family_id: &WarehouseForeignId,
    cohort_id: Option<&str>,
    store: &FactorWarehouseStore,
    context: &ArtifactWriteContext,
) -> Result<(), LabError> {
    let manifest = owner.artifact.manifest();
    let payload_ref = WarehousePayloadRef::from_manifest(
        manifest,
        owner.evidence_ref.owner_fingerprint().to_string(),
    )
    .map_err(|error| owner_error("W2 payload ref", error.to_string()))?;
    let encoded_ref = payload_ref
        .encode_canonical()
        .map_err(|error| owner_error("W2 payload ref encode", error.to_string()))?;
    let committed = committed_rows_for_identity(
        store,
        entity_kind,
        &owner.owner_id,
        "W2 semantic reuse lookup",
    )?;
    match committed.as_slice() {
        [] => rows.push(
            WarehouseRow::draft(
                store.config().research_namespace.clone(),
                entity_kind,
                owner.owner_id.clone(),
                subject_id.clone(),
                Some(family_id.as_str().to_string()),
                cohort_id.map(str::to_string),
                0,
                manifest.semantic_version.clone(),
                encoded_ref.clone(),
                owner.evidence_ref.owner_fingerprint().to_string(),
                context,
            )
            .map_err(|error| owner_error("W2 semantic row", error.to_string()))?,
        ),
        [existing]
            if existing.entity_kind == entity_kind
                && existing.entity_id == owner.owner_id
                && existing.subject_id == subject_id
                && existing.family_id.as_deref() == Some(family_id.as_str())
                && existing.payload == encoded_ref
                && existing.source_fingerprint == owner.evidence_ref.owner_fingerprint() => {}
        _ => {
            return Err(owner_error(
                "W2 semantic reuse lookup",
                "semantic owner is ambiguous or differs from immutable content",
            ));
        }
    }
    Ok(())
}

fn semantic_subject(
    kind: WarehouseEntityKind,
    input: &CohortPublicationInput<'_>,
    owner_id: &str,
) -> String {
    match kind {
        WarehouseEntityKind::Cohort
        | WarehouseEntityKind::CohortAttemptLink
        | WarehouseEntityKind::MultipleTestingSnapshot
        | WarehouseEntityKind::OutOfSampleLedgerEntry => input.cohort.id.as_str().to_string(),
        WarehouseEntityKind::HypothesisAttempt => input.family.id.as_str().to_string(),
        WarehouseEntityKind::Family
        | WarehouseEntityKind::FamilyAlias
        | WarehouseEntityKind::FamilyPolicy => input.family.id.as_str().to_string(),
        _ => owner_id.to_string(),
    }
}

fn push_immutable_row_if_new(
    rows: &mut Vec<WarehouseRow>,
    candidate: WarehouseRow,
    store: &FactorWarehouseStore,
    label: &str,
) -> Result<(), LabError> {
    if let Some(existing) = rows.iter().find(|row| {
        row.entity_kind == candidate.entity_kind && row.entity_id == candidate.entity_id
    }) {
        return if immutable_row_content_matches(existing, &candidate) {
            Ok(())
        } else {
            Err(owner_error(
                label,
                "immutable semantic row differs within the pending batch",
            ))
        };
    }
    let committed =
        committed_rows_for_identity(store, candidate.entity_kind, &candidate.entity_id, label)?;
    match committed.as_slice() {
        [] => rows.push(candidate),
        [existing] if immutable_row_content_matches(existing, &candidate) => {}
        _ => {
            return Err(owner_error(
                label,
                "immutable semantic row is ambiguous or differs from committed content",
            ));
        }
    }
    Ok(())
}

fn immutable_row_content_matches(existing: &WarehouseRow, candidate: &WarehouseRow) -> bool {
    existing.entity_kind == candidate.entity_kind
        && existing.entity_id == candidate.entity_id
        && existing.subject_id == candidate.subject_id
        && existing.family_id == candidate.family_id
        && existing.event_sequence == candidate.event_sequence
        && existing.semantic_version == candidate.semantic_version
        && existing.payload == candidate.payload
        && existing.source_fingerprint == candidate.source_fingerprint
}

fn push_artifact_commit_if_new(
    rows: &mut Vec<WarehouseRow>,
    candidate: WarehouseRow,
    store: &FactorWarehouseStore,
) -> Result<(), LabError> {
    if let Some(existing) = rows.iter().find(|row| {
        row.entity_kind == candidate.entity_kind && row.entity_id == candidate.entity_id
    }) {
        return if reusable_content_row_matches(existing, &candidate) {
            Ok(())
        } else {
            Err(owner_error(
                "W2 artifact reuse lookup",
                "artifact commit differs within the pending batch",
            ))
        };
    }
    let committed = committed_rows_for_identity(
        store,
        WarehouseEntityKind::ArtifactCommit,
        &candidate.entity_id,
        "W2 artifact reuse lookup",
    )?;
    match committed.as_slice() {
        [] => rows.push(candidate),
        [existing] if reusable_content_row_matches(existing, &candidate) => {}
        _ => {
            return Err(owner_error(
                "W2 artifact reuse lookup",
                "artifact commit is ambiguous or differs from immutable content",
            ));
        }
    }
    Ok(())
}

fn reusable_content_row_matches(existing: &WarehouseRow, candidate: &WarehouseRow) -> bool {
    existing.entity_kind == candidate.entity_kind
        && existing.entity_id == candidate.entity_id
        && existing.subject_id == candidate.subject_id
        && existing.family_id == candidate.family_id
        && existing.semantic_version == candidate.semantic_version
        && existing.payload == candidate.payload
        && existing.source_fingerprint == candidate.source_fingerprint
}

fn push_dependency_row_if_new(
    rows: &mut Vec<WarehouseRow>,
    candidate: WarehouseRow,
    store: &FactorWarehouseStore,
) -> Result<(), LabError> {
    if let Some(existing) = rows.iter().find(|row| {
        row.entity_kind == candidate.entity_kind && row.entity_id == candidate.entity_id
    }) {
        return if reusable_content_row_matches(existing, &candidate) {
            Ok(())
        } else {
            Err(owner_error(
                "W2 dependency reuse lookup",
                "dependency row differs within the pending batch",
            ))
        };
    }
    let committed = committed_rows_for_identity(
        store,
        WarehouseEntityKind::DependencyEdge,
        &candidate.entity_id,
        "W2 dependency reuse lookup",
    )?;
    match committed.as_slice() {
        [] => rows.push(candidate),
        [existing] if reusable_content_row_matches(existing, &candidate) => {}
        _ => {
            return Err(owner_error(
                "W2 dependency reuse lookup",
                "dependency row is ambiguous or differs from immutable content",
            ));
        }
    }
    Ok(())
}

fn artifact_commit_row(
    owner: &PreparedW2Artifact,
    family_id: &WarehouseForeignId,
    cohort_id: Option<&str>,
    store: &FactorWarehouseStore,
    context: &ArtifactWriteContext,
) -> Result<WarehouseRow, LabError> {
    let manifest = owner.artifact.manifest();
    WarehouseRow::draft(
        store.config().research_namespace.clone(),
        WarehouseEntityKind::ArtifactCommit,
        owner.artifact.id().as_str(),
        owner.owner_id.clone(),
        Some(family_id.as_str().to_string()),
        cohort_id.map(str::to_string),
        0,
        manifest.semantic_version.clone(),
        serde_json::to_vec(manifest)
            .map_err(|error| owner_error("W2 artifact manifest encode", error.to_string()))?,
        manifest.source_fingerprint.clone(),
        context,
    )
    .map_err(|error| owner_error("W2 artifact commit", error.to_string()))
}

fn artifact_commit_from_prepared(
    artifact: &PreparedArtifact,
    subject_id: &str,
    family_id: &WarehouseForeignId,
    cohort_id: Option<&str>,
    store: &FactorWarehouseStore,
    context: &ArtifactWriteContext,
) -> Result<WarehouseRow, LabError> {
    let manifest = artifact.manifest();
    WarehouseRow::draft(
        store.config().research_namespace.clone(),
        WarehouseEntityKind::ArtifactCommit,
        artifact.id().as_str(),
        subject_id,
        Some(family_id.as_str().to_string()),
        cohort_id.map(str::to_string),
        0,
        manifest.semantic_version.clone(),
        serde_json::to_vec(manifest)
            .map_err(|error| owner_error("W2 artifact manifest encode", error.to_string()))?,
        manifest.source_fingerprint.clone(),
        context,
    )
    .map_err(|error| owner_error("W2 artifact commit", error.to_string()))
}

fn dependency_row(
    edge: &WarehouseDependencyEdge,
    family_id: &WarehouseForeignId,
    cohort_id: Option<&str>,
    store: &FactorWarehouseStore,
    context: &ArtifactWriteContext,
) -> Result<WarehouseRow, LabError> {
    WarehouseRow::draft(
        store.config().research_namespace.clone(),
        WarehouseEntityKind::DependencyEdge,
        edge.id.as_str(),
        edge.to_id.as_str(),
        Some(family_id.as_str().to_string()),
        cohort_id.map(str::to_string),
        0,
        "dependency-edge-1",
        serde_json::to_vec(edge)
            .map_err(|error| owner_error("W2 dependency encode", error.to_string()))?,
        edge.owner_source_fingerprint.clone(),
        context,
    )
    .map_err(|error| owner_error("W2 dependency row", error.to_string()))
}

#[allow(
    clippy::too_many_arguments,
    reason = "Legacy phase-one task artifact builder preserves established public warehouse contract"
)]
pub fn prepare_phase_one_task_artifacts(
    release_input: &FactorReleaseInput,
    operators: &OperatorRegistry,
    factor_value_json: &str,
    data_registry: &DatasetRegistry,
    factor_backtest_json: &str,
    strict_output_json: &str,
    allocation: Option<(u64, u64)>,
    prepare: &mut impl FnMut(
        &dyn CanonicalArtifactEncoder,
    ) -> Result<PreparedArtifact, PersistenceError>,
) -> Result<PreparedPhaseOneArtifacts, LabError> {
    if let Some((retained_graph_bytes, remaining_bytes)) = allocation {
        phase_one_packaging_allocation(
            [factor_value_json, factor_backtest_json, strict_output_json],
            retained_graph_bytes,
            remaining_bytes,
        )?;
    }
    let strict = StrictFactorTestOutput::decode(strict_output_json)
        .map_err(|e| owner_error("strict factor output", format!("{e:?}")))?;
    let report_json = strict
        .report
        .encode()
        .map_err(|e| owner_error("strict report encode", format!("{e:?}")))?;
    let binding_bytes = strict
        .binding
        .encode_canonical()
        .map_err(|e| owner_error("strict binding encode", format!("{e:?}")))?;
    // The validated warehouse owners replace this initial decoded copy.
    drop(strict);
    prepare_phase_one_artifacts_inner(
        release_input,
        operators,
        factor_value_json,
        Some(data_registry),
        factor_backtest_json,
        &report_json,
        &binding_bytes,
        prepare,
    )
}

pub fn phase_one_packaging_allocation<const N: usize>(
    payloads: [&str; N],
    retained_graph_bytes: u64,
    remaining_bytes: u64,
) -> Result<u64, LabError> {
    let overflow = || LabError::ResourceLimit {
        detail: "Phase One packaging allocation overflow".into(),
    };
    // canonical_len invokes the expression/release encoder. Reserve its
    // admitted envelope before calling that allocating codec at all.
    let payload_bytes =
        payloads
            .iter()
            .try_fold(FactorReleaseInput::MAX_CANONICAL_BYTES, |bytes, payload| {
                bytes
                    .checked_add(u64::try_from(payload.len()).map_err(|_| overflow())?)
                    .ok_or_else(overflow)
            })?;
    // Match the checkpoint byte envelope. It covers encoded owners and
    // writer/page scratch; count the sink's emitted and next chunks plus the
    // Arrow payload copy explicitly. Precharge parser escape scratch here.
    let mut peak = payload_bytes
        .checked_mul(12)
        .and_then(|bytes| bytes.checked_add(retained_graph_bytes))
        .and_then(|bytes| bytes.checked_add(3 * ARTIFACT_CHUNK_BYTES as u64))
        .ok_or_else(overflow)?;
    let check = |bytes| {
        if bytes > remaining_bytes {
            Err(LabError::ResourceLimit {
                detail: format!(
                    "Phase One packaging requires {bytes} bytes; remaining grant {remaining_bytes}"
                ),
            })
        } else {
            Ok(())
        }
    };
    check(peak)?;
    for payload in payloads {
        // Exact codec-tree shape includes short numeric/null array entries.
        // Four overlapping tree envelopes cover decoded owners, validation
        // copies and the missing/similarity projections, as in owner reopening.
        let heap = u64::try_from(payload.len()).map_err(|_| overflow())?;
        peak = heap
            .checked_mul(4)
            .and_then(|bytes| peak.checked_add(bytes))
            .ok_or_else(overflow)?;
        check(peak)?;
    }
    Ok(peak)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Legacy phase-one artifact builder preserves established public warehouse contract"
)]
pub fn prepare_phase_one_artifacts(
    release_input: &FactorReleaseInput,
    operators: &OperatorRegistry,
    factor_value_json: &str,
    data_registry: &DatasetRegistry,
    factor_backtest_json: &str,
    strict_report_json: &str,
    strict_binding_bytes: &[u8],
    store: &FactorWarehouseStore,
    context: &ArtifactWriteContext,
) -> Result<PreparedPhaseOneArtifacts, LabError> {
    prepare_phase_one_artifacts_inner(
        release_input,
        operators,
        factor_value_json,
        Some(data_registry),
        factor_backtest_json,
        strict_report_json,
        strict_binding_bytes,
        &mut |encoder| store.put_artifact(encoder, context),
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "Legacy phase-one inner artifact builder threads release, backtest, and policy parameters"
)]
fn prepare_phase_one_artifacts_inner(
    release_input: &FactorReleaseInput,
    operators: &OperatorRegistry,
    factor_value_json: &str,
    data_registry: Option<&DatasetRegistry>,
    factor_backtest_json: &str,
    strict_report_json: &str,
    strict_binding_bytes: &[u8],
    prepare: &mut impl FnMut(
        &dyn CanonicalArtifactEncoder,
    ) -> Result<PreparedArtifact, PersistenceError>,
) -> Result<PreparedPhaseOneArtifacts, LabError> {
    release_input
        .validate(operators)
        .map_err(|error| owner_error("release input", format!("{error:?}")))?;
    let release_bytes = release_input
        .encode_canonical()
        .map_err(|error| owner_error("release input encode", format!("{error:?}")))?;
    let factor = match data_registry {
        Some(registry) => FactorValueRecord::decode(factor_value_json, Some(registry)),
        None => FactorValueRecord::decode_committed(factor_value_json),
    }
    .map_err(|error| owner_error("factor value", format!("{error:?}")))?;
    let factor_bytes = serde_json::to_vec(&factor)
        .map_err(|error| owner_error("factor value encode", error.to_string()))?;
    let backtest = FactorBacktestRecord::decode(factor_backtest_json)
        .map_err(|error| owner_error("factor backtest", format!("{error:?}")))?;
    let backtest_bytes = backtest
        .encode()
        .map_err(|error| owner_error("factor backtest encode", format!("{error:?}")))?
        .into_bytes();
    let report = StrictFactorTestReport::decode(strict_report_json)
        .map_err(|error| owner_error("strict factor report", format!("{error:?}")))?;
    let report_bytes = report
        .encode()
        .map_err(|error| owner_error("strict factor report encode", format!("{error:?}")))?
        .into_bytes();
    let strict_binding = StrictFactorTestBinding::decode_canonical(strict_binding_bytes)
        .map_err(|error| owner_error("strict factor binding", format!("{error:?}")))?;

    validate_owner_joins(
        release_input,
        operators,
        &factor,
        &backtest,
        &report,
        &strict_binding,
    )?;

    let release_source = release_input.release.id.as_str();
    let encoders = [
        BytesArtifactEncoder {
            kind: "factor-release-input",
            semantic_version: "factor-release-input-1",
            source_fingerprint: release_source,
            bytes: &release_bytes,
        },
        BytesArtifactEncoder {
            kind: "factor-value-record",
            semantic_version: "factor-value-record-2",
            source_fingerprint: factor.deterministic_fingerprint(),
            bytes: &factor_bytes,
        },
        BytesArtifactEncoder {
            kind: "factor-backtest-record",
            semantic_version: "serial-signed-factor-1",
            source_fingerprint: &backtest.deterministic_fingerprint,
            bytes: &backtest_bytes,
        },
        BytesArtifactEncoder {
            kind: "strict-factor-test-report",
            semantic_version: "strict-factor-test-1",
            source_fingerprint: &report.deterministic_fingerprint,
            bytes: &report_bytes,
        },
    ];
    let mut artifacts = Vec::new();
    artifacts
        .try_reserve_exact(encoders.len() + 3)
        .map_err(|_| LabError::ResourceLimit {
            detail: "Phase One artifact roster allocation failed".to_string(),
        })?;
    for encoder in &encoders {
        artifacts.push(
            prepare(encoder)
                .map_err(|error| owner_error("warehouse artifact prepare", error.to_string()))?,
        );
    }
    artifacts.push(
        prepare(&StrictBindingEncoder {
            binding: &strict_binding,
        })
        .map_err(|error| owner_error("warehouse strict binding prepare", error.to_string()))?,
    );

    let value_manifest = factor_value_manifest(
        release_input,
        &factor,
        artifacts[1].id(),
        &backtest.code_git_hash,
    )?;
    let value_id = value_manifest.id.clone();
    let build_fingerprint = value_manifest.build_fingerprint.clone();

    let label_owner_bytes = serde_json::to_vec(&report.label_input_version)
        .map_err(|error| owner_error("label panel version encode", error.to_string()))?;
    let label_input_version = StablePanelVersion::from_owner_bytes(
        label_owner_bytes,
        report.label_input_version.fingerprint.clone(),
    )
    .map_err(|error| owner_error("label stable panel version", error.to_string()))?;
    let test_declaration_fingerprint = backtest
        .config
        .test_declaration_fingerprint()
        .map_err(|error| owner_error("backtest test declaration", format!("{error:?}")))?;
    let performance_snapshot = PerformanceSnapshot::derive(
        value_id,
        artifacts[2].id().clone(),
        backtest.deterministic_fingerprint.clone(),
        artifacts[3].id().clone(),
        report.deterministic_fingerprint.clone(),
        artifacts[4].id().clone(),
        strict_binding.deterministic_fingerprint.clone(),
        label_input_version,
        test_declaration_fingerprint,
        build_fingerprint,
    )
    .map_err(|error| owner_error("performance snapshot", error.to_string()))?;
    let value_manifest_bytes = serde_json::to_vec(&value_manifest)
        .map_err(|error| owner_error("factor value manifest encode", error.to_string()))?;
    artifacts.push(
        prepare(&BytesArtifactEncoder {
            kind: "factor-value-manifest",
            semantic_version: "factor-value-manifest-1",
            source_fingerprint: value_manifest.id.as_str(),
            bytes: &value_manifest_bytes,
        })
        .map_err(|error| owner_error("factor value manifest artifact", error.to_string()))?,
    );
    let performance_snapshot_bytes = serde_json::to_vec(&performance_snapshot)
        .map_err(|error| owner_error("performance snapshot encode", error.to_string()))?;
    artifacts.push(
        prepare(&BytesArtifactEncoder {
            kind: "performance-snapshot",
            semantic_version: "performance-snapshot-2",
            source_fingerprint: performance_snapshot.id.as_str(),
            bytes: &performance_snapshot_bytes,
        })
        .map_err(|error| owner_error("performance snapshot artifact", error.to_string()))?,
    );
    let research_scope_id = release_input
        .research_scope_id(operators)
        .map_err(|error| owner_error("factor research scope", format!("{error:?}")))?;
    let participation = factor
        .panel_wire()
        .missing
        .iter()
        .map(|reason| !matches!(reason, Some(MissingReason::NotInUniverse)))
        .collect::<Vec<_>>();
    let similarity_value = SimilarityValuePanel {
        value_id: value_manifest.id.clone(),
        value_content_id: value_manifest.content_id.clone(),
        performance_id: performance_snapshot.id.clone(),
        research_scope_id,
        dates: factor.dates().to_vec(),
        instruments: factor.instruments().to_vec(),
        values: factor.values().to_vec(),
        participation,
        factor_panel_fingerprint: strict_binding.factor_panel_fingerprint.clone(),
        participation_mask_fingerprint: strict_binding.participation_mask_fingerprint.clone(),
        source_fingerprint: String::new(),
    }
    .seal_from_owner(factor.deterministic_fingerprint())
    .map_err(|error| owner_error("similarity value projection", format!("{error:?}")))?;

    Ok(PreparedPhaseOneArtifacts {
        release_input_artifact_id: artifacts[0].id().to_string(),
        factor_value_artifact_id: artifacts[1].id().to_string(),
        backtest_artifact_id: artifacts[2].id().to_string(),
        strict_report_artifact_id: artifacts[3].id().to_string(),
        strict_binding_artifact_id: artifacts[4].id().to_string(),
        value_manifest,
        performance_snapshot,
        artifacts,
        release_input_fingerprint: hash_bytes(&release_bytes),
        similarity_value: Arc::new(similarity_value),
        strict_report: Arc::new(report),
        strict_binding: Arc::new(strict_binding),
    })
}

fn factor_value_manifest(
    release_input: &FactorReleaseInput,
    factor: &FactorValueRecord,
    factor_value_artifact_id: &WarehouseArtifactId,
    code_git_hash: &str,
) -> Result<FactorValueManifest, LabError> {
    let stable_panel_bytes = serde_json::to_vec(factor.stable_input_version())
        .map_err(|error| owner_error("factor panel version encode", error.to_string()))?;
    let quality_bytes = serde_json::to_vec(factor.provenance())
        .map_err(|error| owner_error("factor provenance encode", error.to_string()))?;
    let value_semantics_fingerprint = hash_json(&(
        "lagged-factor-value-semantics-1",
        factor.direction(),
        factor.normalization(),
        factor.lag_sessions(),
    ))?;
    let missing = factor
        .panel_wire()
        .missing
        .iter()
        .map(|reason| reason.as_ref().map(canonical_missing_reason))
        .collect::<Vec<_>>();
    let content_id = FactorValueContentId::derive(&CanonicalFactorValueInput {
        value_semantics_fingerprint: &value_semantics_fingerprint,
        stable_panel_version: &stable_panel_bytes,
        quality_evidence: &quality_bytes,
        values: &factor.panel_wire().values,
        missing: &missing,
    })
    .map_err(|error| owner_error("factor value content identity", error.to_string()))?;
    let release_id = WarehouseForeignId::parse(release_input.release.id.as_str().to_string())
        .map_err(|error| owner_error("factor release id", error.to_string()))?;
    let revision_bytes = serde_json::to_vec(factor.revision_chain())
        .map_err(|error| owner_error("factor revision encode", error.to_string()))?;
    let evaluation_bytes = release_input.release.evaluation_id.as_str().as_bytes();
    let build_fingerprint = hash_bytes(code_git_hash.as_bytes());
    let value_id = FactorValueId::derive(
        &release_id,
        &content_id,
        evaluation_bytes,
        &revision_bytes,
        build_fingerprint.as_bytes(),
    )
    .map_err(|error| owner_error("factor value identity", error.to_string()))?;
    let stable_panel_version = StablePanelVersion::from_owner_bytes(
        stable_panel_bytes,
        factor.stable_input_version().fingerprint.clone(),
    )
    .map_err(|error| owner_error("factor stable panel version", error.to_string()))?;
    let value_manifest = FactorValueManifest {
        format_version: alfars_warehouse::WAREHOUSE_FORMAT_VERSION,
        id: value_id.clone(),
        content_id,
        release_id,
        value_semantics_fingerprint,
        factor_value_artifact_id: factor_value_artifact_id.clone(),
        factor_value_fingerprint: factor.deterministic_fingerprint().to_string(),
        stable_panel_version,
        revision_chain_fingerprint: factor.revision_chain().deterministic_fingerprint.clone(),
        quality_marks_fingerprint: hash_json(factor.quality_marks())?,
        build_fingerprint: build_fingerprint.clone(),
    };
    value_manifest
        .validate()
        .map_err(|error| owner_error("factor value manifest", error.to_string()))?;

    Ok(value_manifest)
}

fn validate_owner_joins(
    release_input: &FactorReleaseInput,
    operators: &OperatorRegistry,
    factor: &FactorValueRecord,
    backtest: &FactorBacktestRecord,
    report: &StrictFactorTestReport,
    binding: &StrictFactorTestBinding,
) -> Result<(), LabError> {
    let parsed = parse_checked_program(factor.expression(), operators)
        .map_err(|error| owner_error("factor expression", format!("{error:?}")))?;
    let expected_direction = match release_input.release.direction {
        FactorDirection::Long => "long",
        FactorDirection::Reverse => "reverse",
    };
    let market_matches = release_input
        .release
        .market_params
        .markets
        .iter()
        .any(|market| market.market == factor.market());
    // FactorRun proves the complete resolved universe before it stamps the stable
    // release/evaluation pair. The legacy backtest carrier can independently
    // restate only the named base, not the explicit PoolContract fingerprint.
    let universe_matches = release_input
        .release
        .universe
        .named_pit()
        .is_none_or(|(resolved_base, _)| resolved_base == backtest.universe);
    let mut mismatches = Vec::new();
    let mut require = |name: &'static str, matches: bool| {
        if !matches {
            mismatches.push(name);
        }
    };
    require(
        "definition_expression",
        release_input
            .definition
            .verify_committed_expression(parsed.normalized())
            .is_ok(),
    );
    require(
        "factor_release_id",
        factor.stable_release_id() == Some(release_input.release.id.as_str()),
    );
    require(
        "factor_evaluation_id",
        factor.stable_evaluation_id() == Some(release_input.release.evaluation_id.as_str()),
    );
    require(
        "backtest_release_id",
        backtest.stable_release_id.as_deref() == Some(release_input.release.id.as_str()),
    );
    require(
        "backtest_evaluation_id",
        backtest.stable_evaluation_id.as_deref()
            == Some(release_input.release.evaluation_id.as_str()),
    );
    require(
        "local_factor_id",
        backtest.factor_id == factor.id().to_string(),
    );
    require("direction", factor.direction() == expected_direction);
    require("market", market_matches);
    require("universe", universe_matches);
    require(
        "backtest_factor_instance",
        backtest.factor_instance == factor.deterministic_fingerprint(),
    );
    require(
        "backtest_expression",
        backtest.expression == factor.expression(),
    );
    require("backtest_market", backtest.market == factor.market());
    let factor_legacy_version = to_legacy_stable_panel_version(factor.stable_input_version())
        .map_err(|error| owner_error("factor lineage", format!("{error:?}")))?;
    require(
        "backtest_factor_input_version",
        backtest.factor_input_version == factor_legacy_version,
    );
    require("report_factor_id", report.factor_id.as_u64() == factor.id());
    require(
        "report_factor_key",
        report.factor_key == backtest.factor_key,
    );
    require(
        "report_factor_instance",
        report.factor_instance == factor.deterministic_fingerprint(),
    );
    require(
        "report_expression",
        report.expression == factor.expression(),
    );
    require("report_market", report.market == factor.market());
    require("report_universe", report.universe == backtest.universe);
    require(
        "report_factor_input_version",
        report.factor_input_version == factor_legacy_version,
    );
    require(
        "report_backtest_fingerprint",
        report.backtest_fingerprint == backtest.deterministic_fingerprint,
    );
    require(
        "report_weight_fingerprint",
        report.long_short_weight_fingerprint == backtest.long_short_weights.payload_fingerprint,
    );
    require(
        "binding_report_fingerprint",
        binding.strict_report_fingerprint == report.deterministic_fingerprint,
    );
    require(
        "binding_test_declaration",
        binding.test_declaration_fingerprint == backtest.test_declaration_fingerprint,
    );
    require(
        "binding_factor_panel",
        binding.factor_panel_fingerprint == factor.deterministic_fingerprint(),
    );
    require(
        "binding_participation_mask",
        factor.mask_fingerprint().as_deref()
            == Some(binding.participation_mask_fingerprint.as_str()),
    );
    require(
        "binding_label_input_version",
        binding.label.source_input_version == report.label_input_version,
    );
    if !mismatches.is_empty() {
        return Err(owner_error(
            "phase-one immutable ingestion",
            format!(
                "release/value/backtest/report owner join mismatch: {}",
                mismatches.join(",")
            ),
        ));
    }
    Ok(())
}

fn canonical_missing_reason(reason: &MissingReason) -> CanonicalMissingReason {
    match reason {
        MissingReason::Missing => CanonicalMissingReason::Missing,
        MissingReason::NotTradable => CanonicalMissingReason::NotTradable,
        MissingReason::Zero => CanonicalMissingReason::Zero,
        MissingReason::NotInUniverse => CanonicalMissingReason::NotInUniverse,
    }
}

fn hash_json<T: serde::Serialize + ?Sized>(value: &T) -> Result<String, LabError> {
    let bytes = serde_json::to_vec(value)
        .map_err(|error| owner_error("canonical hash encode", error.to_string()))?;
    Ok(hash_bytes(&bytes))
}

fn hash_bytes(bytes: &[u8]) -> String {
    Sha256Hasher::digest_hex(bytes)
}

fn owner_error(owner: &str, detail: impl Into<String>) -> LabError {
    LabError::Internal(format!("{owner}: {}", detail.into()))
}

fn diag_error(owner: &str, error: alfars_diag::DiagError) -> LabError {
    match error {
        alfars_diag::DiagError::ResourceLimit => LabError::ResourceLimit {
            detail: format!("{owner}: declared allocation cap exceeded or reservation failed"),
        },
        other => owner_error(owner, format!("{other:?}")),
    }
}

#[cfg(test)]
#[cfg(target_os = "linux")]
mod relocated_persistence_projection_tests {
    use alfars_warehouse::{
        ArtifactWriteContext, FactorWarehouseConfig, FactorWarehouseStore,
        PreparedFamilyProjectionDelta, WarehouseBatchDraft, WarehouseBatchTrigger,
        WarehouseEntityKind, WarehouseForeignId, WarehouseRow,
    };
    fn hex(ch: char) -> String {
        std::iter::repeat_n(ch, 64).collect()
    }
    fn context(ts: u64) -> ArtifactWriteContext {
        ArtifactWriteContext {
            attempted_at_micros: ts,
            code_git_hash: "test".into(),
        }
    }
    fn store(name: &str) -> (tempfile::TempDir, FactorWarehouseStore, WarehouseForeignId) {
        let dir = tempfile::tempdir().unwrap();
        let cfg = FactorWarehouseConfig {
            format_version: 1,
            research_namespace: name.into(),
            root: dir.path().join("wh"),
            max_artifact_bytes: 16 * 1024 * 1024,
            max_inline_metadata_bytes: 1024 * 1024,
            max_batch_metadata_bytes: 4 * 1024 * 1024,
            max_batch_metadata_rows: 1024,
            max_batch_candidates: 1024,
            max_query_rows: 1024,
            orphan_grace_micros: 60_000_000,
        };
        let s = FactorWarehouseStore::open(&cfg).unwrap();
        let fam = WarehouseForeignId::parse(hex('1')).unwrap();
        (dir, s, fam)
    }
    #[test]
    fn factor_warehouse_family_projection_sealed_owner_complete() {
        let (_directory, store, family) = store("sealed-projection");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let alias = WarehouseRow::draft(
            store.config().research_namespace.clone(),
            WarehouseEntityKind::CandidateAlias,
            hex('2'),
            hex('1'),
            Some(family.as_str().to_string()),
            None,
            0,
            "candidate-alias-1",
            b"alias".to_vec(),
            hex('a'),
            &context(2),
        )
        .unwrap();
        let draft = WarehouseBatchDraft::assemble(
            &store.config().research_namespace,
            WarehouseBatchTrigger::AliasOnly,
            family,
            head.batch_id.clone(),
            head.deterministic_fingerprint.clone(),
            vec![alias],
            store.config().max_batch_metadata_rows,
            store.config().max_batch_metadata_bytes,
        )
        .unwrap();
        assert!(PreparedFamilyProjectionDelta::w1_empty_audit(&draft, &head, Vec::new()).is_err());
        let projection = super::prepare_pre_admission_family_projection(&draft, &head).unwrap();
        store
            .prepare_batch(draft, projection, &[], &context(2))
            .unwrap();
    }
}
