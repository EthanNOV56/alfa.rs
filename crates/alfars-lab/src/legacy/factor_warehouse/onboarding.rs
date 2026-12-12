//! Frozen definition-library cohorts. Persistence owns checkpoint durability;
//! Expr/Data/Diag and the existing warehouse own all financial computation.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;

use crate::Sha256Hasher;
use chrono::Datelike;
use serde::{Deserialize, Serialize};

use super::research as factor_research;
use super::research::FactorBatchTestRequest;
use super::{
    self as factor_warehouse, LegacyLabWarehouseExt, LegacyOnboardingPanelProvider,
    warehouse_state, warehouse_state_mut,
};
use crate::data::OnboardingPanelProvider;
use crate::error::LabError;
use crate::factors::library::{DefinitionReadiness, LibraryDirection};
use crate::legacy::task_graph::lab_methods::{
    LegacyLabTaskGraphExt, empty_factor_registry, factor_registry_mut, factor_registry_ref,
};
#[cfg(test)]
use crate::legacy::task_graph::records;
use crate::legacy::task_graph::records::{ChronologicalFold, FactorDateRange};
use crate::legacy::task_graph::scheduler;
use crate::legacy::task_graph::tushare_hooks::{
    configured_universe_lake_for_lab, load_universes_from_store,
};
use crate::session::AlfarsLab;
use alfars_contracts::domain_ids::expr::{FactorCandidateId, FactorDirection, FactorReleaseId};
use alfars_core::time::{Date, DateRange, TradingDate};
use alfars_data::legacy::research::LegacyResearchEnvExt;
use alfars_data::legacy::research::factor_coverage::DailyFactorCoverage;
use alfars_expr::OperatorRegistry;
use alfars_warehouse::legacy::w2_diag::{
    FactorCohort, FactorEffectCaliber, FactorFamily, FactorFamilyAlias, FactorFamilyPolicy,
    W2StreamedCohortResourcePlanInput,
};
use alfars_warehouse::{
    ArtifactWriteContext, FactorWarehouseStore, WarehouseCheckpoint, WarehouseForeignId,
};

fn invalid(detail: impl Into<String>) -> LabError {
    LabError::Internal(format!("factor onboarding: {}", detail.into()))
}

pub(crate) fn onboarding_publication_id(
    store: &FactorWarehouseStore,
    cohort_id: &alfars_warehouse::CohortId,
) -> Result<Option<alfars_warehouse::WarehouseBatchId>, LabError> {
    let page = match store.rows(&alfars_warehouse::WarehouseQuery {
        entity_kind: Some(alfars_warehouse::WarehouseEntityKind::Cohort),
        entity_id: Some(cohort_id.as_str().into()),
        subject_id: None,
        family_id: None,
        cohort_id: None,
        after: None,
        limit: 1,
    }) {
        Ok(page) => page,
        Err(alfars_persistence::PersistenceError::NotFound) => {
            // A frozen plan can precede the first namespace publication. A
            // missing owner under an existing head must still reject.
            let error = match store.committed_view() {
                Err(alfars_persistence::PersistenceError::NotFound) => return Ok(None),
                Err(error) => error,
                Ok(_) => alfars_persistence::PersistenceError::NotFound,
            };
            return Err(AlfarsLab::research_persistence_error(error));
        }
        Err(error) => return Err(AlfarsLab::research_persistence_error(error)),
    };
    page.rows
        .first()
        .map(|row| {
            alfars_warehouse::WarehouseBatchId::parse(row.publication_id.clone())
                .map_err(|e| invalid(e.to_string()))
        })
        .transpose()
}

fn verify_source_build(expected: &str) -> Result<(), LabError> {
    if expected != alfars_core::provenance::source_build_id() {
        return Err(invalid(
            "source build differs from the frozen plan; completed candidates cannot be mixed with another implementation",
        ));
    }
    Ok(())
}

#[test]
fn factor_library_onboarding_rejects_changed_source_build() {
    assert!(verify_source_build(alfars_core::provenance::source_build_id()).is_ok());
    assert!(verify_source_build("another build at the same Git HEAD").is_err());
    assert!(verify_source_build("").is_err());
}

fn hash<T: Serialize>(value: &T) -> Result<String, LabError> {
    Ok(Sha256Hasher::digest_hex(
        serde_json::to_vec(value).map_err(|e| invalid(e.to_string()))?,
    ))
}

fn key(role: &str, id: &str) -> Result<WarehouseForeignId, LabError> {
    WarehouseForeignId::parse(hash(&("factor-onboarding.v1", role, id))?)
        .map_err(|e| invalid(e.to_string()))
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnboardingState {
    Planned,
    Running,
    Paused,
    Complete,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnboardingEvaluation {
    DailyLibrary,
    Pre2020Lgbm,
}

impl OnboardingEvaluation {
    fn chronology(self) -> Result<(DateRange, i32), LabError> {
        match self {
            Self::DailyLibrary => Ok((range(civil(2025, 1, 2)?, civil(2026, 9, 18)?)?, 2024)),
            Self::Pre2020Lgbm => Ok((range(civil(2018, 1, 2)?, civil(2019, 12, 31)?)?, 2017)),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OnboardingCandidate {
    pub definition_id: String,
    pub source_ids: Vec<String>,
    pub direction: FactorDirection,
    pub candidate_id: FactorCandidateId,
    pub release_id: FactorReleaseId,
    pub checkpoint_key: WarehouseForeignId,
    pub calculation_window: DateRange,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OnboardingResources {
    pub workers: usize,
    pub chunk_size: usize,
    pub max_allocation_bytes: u64,
    pub cells_per_candidate: u64,
    pub input_matrix_bytes: u64,
    pub input_retained_bytes: u64,
    pub largest_partition_allocation_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OnboardingPlan {
    pub format_version: u16,
    pub plan_id: String,
    pub status: OnboardingState,
    pub library_version: String,
    pub definition_ids: Vec<String>,
    pub candidates: Vec<OnboardingCandidate>,
    pub blocked_sources: BTreeMap<String, Vec<String>>,
    pub data_dependencies: BTreeMap<String, String>,
    pub calculation_windows: BTreeMap<String, DateRange>,
    pub execution_window: DateRange,
    pub admission_window: DateRange,
    pub folds: Vec<ChronologicalFold>,
    pub final_holdout: DateRange,
    pub policy: FactorFamilyPolicy,
    pub resources: OnboardingResources,
    pub errors: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FrozenOnboarding {
    format_version: u16,
    pub(crate) projection: OnboardingPlan,
    pub(crate) coverage: DailyFactorCoverage,
    execution_coverage: DailyFactorCoverage,
    required_fields: BTreeMap<String, String>,
    pub(crate) request: FactorBatchTestRequest,
    family: FactorFamily,
    family_alias: FactorFamilyAlias,
    pub(crate) cohort: FactorCohort,
    code_id: String,
    source_build_id: String,
    profile_fingerprint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    resource_revision: Option<ResourceRevision>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    declaration_repair: Option<DeclarationRepair>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    execution_repair: Option<DeclarationRepair>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ResourceRevision {
    plan_id: String,
    active_head_fingerprint: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DeclarationRepair {
    plan_id: String,
    active_head: WarehouseCheckpoint,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OnboardingFailure {
    pub candidate_id: Option<FactorCandidateId>,
    pub stage: String,
    pub cause: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OnboardingStatus {
    pub format_version: u16,
    pub plan_id: String,
    pub status: OnboardingState,
    pub total_candidates: usize,
    pub completed_candidates: usize,
    pub remaining_candidates: usize,
    pub current_candidate: Option<FactorCandidateId>,
    pub failures: Vec<OnboardingFailure>,
    pub warehouse_batch_id: Option<alfars_warehouse::WarehouseBatchId>,
    pub dispositions: Vec<factor_research::FactorBatchEntry>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Progress {
    format_version: u16,
    status: OnboardingState,
    current_candidate: Option<FactorCandidateId>,
    failures: Vec<OnboardingFailure>,
}

fn frozen_plan_id(frozen: &FrozenOnboarding) -> Result<String, LabError> {
    let plan = &frozen.projection;
    let base = hash(&(
        "daily-onboarding-1",
        plan.definition_ids.iter().collect::<BTreeSet<_>>(),
        &frozen.request,
        &frozen.coverage.content_fingerprint,
        (
            &plan.execution_window,
            &frozen.execution_coverage.content_fingerprint,
        ),
        &plan.policy,
        &frozen.cohort.cutoff_fingerprint,
        &frozen.code_id,
        &frozen.source_build_id,
        plan.resources.chunk_size,
    ))?;
    let resource_id = match &frozen.resource_revision {
        Some(origin) => hash(&("daily-onboarding-resource-revision-1", base, origin)),
        None => Ok(base),
    }?;
    let declaration_id = match &frozen.declaration_repair {
        Some(origin) => hash(&("daily-onboarding-declaration-repair-1", resource_id, origin)),
        None => Ok(resource_id),
    }?;
    match &frozen.execution_repair {
        Some(origin) => hash(&(
            "daily-onboarding-execution-repair-1",
            declaration_id,
            origin,
        )),
        None => Ok(declaration_id),
    }
}

pub(crate) fn load_plan(
    store: &FactorWarehouseStore,
    id: &str,
) -> Result<FrozenOnboarding, LabError> {
    let frozen = read_state::<FrozenOnboarding>(store, &key("plan", id)?)?
        .ok_or_else(|| invalid(format!("unknown plan {id}")))?;
    let plan = &frozen.projection;
    frozen.request.validate()?;
    frozen
        .cohort
        .validate(&frozen.family, &plan.policy)
        .map_err(|e| invalid(format!("frozen cohort: {e:?}")))?;
    let expected_id = frozen_plan_id(&frozen)?;
    if frozen.format_version != 1
        || plan.format_version != 1
        || plan.plan_id != id
        || expected_id != id
        || frozen.cohort.submission_id != id
        || plan.resources.workers != 1
        || plan.resources.chunk_size == 0
        || plan.resources.max_allocation_bytes != frozen.request.max_task_allocation_bytes
        || plan
            .candidates
            .iter()
            .map(|c| c.candidate_id.clone())
            .collect::<Vec<_>>()
            != frozen.cohort.ordered_candidate_ids
        || plan.candidates.len() != frozen.request.candidates.len()
    {
        return Err(invalid("saved plan identity or frozen roster differs"));
    }
    frozen.request.validate()?;
    if let Some(source) = &frozen.request.share_exchange
        && (plan
            .data_dependencies
            .get("share_exchange_fingerprint")
            .map(String::as_str)
            != Some(source.fingerprint())
            || !plan
                .data_dependencies
                .contains_key("share_exchange_catalog"))
    {
        return Err(invalid(
            "saved source projection differs from frozen request",
        ));
    }
    for candidate in &plan.candidates {
        if candidate.checkpoint_key
            != key(
                "candidate",
                &format!("{id}:{}", candidate.candidate_id.as_str()),
            )?
        {
            return Err(invalid("saved candidate checkpoint identity differs"));
        }
    }
    Ok(frozen)
}

fn inspect_completions(
    store: &FactorWarehouseStore,
    frozen: &FrozenOnboarding,
    max_allocation_bytes: u64,
) -> (usize, Vec<OnboardingFailure>) {
    let mut count = 0;
    let mut failures = Vec::new();
    let operators = OperatorRegistry::platform();
    for expected in &frozen.projection.candidates {
        let result = (|| {
            if let Some((definition_id, candidate, declaration)) =
                factor_warehouse::checkpoint_phase_one_completion(
                    store,
                    &expected.checkpoint_key,
                    &operators,
                    max_allocation_bytes,
                )?
            {
                if definition_id != expected.definition_id
                    || candidate.id != expected.candidate_id
                    || candidate.release_id != expected.release_id
                    || declaration != frozen.cohort.test_declaration_fingerprint
                {
                    return Err(invalid(
                        "completion does not belong to the frozen candidate",
                    ));
                }
                count += 1;
            } else if let Some((id, stage, cause)) =
                factor_warehouse::checkpoint_phase_one_failure(store, &expected.checkpoint_key)?
            {
                failures.push(OnboardingFailure {
                    candidate_id: Some(id),
                    stage,
                    cause,
                });
            }
            Ok::<_, LabError>(())
        })();
        if let Err(error) = result {
            failures.push(OnboardingFailure {
                candidate_id: Some(expected.candidate_id.clone()),
                stage: "checkpoint_reopen".into(),
                cause: format!("{error:?}"),
            });
        }
    }
    (count, failures)
}

fn progress(store: &FactorWarehouseStore, id: &str) -> Result<Progress, LabError> {
    let value = read_state::<Progress>(store, &key("progress", id)?)?.unwrap_or(Progress {
        format_version: 1,
        status: OnboardingState::Planned,
        current_candidate: None,
        failures: vec![],
    });
    if value.format_version != 1 {
        return Err(invalid("unknown progress format"));
    }
    Ok(value)
}

// Compatibility with the exact persisted Debug form from the packaging gate.
fn packaging_resource_failure(cause: &str, ceiling: u64) -> bool {
    let Some(detail) = cause
        .strip_prefix("ResourceLimit { detail: \"Phase One packaging requires ")
        .and_then(|s| s.strip_suffix("\" }"))
    else {
        return false;
    };
    let Some((needed, remaining)) = detail.split_once(" bytes; remaining grant ") else {
        return false;
    };
    let decimal = |s: &str| {
        (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
            .then(|| s.parse::<u64>().ok())
            .flatten()
    };
    matches!((decimal(needed), decimal(remaining)), (Some(n), Some(r)) if n > r && r > 0 && r <= ceiling)
}

#[test]
fn factor_library_onboarding_resource_error_grammar() {
    // Exact error measured on the genuine 2010–2019 cohort, plus invalid
    // transport metadata. No market observations are fabricated.
    let observed = "ResourceLimit { detail: \"Phase One packaging requires 7692256770 bytes; remaining grant 3845266152\" }";
    assert!(packaging_resource_failure(observed, 4_294_967_296));
    assert!(!packaging_resource_failure(observed, 3_845_266_151));
    for invalid in [
        observed.replace("ResourceLimit", "Internal"),
        observed.replace("Phase One packaging", "finalization"),
        observed.replace("7692256770", "18446744073709551616"),
        observed.replace("7692256770", "3845266152"),
        observed.replace("7692256770", "+7692256770"),
        observed.replace("3845266152", "0"),
        format!("{observed} trailing"),
    ] {
        assert!(!packaging_resource_failure(&invalid, 4_294_967_296));
    }
}

pub(crate) fn require_incomplete_checkpoint(
    store: &FactorWarehouseStore,
    checkpoint: &WarehouseForeignId,
) -> Result<(), LabError> {
    if factor_warehouse::checkpoint_phase_one_identity(store, checkpoint)?.is_some() {
        return Err(invalid(
            "resource revision cannot replace completed candidate evidence",
        ));
    }
    Ok(())
}

fn verify_resource_revision_failure(
    store: &FactorWarehouseStore,
    frozen: &FrozenOnboarding,
) -> Result<(), LabError> {
    let progress = progress(store, &frozen.projection.plan_id)?;
    let [failure] = progress.failures.as_slice() else {
        return Err(invalid(
            "resource revision requires exactly one persisted failure",
        ));
    };
    if progress.status != OnboardingState::Paused
        || progress.current_candidate.is_none()
        || failure.candidate_id != progress.current_candidate
        || failure.stage != "phase_one"
        || !packaging_resource_failure(
            &failure.cause,
            frozen.projection.resources.max_allocation_bytes,
        )
    {
        return Err(invalid(
            "resource revision requires a paused packaging ResourceLimit",
        ));
    }
    let mut matched = false;
    for candidate in &frozen.projection.candidates {
        require_incomplete_checkpoint(store, &candidate.checkpoint_key)?;
        if let Some((id, stage, cause)) =
            factor_warehouse::checkpoint_phase_one_failure(store, &candidate.checkpoint_key)?
        {
            if Some(&id) != failure.candidate_id.as_ref()
                || id != candidate.candidate_id
                || stage != failure.stage
                || cause != failure.cause
            {
                return Err(invalid(
                    "resource revision checkpoint and progress failures differ",
                ));
            }
            matched = true;
        }
    }
    if !matched {
        return Err(invalid(
            "resource revision has no matching pending checkpoint",
        ));
    }
    Ok(())
}

fn revised_plan(
    prior: &FrozenOnboarding,
    origin: ResourceRevision,
    chunk_size: usize,
    max_allocation_bytes: u64,
    at: u64,
) -> Result<FrozenOnboarding, LabError> {
    if chunk_size == 0 || max_allocation_bytes <= prior.projection.resources.max_allocation_bytes {
        return Err(invalid(
            "resource revision requires a positive chunk and increased ceiling",
        ));
    }
    let mut next = prior.clone();
    next.resource_revision = Some(origin);
    next.request.max_task_allocation_bytes = max_allocation_bytes;
    next.projection.resources.max_allocation_bytes = max_allocation_bytes;
    next.projection.resources.chunk_size = chunk_size;
    next.projection.status = OnboardingState::Planned;
    next.code_id = alfars_core::provenance::git_hash().into();
    next.source_build_id = alfars_core::provenance::source_build_id().into();
    let declaration = factor_research::strict_test_declaration(&next.request)?;
    let id = frozen_plan_id(&next)?;
    next.projection.plan_id = id.clone();
    for candidate in &mut next.projection.candidates {
        candidate.checkpoint_key = key(
            "candidate",
            &format!("{id}:{}", candidate.candidate_id.as_str()),
        )?;
    }
    next.cohort = FactorCohort::freeze(
        &next.family,
        &next.projection.policy,
        prior.cohort.ordered_candidate_ids.clone(),
        declaration,
        prior.cohort.cutoff_fingerprint.clone(),
        prior.cohort.generation,
        prior.cohort.sequence,
        at,
        id.clone(),
        id,
    )
    .map_err(|e| invalid(format!("revised cohort: {e:?}")))?;
    Ok(next)
}

fn verify_resource_retry(
    prior: &FrozenOnboarding,
    existing: &FrozenOnboarding,
    previous_head: Option<&str>,
    chunk_size: usize,
    max_allocation_bytes: u64,
) -> Result<(), LabError> {
    let origin = existing
        .resource_revision
        .as_ref()
        .ok_or_else(|| invalid("plan is not the active frozen family"))?;
    if origin.plan_id != prior.projection.plan_id
        || previous_head != Some(origin.active_head_fingerprint.as_str())
    {
        return Err(invalid(
            "resource retry is not the immediate active transition",
        ));
    }
    let expected = revised_plan(
        prior,
        origin.clone(),
        chunk_size,
        max_allocation_bytes,
        existing.cohort.submitted_at_micros,
    )?;
    if hash(&expected)? != hash(existing)? {
        return Err(invalid("resource retry differs from active replacement"));
    }
    Ok(())
}

fn repaired_plan(
    prior: &FrozenOnboarding,
    origin: DeclarationRepair,
    at: u64,
) -> Result<FrozenOnboarding, LabError> {
    let mut next = prior.clone();
    next.declaration_repair = Some(origin);
    next.code_id = alfars_core::provenance::git_hash().into();
    next.source_build_id = alfars_core::provenance::source_build_id().into();
    next.projection.status = OnboardingState::Planned;
    let id = frozen_plan_id(&next)?;
    next.projection.plan_id = id.clone();
    for candidate in &mut next.projection.candidates {
        candidate.checkpoint_key = key(
            "candidate",
            &format!("{id}:{}", candidate.candidate_id.as_str()),
        )?;
    }
    next.cohort = FactorCohort::freeze(
        &next.family,
        &next.projection.policy,
        prior.cohort.ordered_candidate_ids.clone(),
        factor_research::strict_test_declaration(&next.request)?,
        prior.cohort.cutoff_fingerprint.clone(),
        prior.cohort.generation,
        prior.cohort.sequence,
        at,
        id.clone(),
        id,
    )
    .map_err(|e| invalid(format!("repaired cohort: {e:?}")))?;
    Ok(next)
}

#[derive(Clone, Copy)]
enum PlanRepair {
    Declaration,
    Execution,
}

impl PlanRepair {
    fn origin(self, plan: &FrozenOnboarding) -> Option<&DeclarationRepair> {
        match self {
            Self::Declaration => plan.declaration_repair.as_ref(),
            Self::Execution => plan.execution_repair.as_ref(),
        }
    }

    fn derive(
        self,
        prior: &FrozenOnboarding,
        origin: DeclarationRepair,
        at: u64,
    ) -> Result<FrozenOnboarding, LabError> {
        match self {
            Self::Declaration => repaired_plan(prior, origin, at),
            Self::Execution => {
                if prior.source_build_id == alfars_core::provenance::source_build_id()
                    || factor_research::strict_test_declaration(&prior.request)?
                        != prior.cohort.test_declaration_fingerprint
                {
                    return Err(invalid(
                        "execution repair needs a new build and unchanged valid declaration",
                    ));
                }
                let mut next = prior.clone();
                next.execution_repair = Some(origin);
                next.code_id = alfars_core::provenance::git_hash().into();
                next.source_build_id = alfars_core::provenance::source_build_id().into();
                next.projection.status = OnboardingState::Planned;
                let id = frozen_plan_id(&next)?;
                next.projection.plan_id = id.clone();
                for candidate in &mut next.projection.candidates {
                    candidate.checkpoint_key = key(
                        "candidate",
                        &format!("{id}:{}", candidate.candidate_id.as_str()),
                    )?;
                }
                next.cohort = FactorCohort::freeze(
                    &next.family,
                    &next.projection.policy,
                    prior.cohort.ordered_candidate_ids.clone(),
                    prior.cohort.test_declaration_fingerprint.clone(),
                    prior.cohort.cutoff_fingerprint.clone(),
                    prior.cohort.generation,
                    prior.cohort.sequence,
                    at,
                    id.clone(),
                    id,
                )
                .map_err(|e| invalid(format!("execution repair cohort: {e:?}")))?;
                Ok(next)
            }
        }
    }

    fn verify(
        self,
        store: &FactorWarehouseStore,
        prior: &FrozenOnboarding,
        head: &WarehouseCheckpoint,
    ) -> Result<(), LabError> {
        match self {
            Self::Declaration => verify_declaration_repair(store, prior, head),
            Self::Execution => {
                head.validate()
                    .map_err(AlfarsLab::research_persistence_error)?;
                let state = progress(store, &prior.projection.plan_id)?;
                if prior.source_build_id == alfars_core::provenance::source_build_id()
                    || head.namespace != store.config().research_namespace
                    || head.key != key("active-family", prior.family.id.as_str())?
                    || head.state.artifact_kind != "factor-onboarding-plan"
                    || head.state.semantic_version != "factor-onboarding-plan-1"
                    || head.state.source_fingerprint != head.key.as_str()
                    || head.state.complete_payload_sha256 != hash(&prior.projection.plan_id)?
                    || !head.artifacts.is_empty()
                    || state.status != OnboardingState::Paused
                    || state.failures.is_empty()
                    || onboarding_publication_id(store, &prior.cohort.id)?.is_some()
                {
                    return Err(invalid(
                        "execution repair requires the unpublished failed active plan on a different build",
                    ));
                }
                let mut failed_candidate = false;
                for candidate in &prior.projection.candidates {
                    if let Some((id, stage, _)) = factor_warehouse::checkpoint_phase_one_failure(
                        store,
                        &candidate.checkpoint_key,
                    )? {
                        if id != candidate.candidate_id || stage != "phase_one" {
                            return Err(invalid("failed checkpoint differs from frozen candidate"));
                        }
                        failed_candidate = true;
                        break;
                    }
                }
                if !failed_candidate {
                    return Err(invalid(
                        "execution repair requires a recorded candidate execution failure",
                    ));
                }
                Ok(())
            }
        }
    }
}

fn verify_declaration_repair(
    store: &FactorWarehouseStore,
    prior: &FrozenOnboarding,
    head: &WarehouseCheckpoint,
) -> Result<(), LabError> {
    let origin = prior
        .resource_revision
        .as_ref()
        .ok_or_else(|| invalid("declaration repair requires a resource successor"))?;
    let parent = load_plan(store, &origin.plan_id)?;
    let declaration = factor_research::strict_test_declaration(&prior.request)?;
    head.validate()
        .map_err(AlfarsLab::research_persistence_error)?;
    if prior.declaration_repair.is_some()
        || prior.cohort.test_declaration_fingerprint == declaration
        || prior.cohort.test_declaration_fingerprint != parent.cohort.test_declaration_fingerprint
        || parent.cohort.test_declaration_fingerprint
            != factor_research::strict_test_declaration(&parent.request)?
        || prior.request.max_task_allocation_bytes <= parent.request.max_task_allocation_bytes
        || head.namespace != store.config().research_namespace
        || head.key != key("active-family", prior.family.id.as_str())?
        || head.previous_fingerprint.as_deref() != Some(origin.active_head_fingerprint.as_str())
        || head.state.artifact_kind != "factor-onboarding-plan"
        || head.state.semantic_version != "factor-onboarding-plan-1"
        || head.state.source_fingerprint != head.key.as_str()
        || head.state.complete_payload_sha256 != hash(&prior.projection.plan_id)?
        || head.state.total_uncompressed_bytes
            != serde_json::to_vec(&prior.projection.plan_id)
                .map_err(|e| invalid(e.to_string()))?
                .len() as u64
        || !head.artifacts.is_empty()
        || progress(store, &prior.projection.plan_id)?.status != OnboardingState::Paused
        || onboarding_publication_id(store, &prior.cohort.id)?.is_some()
        || onboarding_publication_id(store, &parent.cohort.id)?.is_some()
    {
        return Err(invalid(
            "plan is not the unpublished CR-131 declaration defect",
        ));
    }
    verify_resource_revision_failure(store, &parent)?;

    // Reconstruct the old buggy successor using its recorded build/timestamp.
    // This compares all private economic/source fields, not a selected subset.
    let mut expected = revised_plan(
        &parent,
        origin.clone(),
        prior.projection.resources.chunk_size,
        prior.projection.resources.max_allocation_bytes,
        prior.cohort.submitted_at_micros,
    )?;
    expected.code_id = prior.code_id.clone();
    expected.source_build_id = prior.source_build_id.clone();
    expected.projection.plan_id = prior.projection.plan_id.clone();
    for (candidate, old) in expected
        .projection
        .candidates
        .iter_mut()
        .zip(&prior.projection.candidates)
    {
        candidate.checkpoint_key = old.checkpoint_key.clone();
    }
    expected.cohort = FactorCohort::freeze(
        &parent.family,
        &parent.projection.policy,
        parent.cohort.ordered_candidate_ids.clone(),
        parent.cohort.test_declaration_fingerprint.clone(),
        parent.cohort.cutoff_fingerprint.clone(),
        parent.cohort.generation,
        parent.cohort.sequence,
        prior.cohort.submitted_at_micros,
        prior.projection.plan_id.clone(),
        prior.projection.plan_id.clone(),
    )
    .map_err(|e| invalid(format!("resource parent cohort: {e:?}")))?;
    if hash(&expected)? != hash(prior)? {
        return Err(invalid(
            "resource successor differs from its authenticated parent",
        ));
    }
    let operators = OperatorRegistry::platform();
    for candidate in &prior.projection.candidates {
        if factor_warehouse::checkpoint_phase_one_identity(store, &candidate.checkpoint_key)?
            .is_some()
        {
            let completed = factor_warehouse::reopen_checkpoint_phase_one(
                store,
                &candidate.checkpoint_key,
                &operators,
                prior.projection.resources.max_allocation_bytes,
            )?;
            if completed.definition_id != candidate.definition_id
                || completed.candidate.id != candidate.candidate_id
                || completed.release.release.id != candidate.release_id
                || completed
                    .owner
                    .shared_strict_binding()
                    .test_declaration_fingerprint
                    != declaration
            {
                return Err(invalid("repair completion differs from its frozen request"));
            }
        } else if let Some((id, _, _)) =
            factor_warehouse::checkpoint_phase_one_failure(store, &candidate.checkpoint_key)?
            && id != candidate.candidate_id
        {
            return Err(invalid(
                "repair pending candidate differs from its frozen request",
            ));
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the retained genuine failed cohort via ALFARS_TEST_ONBOARDING_CONFIG"]
fn factor_library_onboarding_resource_revision_frozen_identity() {
    let path = std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_ONBOARDING_CONFIG").unwrap());
    let (config, _) = factor_research::load_factor_warehouse_config(&path)
        .unwrap()
        .unwrap();
    let plan: OnboardingPlan =
        serde_json::from_slice(&std::fs::read(path.with_file_name("plan.json")).unwrap()).unwrap();
    let store = FactorWarehouseStore::open(&config).unwrap();
    let prior = load_plan(&store, &plan.plan_id).unwrap();
    verify_resource_revision_failure(&store, &prior).unwrap();
    assert!(
        onboarding_publication_id(&store, &prior.cohort.id)
            .unwrap()
            .is_none()
    );
    let head = store
        .checkpoint(&key("active-family", prior.family.id.as_str()).unwrap())
        .unwrap()
        .unwrap();
    let origin = ResourceRevision {
        plan_id: plan.plan_id.clone(),
        active_head_fingerprint: head.deterministic_fingerprint.clone(),
    };
    let next = revised_plan(
        &prior,
        origin.clone(),
        16,
        16 << 30,
        prior.cohort.submitted_at_micros + 1,
    )
    .unwrap();
    assert_eq!(
        next.cohort.test_declaration_fingerprint,
        factor_research::strict_test_declaration(&next.request).expect("test declaration") // policy: allow-expect
    );
    assert_ne!(
        next.cohort.test_declaration_fingerprint,
        prior.cohort.test_declaration_fingerprint
    );
    verify_resource_retry(
        &prior,
        &next,
        Some(&origin.active_head_fingerprint),
        16,
        16 << 30,
    )
    .unwrap();
    assert!(verify_resource_retry(&prior, &next, None, 16, 16 << 30).is_err());
    assert!(
        verify_resource_retry(
            &prior,
            &next,
            Some(&origin.active_head_fingerprint),
            8,
            16 << 30
        )
        .is_err()
    );
    let grandchild = revised_plan(
        &next,
        ResourceRevision {
            plan_id: next.projection.plan_id.clone(),
            active_head_fingerprint: hash(&next).unwrap(),
        },
        16,
        24 << 30,
        next.cohort.submitted_at_micros + 1,
    )
    .unwrap();
    assert!(
        verify_resource_retry(
            &prior,
            &grandchild,
            Some(&origin.active_head_fingerprint),
            16,
            24 << 30
        )
        .is_err()
    );
    let retry = revised_plan(
        &prior,
        origin,
        16,
        16 << 30,
        next.cohort.submitted_at_micros + 1,
    )
    .unwrap();
    assert_eq!(
        next.projection.plan_id, retry.projection.plan_id,
        "crash recovery finds the same immutable plan key"
    );
    // Normalize only the expressly permitted transport changes; everything
    // economic, including private request/declarations, must remain byte exact.
    let mut normalized = next;
    normalized.resource_revision = None;
    normalized.code_id = prior.code_id.clone();
    normalized.source_build_id = prior.source_build_id.clone();
    normalized.request.max_task_allocation_bytes = prior.request.max_task_allocation_bytes;
    normalized.projection.resources = prior.projection.resources.clone();
    normalized.projection.plan_id = plan.plan_id.clone();
    for (new, old) in normalized
        .projection
        .candidates
        .iter_mut()
        .zip(&prior.projection.candidates)
    {
        assert_ne!(new.checkpoint_key, old.checkpoint_key);
        new.checkpoint_key = old.checkpoint_key.clone();
    }
    normalized.cohort = prior.cohort.clone();
    assert_eq!(
        serde_json::to_vec(&normalized).unwrap(),
        serde_json::to_vec(&prior).unwrap()
    );
    assert_eq!(frozen_plan_id(&normalized).unwrap(), plan.plan_id);
}

fn save_progress(
    store: &FactorWarehouseStore,
    id: &str,
    progress: &Progress,
    context: &ArtifactWriteContext,
) -> Result<(), LabError> {
    let checkpoint = key("progress", id)?;
    let prior = store
        .checkpoint(&checkpoint)
        .map_err(AlfarsLab::research_persistence_error)?;
    save_state(
        store,
        &checkpoint,
        prior.as_ref().map(|p| p.deterministic_fingerprint.as_str()),
        progress,
        context,
    )
}

fn save_state<T: Serialize>(
    store: &FactorWarehouseStore,
    checkpoint: &WarehouseForeignId,
    previous: Option<&str>,
    value: &T,
    context: &ArtifactWriteContext,
) -> Result<(), LabError> {
    let bytes = serde_json::to_vec(value).map_err(|e| invalid(e.to_string()))?;
    if bytes.len() > store.config().max_batch_metadata_bytes {
        return Err(LabError::ResourceLimit {
            detail: "onboarding declaration exceeds warehouse metadata limit".into(),
        });
    }
    let state = store
        .put_artifact(
            &alfars_warehouse::BytesArtifactEncoder {
                kind: "factor-onboarding-plan",
                semantic_version: "factor-onboarding-plan-1",
                source_fingerprint: checkpoint.as_str(),
                bytes: &bytes,
            },
            context,
        )
        .map_err(AlfarsLab::research_persistence_error)?;
    store
        .save_checkpoint(checkpoint, previous, &state, &[])
        .map_err(AlfarsLab::research_persistence_error)?;
    Ok(())
}

fn read_state<T: for<'de> Deserialize<'de> + Serialize>(
    store: &FactorWarehouseStore,
    checkpoint: &WarehouseForeignId,
) -> Result<Option<T>, LabError> {
    let Some(head) = store
        .checkpoint(checkpoint)
        .map_err(AlfarsLab::research_persistence_error)?
    else {
        return Ok(None);
    };
    if head.state.artifact_kind != "factor-onboarding-plan"
        || head.state.semantic_version != "factor-onboarding-plan-1"
        || head.state.source_fingerprint != checkpoint.as_str()
        || !head.artifacts.is_empty()
    {
        return Err(invalid("declaration checkpoint owner mismatch"));
    }
    if head.state.total_uncompressed_bytes > store.config().max_batch_metadata_bytes as u64 {
        return Err(invalid("declaration exceeds metadata limit"));
    }
    let mut reader = store
        .open_checkpoint_artifact(&head, &head.state.id)
        .map_err(AlfarsLab::research_persistence_error)?;
    let mut bytes = Vec::new();
    reader
        .read_to_end(&mut bytes)
        .map_err(|e| invalid(e.to_string()))?;
    let value: T = serde_json::from_slice(&bytes).map_err(|e| invalid(e.to_string()))?;
    if serde_json::to_vec(&value).map_err(|e| invalid(e.to_string()))? != bytes {
        return Err(invalid("noncanonical declaration"));
    }
    Ok(Some(value))
}

fn civil(year: i32, month: u8, day: u8) -> Result<Date, LabError> {
    Date::from_civil(year, month, day).ok_or_else(|| {
        invalid(format!(
            "invalid calendar boundary {year:04}-{month:02}-{day:02}"
        ))
    })
}
fn range(start: Date, end: Date) -> Result<DateRange, LabError> {
    DateRange::new(start, end).ok_or_else(|| invalid("insufficient chronological coverage"))
}
fn fold_range(start: Date, end: Date) -> FactorDateRange {
    FactorDateRange {
        start: TradingDate::from_days(start.days() as u64),
        end: TradingDate::from_days(end.days() as u64),
    }
}

fn fmt_date(d: Date) -> String {
    chrono::NaiveDate::try_from(d)
        .map_or_else(|_| format!("day({})", d.days()), |nd| nd.to_string())
}

fn onboarding_folds(
    dates: &[Date],
    admission_start: Date,
    last_validation_year: i32,
) -> Result<Vec<ChronologicalFold>, LabError> {
    let first_validation_year = chrono::NaiveDate::try_from(admission_start)
        .map_err(|e| invalid(format!("invalid admission_start {admission_start:?}: {e}")))?
        .year()
        + 5;
    if first_validation_year > last_validation_year {
        return Err(invalid(format!(
            "effective start {admission_start:?} cannot supply five training calendar years and validation through {last_validation_year}"
        )));
    }
    let trading_range = |start: Date, end: Date| -> Result<FactorDateRange, LabError> {
        let first = *dates
            .iter()
            .find(|d| **d >= start && **d <= end)
            .ok_or_else(|| invalid("chronological fold has no trading observations"))?;
        let last = *dates
            .iter()
            .rfind(|d| **d >= start && **d <= end)
            .ok_or_else(|| invalid("chronological fold has no trading observations"))?;
        Ok(fold_range(first, last))
    };
    (first_validation_year..=last_validation_year)
        .map(|year| {
            Ok(ChronologicalFold {
                train: trading_range(admission_start, civil(year - 1, 12, 31)?)?,
                validation: trading_range(civil(year, 1, 1)?, civil(year, 12, 31)?)?,
            })
        })
        .collect()
}

pub(crate) fn guard_onboarding_family(
    lab: &AlfarsLab,
    family_id: &alfars_warehouse::HypothesisFamilyId,
) -> Result<alfars_warehouse::WarehouseCheckpointLease, LabError> {
    lab.guard_onboarding_family_inner(family_id)
}

pub(crate) fn onboarding_publication(
    lab: &AlfarsLab,
    frozen: &FrozenOnboarding,
) -> Result<Option<factor_research::FactorBatchReport>, LabError> {
    lab.onboarding_publication(frozen)
}

pub(super) fn factor_onboarding_status_impl(
    lab: &AlfarsLab,
    plan_id: &str,
) -> Result<OnboardingStatus, LabError> {
    lab.factor_onboarding_status_inner(plan_id)
}

pub(super) fn revise_factor_onboarding_resources_impl(
    lab: &mut AlfarsLab,
    plan_id: &str,
    chunk_size: usize,
    max_allocation_bytes: u64,
) -> Result<OnboardingPlan, LabError> {
    lab.revise_factor_onboarding_resources_inner(plan_id, chunk_size, max_allocation_bytes)
}

pub(super) fn repair_factor_onboarding_declaration_impl(
    lab: &mut AlfarsLab,
    plan_id: &str,
) -> Result<OnboardingPlan, LabError> {
    lab.repair_factor_onboarding_declaration_inner(plan_id)
}

pub(super) fn repair_onboarding_execution_impl(
    lab: &mut AlfarsLab,
    plan_id: &str,
) -> Result<OnboardingPlan, LabError> {
    lab.repair_onboarding_execution_inner(plan_id)
}

pub(super) fn onboard_factors_impl(
    lab: &mut AlfarsLab,
    plan_id: &str,
) -> Result<OnboardingStatus, LabError> {
    lab.onboard_factors_inner(plan_id)
}

pub(super) fn plan_factor_onboarding_with_policy_impl(
    lab: &mut AlfarsLab,
    ids: Option<Vec<String>>,
    chunk_size: usize,
    max_allocation_bytes: u64,
    evaluation: OnboardingEvaluation,
    share_exchange_catalog: Option<String>,
) -> Result<OnboardingPlan, LabError> {
    lab.plan_factor_onboarding_with_policy_inner(
        ids,
        chunk_size,
        max_allocation_bytes,
        evaluation,
        share_exchange_catalog,
    )
}

trait OnboardingInternalExt {
    fn guard_onboarding_family_inner(
        &self,
        family_id: &alfars_warehouse::HypothesisFamilyId,
    ) -> Result<alfars_warehouse::WarehouseCheckpointLease, LabError>;
    fn onboarding_publication(
        &self,
        frozen: &FrozenOnboarding,
    ) -> Result<Option<factor_research::FactorBatchReport>, LabError>;
    fn factor_onboarding_status_inner(&self, plan_id: &str) -> Result<OnboardingStatus, LabError>;
    fn revise_factor_onboarding_resources_inner(
        &mut self,
        plan_id: &str,
        chunk_size: usize,
        max_allocation_bytes: u64,
    ) -> Result<OnboardingPlan, LabError>;
    fn resource_revision_inputs(
        &mut self,
        plan: &FrozenOnboarding,
    ) -> Result<alfars_data::legacy::research::factor_inputs::DailyFactorInputs, LabError>;
    fn repair_factor_onboarding_declaration_inner(
        &mut self,
        plan_id: &str,
    ) -> Result<OnboardingPlan, LabError>;
    fn repair_onboarding_execution_inner(
        &mut self,
        plan_id: &str,
    ) -> Result<OnboardingPlan, LabError>;
    fn repair_onboarding_plan(
        &mut self,
        plan_id: &str,
        kind: PlanRepair,
    ) -> Result<OnboardingPlan, LabError>;
    fn onboard_factors_inner(&mut self, plan_id: &str) -> Result<OnboardingStatus, LabError>;
    fn advance_onboarding(
        &mut self,
        store: &FactorWarehouseStore,
        frozen: &FrozenOnboarding,
        progress: &mut Progress,
        context: &ArtifactWriteContext,
    ) -> Result<(), LabError>;
    fn verify_onboarding_share_exchange(
        &self,
        frozen: &FrozenOnboarding,
        research: alfars_core::time::ResearchCtx,
    ) -> Result<(), LabError>;
    fn plan_factor_onboarding_with_policy_inner(
        &mut self,
        ids: Option<Vec<String>>,
        chunk_size: usize,
        max_allocation_bytes: u64,
        evaluation: OnboardingEvaluation,
        share_exchange_catalog: Option<String>,
    ) -> Result<OnboardingPlan, LabError>;
}

impl OnboardingInternalExt for AlfarsLab {
    /// Outcome-bearing legacy APIs share the same family lease as onboarding.
    fn guard_onboarding_family_inner(
        &self,
        family_id: &alfars_warehouse::HypothesisFamilyId,
    ) -> Result<alfars_warehouse::WarehouseCheckpointLease, LabError> {
        let store = warehouse_state(self)
            .and_then(|s| s.factor_warehouse.as_ref())
            .ok_or_else(|| invalid("warehouse is not configured"))?;
        let active_key = key("active-family", family_id.as_str())?;
        let lease = store
            .checkpoint_lease(&active_key)
            .map_err(Self::research_persistence_error)?;
        if let Some(active) = read_state::<String>(store, &active_key)? {
            let frozen = load_plan(store, &active)?;
            if self.onboarding_publication(&frozen)?.is_none() {
                return Err(invalid(format!(
                    "family has an unfinished frozen onboarding plan {active}"
                )));
            }
        }
        Ok(lease)
    }

    fn onboarding_publication(
        &self,
        frozen: &FrozenOnboarding,
    ) -> Result<Option<factor_research::FactorBatchReport>, LabError> {
        let store = warehouse_state(self)
            .and_then(|s| s.factor_warehouse.as_ref())
            .ok_or_else(|| invalid("warehouse is not configured"))?;
        onboarding_publication_id(store, &frozen.cohort.id)?
            .map(|batch| {
                let empty_registry = empty_factor_registry();
                let registry = factor_registry_ref(self).unwrap_or(&empty_registry);
                factor_warehouse::reconstruct_factor_batch_report(store, registry, &batch)
            })
            .transpose()
    }

    fn factor_onboarding_status_inner(&self, plan_id: &str) -> Result<OnboardingStatus, LabError> {
        let store = warehouse_state(self)
            .and_then(|s| s.factor_warehouse.as_ref())
            .ok_or_else(|| invalid("warehouse is not configured"))?;
        let frozen = load_plan(store, plan_id)?;
        let mut progress = progress(store, plan_id)?;
        if progress.status == OnboardingState::Running {
            match store.checkpoint_lease(&key("active-family", frozen.family.id.as_str())?) {
                Ok(_free_lease) => progress.status = OnboardingState::Paused,
                Err(alfars_persistence::PersistenceError::WriterBusy) => {}
                Err(error) => return Err(Self::research_persistence_error(error)),
            }
        }
        let retained = warehouse_state(self)
            .and_then(|s| s.onboarding_inputs.as_ref())
            .map_or(0, |(_, inputs)| inputs.retained_allocation_bytes);
        let remaining = frozen
            .projection
            .resources
            .max_allocation_bytes
            .saturating_sub(retained);
        let (completed, mut failures) = inspect_completions(store, &frozen, remaining);
        failures.extend(progress.failures.clone());
        let published = self.onboarding_publication(&frozen)?;
        let complete = published.is_some();
        if !complete
            && let Some(active) =
                read_state::<String>(store, &key("active-family", frozen.family.id.as_str())?)?
            && active != plan_id
        {
            failures.push(OnboardingFailure {
                candidate_id: None,
                stage: "superseded_plan".into(),
                cause: format!("plan was superseded; use active plan {active}"),
            });
        }
        let total = frozen.projection.candidates.len();
        if complete && completed != total {
            return Err(invalid("published cohort has incomplete checkpoints"));
        }
        Ok(OnboardingStatus {
            format_version: 1,
            plan_id: plan_id.into(),
            status: if complete {
                OnboardingState::Complete
            } else if !failures.is_empty() {
                OnboardingState::Paused
            } else {
                progress.status
            },
            total_candidates: total,
            completed_candidates: completed,
            remaining_candidates: total - completed,
            current_candidate: if complete {
                None
            } else {
                progress.current_candidate
            },
            failures: if complete { vec![] } else { failures },
            warehouse_batch_id: published.as_ref().map(|p| p.warehouse_batch_id.clone()),
            dispositions: published.map_or_else(Vec::new, |p| p.entries),
        })
    }

    /// Replace only an unpublished, zero-completion packaging failure's grant.
    fn revise_factor_onboarding_resources_inner(
        &mut self,
        plan_id: &str,
        chunk_size: usize,
        max_allocation_bytes: u64,
    ) -> Result<OnboardingPlan, LabError> {
        let store = warehouse_state(self)
            .and_then(|s| s.factor_warehouse.clone())
            .ok_or_else(|| invalid("warehouse is not configured"))?;
        let prior = load_plan(&store, plan_id)?;
        let active_key = key("active-family", prior.family.id.as_str())?;
        let _lease = store
            .checkpoint_lease(&active_key)
            .map_err(Self::research_persistence_error)?;
        let head = store
            .checkpoint(&active_key)
            .map_err(Self::research_persistence_error)?
            .ok_or_else(|| invalid("active family is absent"))?;
        let active = read_state::<String>(&store, &active_key)?
            .ok_or_else(|| invalid("active plan is absent"))?;
        if self.onboarding_publication(&prior)?.is_some() {
            return Err(invalid(
                "resource revision cannot replace published evidence",
            ));
        }
        verify_resource_revision_failure(&store, &prior)?;
        if self.factor_catalog(None)?.library_version != prior.projection.library_version
            || warehouse_state(self)
                .and_then(|s| s.factor_research_profile.as_ref())
                .is_none_or(|p| p.deterministic_fingerprint != prior.profile_fingerprint)
        {
            return Err(invalid(
                "library or research profile differs from the frozen plan",
            ));
        }
        let research = self
            .research_ctx()
            .ok_or_else(|| invalid("research context is absent"))?;
        let cutoff = crate::legacy::local_mine_legacy::mine_phase::simple_hash(&format!(
            "{:?}|{}",
            research.cutoff(),
            research.generation()
        ))
        .to_string();
        if cutoff != prior.cohort.cutoff_fingerprint
            || research.generation() as u64 != prior.cohort.generation
        {
            return Err(invalid("research cutoff or generation changed"));
        }
        self.verify_onboarding_share_exchange(&prior, research)?;
        if active != plan_id {
            let existing = load_plan(&store, &active)?;
            verify_resource_retry(
                &prior,
                &existing,
                head.previous_fingerprint.as_deref(),
                chunk_size,
                max_allocation_bytes,
            )?;
            let inputs = self.resource_revision_inputs(&existing)?;
            warehouse_state_mut(self).onboarding_inputs =
                Some((active, std::sync::Arc::new(inputs)));
            return Ok(existing.projection);
        }
        let at = self.clock_now().micros();
        let mut next = revised_plan(
            &prior,
            ResourceRevision {
                plan_id: plan_id.into(),
                active_head_fingerprint: head.deterministic_fingerprint.clone(),
            },
            chunk_size,
            max_allocation_bytes,
            at,
        )?;
        let plan_key = key("plan", &next.projection.plan_id)?;
        // A crash after the immutable write but before CAS leaves this orphan.
        // Retain its original timestamp and verify every other declaration.
        if store
            .checkpoint(&plan_key)
            .map_err(Self::research_persistence_error)?
            .is_some()
        {
            let existing = load_plan(&store, &next.projection.plan_id)?;
            let revision = next
                .resource_revision
                .clone()
                .ok_or_else(|| invalid("revised plan missing resource_revision"))?;
            let expected = revised_plan(
                &prior,
                revision,
                chunk_size,
                max_allocation_bytes,
                existing.cohort.submitted_at_micros,
            )?;
            if hash(&expected)? != hash(&existing)? {
                return Err(invalid(
                    "orphan replacement differs from requested transition",
                ));
            }
            next = existing;
        }
        let inputs = self.resource_revision_inputs(&next)?;
        let context = ArtifactWriteContext {
            attempted_at_micros: at,
            code_git_hash: next.code_id.clone(),
        };
        if store
            .checkpoint(&plan_key)
            .map_err(Self::research_persistence_error)?
            .is_none()
        {
            save_state(&store, &plan_key, None, &next, &context)?;
        }
        save_state(
            &store,
            &active_key,
            Some(&head.deterministic_fingerprint),
            &next.projection.plan_id,
            &context,
        )?;
        warehouse_state_mut(self).onboarding_inputs =
            Some((next.projection.plan_id.clone(), std::sync::Arc::new(inputs)));
        Ok(next.projection)
    }

    fn resource_revision_inputs(
        &mut self,
        plan: &FrozenOnboarding,
    ) -> Result<alfars_data::legacy::research::factor_inputs::DailyFactorInputs, LabError> {
        if let Some(s) = self
            .legacy_slots_mut()
            .get_mut::<factor_warehouse::LegacyWarehouseState>()
        {
            s.onboarding_inputs = None;
        }
        let research = self
            .research_ctx()
            .ok_or_else(|| invalid("research context is absent"))?;
        let (as_of, visibility) = scheduler::research_panel_query(research)?;
        let inputs = self
            .data_env_mut()
            .ok_or_else(|| invalid("Data environment is absent"))?
            .env
            .materialize_daily_factor_inputs(
                &plan.coverage,
                &plan.required_fields,
                plan.request.window,
                as_of,
                &visibility,
                plan.projection.resources.max_allocation_bytes,
            )
            .map_err(|e| invalid(format!("Data acquisition: {e:?}")))?;
        if inputs.observation_fingerprint != plan.coverage.content_fingerprint {
            return Err(invalid("prepared Data identity differs"));
        }
        let env = &self
            .data_env_ref()
            .ok_or_else(|| invalid("Data environment is absent"))?
            .env;
        inputs
            .validate_execution_prices(env, plan.projection.execution_window)
            .map_err(|e| invalid(format!("strict price readiness: {e:?}")))?;
        Ok(inputs)
    }

    /// Recover only the known unpublished CR-131 declaration mismatch.
    fn repair_factor_onboarding_declaration_inner(
        &mut self,
        plan_id: &str,
    ) -> Result<OnboardingPlan, LabError> {
        self.repair_onboarding_plan(plan_id, PlanRepair::Declaration)
    }

    /// Rerun an unpublished failed cohort on a new build, preserving its economics.
    fn repair_onboarding_execution_inner(
        &mut self,
        plan_id: &str,
    ) -> Result<OnboardingPlan, LabError> {
        self.repair_onboarding_plan(plan_id, PlanRepair::Execution)
    }

    fn repair_onboarding_plan(
        &mut self,
        plan_id: &str,
        kind: PlanRepair,
    ) -> Result<OnboardingPlan, LabError> {
        let store = warehouse_state(self)
            .and_then(|s| s.factor_warehouse.clone())
            .ok_or_else(|| invalid("warehouse is not configured"))?;
        let prior = load_plan(&store, plan_id)?;
        let active_key = key("active-family", prior.family.id.as_str())?;
        let _lease = store
            .checkpoint_lease(&active_key)
            .map_err(Self::research_persistence_error)?;
        let head = store
            .checkpoint(&active_key)
            .map_err(Self::research_persistence_error)?
            .ok_or_else(|| invalid("active family is absent"))?;
        let active = read_state::<String>(&store, &active_key)?
            .ok_or_else(|| invalid("active plan is absent"))?;
        if self.factor_catalog(None)?.library_version != prior.projection.library_version
            || warehouse_state(self)
                .and_then(|s| s.factor_research_profile.as_ref())
                .is_none_or(|p| p.deterministic_fingerprint != prior.profile_fingerprint)
        {
            return Err(invalid(
                "library or research profile differs from the frozen plan",
            ));
        }
        let research = self
            .research_ctx()
            .ok_or_else(|| invalid("research context is absent"))?;
        let cutoff = crate::legacy::local_mine_legacy::mine_phase::simple_hash(&format!(
            "{:?}|{}",
            research.cutoff(),
            research.generation()
        ))
        .to_string();
        if cutoff != prior.cohort.cutoff_fingerprint
            || research.generation() as u64 != prior.cohort.generation
        {
            return Err(invalid("research cutoff or generation changed"));
        }
        self.verify_onboarding_share_exchange(&prior, research)?;
        // Owner verification must not overlap a previously retained input panel.
        if let Some(s) = self
            .legacy_slots_mut()
            .get_mut::<factor_warehouse::LegacyWarehouseState>()
        {
            s.onboarding_inputs = None;
        }
        let at = self.clock_now().micros();
        let mut next = if active == plan_id {
            kind.verify(&store, &prior, &head)?;
            kind.derive(
                &prior,
                DeclarationRepair {
                    plan_id: plan_id.into(),
                    active_head: head.clone(),
                },
                at,
            )?
        } else {
            let existing = load_plan(&store, &active)?;
            if matches!(kind, PlanRepair::Execution)
                && onboarding_publication_id(&store, &existing.cohort.id)?.is_some()
            {
                return Err(invalid("published execution repair cannot be retried"));
            }
            let origin = kind
                .origin(&existing)
                .ok_or_else(|| invalid("active plan is not the immediate requested repair"))?;
            if origin.plan_id != plan_id
                || head.previous_fingerprint.as_deref()
                    != Some(origin.active_head.deterministic_fingerprint.as_str())
            {
                return Err(invalid("plan repair retry is not the immediate transition"));
            }
            kind.verify(&store, &prior, &origin.active_head)?;
            let expected =
                kind.derive(&prior, origin.clone(), existing.cohort.submitted_at_micros)?;
            if hash(&expected)? != hash(&existing)? {
                return Err(invalid("plan repair retry differs from active replacement"));
            }
            existing
        };
        let plan_key = key("plan", &next.projection.plan_id)?;
        if let Some(existing) = read_state::<FrozenOnboarding>(&store, &plan_key)? {
            let origin = kind
                .origin(&next)
                .cloned()
                .ok_or_else(|| invalid("repaired plan missing origin"))?;
            let expected = kind.derive(&prior, origin, existing.cohort.submitted_at_micros)?;
            if hash(&expected)? != hash(&existing)? {
                return Err(invalid(
                    "orphan plan repair differs from requested transition",
                ));
            }
            next = existing;
        }
        let inputs = self.resource_revision_inputs(&next)?;
        if active == plan_id {
            let context = ArtifactWriteContext {
                attempted_at_micros: at,
                code_git_hash: next.code_id.clone(),
            };
            if store
                .checkpoint(&plan_key)
                .map_err(Self::research_persistence_error)?
                .is_none()
            {
                save_state(&store, &plan_key, None, &next, &context)?;
            }
            save_state(
                &store,
                &active_key,
                Some(&head.deterministic_fingerprint),
                &next.projection.plan_id,
                &context,
            )?;
        }
        warehouse_state_mut(self).onboarding_inputs =
            Some((next.projection.plan_id.clone(), std::sync::Arc::new(inputs)));
        Ok(next.projection)
    }

    /// One call advances a bounded chunk; all calls retain one frozen cohort.
    fn onboard_factors_inner(&mut self, plan_id: &str) -> Result<OnboardingStatus, LabError> {
        let store = warehouse_state(self)
            .and_then(|s| s.factor_warehouse.clone())
            .ok_or_else(|| invalid("warehouse is not configured"))?;
        let frozen = load_plan(&store, plan_id)?;
        let active_key = key("active-family", frozen.family.id.as_str())?;
        let _lease = store
            .checkpoint_lease(&active_key)
            .map_err(Self::research_persistence_error)?;
        // A commit may have succeeded before its acknowledgement was lost.
        if self.onboarding_publication(&frozen)?.is_some() {
            return self.factor_onboarding_status_inner(plan_id);
        }
        if read_state::<String>(&store, &active_key)?.as_deref() != Some(plan_id) {
            return Err(invalid("plan is not the active frozen family"));
        }
        let context = ArtifactWriteContext {
            attempted_at_micros: self.clock_now().micros(),
            code_git_hash: frozen.code_id.clone(),
        };
        let mut progress = progress(&store, plan_id)?;
        progress.status = OnboardingState::Running;
        progress.failures.clear();
        save_progress(&store, plan_id, &progress, &context)?;
        if let Err(error) = self.advance_onboarding(&store, &frozen, &mut progress, &context) {
            if let Some(s) = self
                .legacy_slots_mut()
                .get_mut::<factor_warehouse::LegacyWarehouseState>()
            {
                s.onboarding_inputs = None;
            }
            progress.status = OnboardingState::Paused;
            progress.failures.push(OnboardingFailure {
                candidate_id: progress.current_candidate.clone(),
                stage: if progress.current_candidate.is_some() {
                    "phase_one"
                } else {
                    "validation_or_publication"
                }
                .into(),
                cause: format!("{error:?}"),
            });
            save_progress(&store, plan_id, &progress, &context)?;
        }
        self.factor_onboarding_status_inner(plan_id)
    }

    fn advance_onboarding(
        &mut self,
        store: &FactorWarehouseStore,
        frozen: &FrozenOnboarding,
        progress: &mut Progress,
        context: &ArtifactWriteContext,
    ) -> Result<(), LabError> {
        let plan = &frozen.projection;
        verify_source_build(&frozen.source_build_id)?;
        if self.factor_catalog(None)?.library_version != plan.library_version
            || alfars_core::provenance::git_hash() != frozen.code_id
            || warehouse_state(self)
                .and_then(|s| s.factor_research_profile.as_ref())
                .is_none_or(|p| p.deterministic_fingerprint != frozen.profile_fingerprint)
        {
            return Err(invalid(
                "library, code or research profile differs from the frozen plan",
            ));
        }
        let research = self
            .research_ctx()
            .ok_or_else(|| invalid("research context is absent"))?;
        let cutoff = crate::legacy::local_mine_legacy::mine_phase::simple_hash(&format!(
            "{:?}|{}",
            research.cutoff(),
            research.generation()
        ))
        .to_string();
        if cutoff != frozen.cohort.cutoff_fingerprint
            || research.generation() as u64 != frozen.cohort.generation
        {
            return Err(invalid("research cutoff or generation changed"));
        }
        self.verify_onboarding_share_exchange(frozen, research)?;
        if warehouse_state(self)
            .and_then(|s| s.onboarding_inputs.as_ref())
            .is_none_or(|(id, _)| id != &plan.plan_id)
        {
            if let Some(s) = self
                .legacy_slots_mut()
                .get_mut::<factor_warehouse::LegacyWarehouseState>()
            {
                s.onboarding_inputs = None;
            }
            let (as_of, visibility) = scheduler::research_panel_query(research)?;
            let inputs = self
                .data_env_mut()
                .ok_or_else(|| invalid("Data environment is absent"))?
                .env
                .materialize_daily_factor_inputs(
                    &frozen.coverage,
                    &frozen.required_fields,
                    frozen.request.window,
                    as_of,
                    &visibility,
                    plan.resources.max_allocation_bytes,
                )
                .map_err(|e| invalid(format!("Data acquisition: {e:?}")))?;
            warehouse_state_mut(self).onboarding_inputs =
                Some((plan.plan_id.clone(), std::sync::Arc::new(inputs)));
        }
        let inputs = warehouse_state(self)
            .and_then(|s| s.onboarding_inputs.as_ref())
            .ok_or_else(|| invalid("onboarding inputs were not prepared"))?
            .1
            .clone();
        if inputs.observation_fingerprint != frozen.coverage.content_fingerprint {
            return Err(invalid("prepared Data identity differs"));
        }
        let remaining = plan
            .resources
            .max_allocation_bytes
            .checked_sub(inputs.retained_allocation_bytes)
            .ok_or_else(|| invalid("retained Data exceeds the frozen grant"))?;
        self.set_data_range(frozen.request.window)?;
        let operators = OperatorRegistry::platform();
        let mut executed = 0;
        for (candidate, expected) in frozen.request.candidates.iter().zip(&plan.candidates) {
            let reservation = self.reserve_factor_candidate(candidate)?;
            if reservation.candidate_id != expected.candidate_id
                || reservation.release_id != expected.release_id
            {
                return Err(invalid("reserved candidate differs from frozen roster"));
            }
            if let Some((definition_id, completed, declaration)) =
                factor_warehouse::checkpoint_phase_one_completion(
                    store,
                    &expected.checkpoint_key,
                    &operators,
                    remaining,
                )?
            {
                if definition_id != expected.definition_id
                    || completed.id != expected.candidate_id
                    || completed.release_id != expected.release_id
                    || declaration != frozen.cohort.test_declaration_fingerprint
                {
                    return Err(invalid(
                        "completed checkpoint differs from frozen candidate",
                    ));
                }
                continue;
            }
            if executed == plan.resources.chunk_size {
                break;
            }
            progress.current_candidate = Some(expected.candidate_id.clone());
            save_progress(store, &plan.plan_id, progress, context)?;
            let presentation = alfars_expr::legacy::factor_warehouse::FactorCandidate::derive(
                reservation.release_id.clone(),
                candidate.name.clone(),
                candidate.tags.clone(),
            )
            .map_err(|e| invalid(format!("candidate: {e:?}")))?;
            factor_warehouse::checkpoint_phase_one_progress(
                store,
                &expected.checkpoint_key,
                &expected.definition_id,
                &presentation,
                None,
                context,
            )?;
            {
                let provider: std::sync::Arc<dyn OnboardingPanelProvider> =
                    std::sync::Arc::new(LegacyOnboardingPanelProvider(inputs.clone()));
                let data_env = self
                    .data_env_mut()
                    .ok_or_else(|| invalid("Data environment is absent"))?;
                data_env.set_onboarding_inputs(Some(provider));
                data_env.onboarding_execution_window = Some(plan.execution_window);
            }
            let result = factor_research::run_phase_one_candidate(
                self,
                &frozen.request,
                candidate,
                &reservation,
                context,
                false,
                &operators,
            );
            if let Some(data_env) = self.data_env_mut() {
                data_env.set_onboarding_inputs(None);
                data_env.onboarding_execution_window = None;
            }
            let product = match result {
                Ok(product) => product,
                Err(error) => {
                    factor_warehouse::checkpoint_phase_one_progress(
                        store,
                        &expected.checkpoint_key,
                        &expected.definition_id,
                        &presentation,
                        Some(format!("{error:?}")),
                        context,
                    )?;
                    return Err(error);
                }
            };
            match product {
                factor_research::PhaseOneOutcome::Complete(product) => {
                    factor_warehouse::checkpoint_phase_one(
                        store,
                        &expected.checkpoint_key,
                        &expected.definition_id,
                        &product.candidate,
                        &product.phase_one,
                        context,
                    )?;
                }
                factor_research::PhaseOneOutcome::FormationIncomplete { candidate, owner } => {
                    factor_warehouse::checkpoint_incomplete_phase_one(
                        store,
                        &expected.checkpoint_key,
                        &expected.definition_id,
                        &candidate,
                        &owner,
                        context,
                    )?;
                }
            }
            executed += 1;
        }
        progress.current_candidate = None;
        save_progress(store, &plan.plan_id, progress, context)?;
        self.verify_onboarding_share_exchange(frozen, research)?;
        let completed = plan
            .candidates
            .iter()
            .map(|candidate| {
                factor_warehouse::checkpoint_phase_one_identity(store, &candidate.checkpoint_key)
                    .map(|value| usize::from(value.is_some()))
            })
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .sum::<usize>();
        if completed != plan.candidates.len() {
            return Ok(());
        }
        drop(inputs);
        if let Some(s) = self
            .legacy_slots_mut()
            .get_mut::<factor_warehouse::LegacyWarehouseState>()
        {
            s.onboarding_inputs = None;
        }
        let history =
            alfars_warehouse::legacy::w2_diag::replay_w3_decision_history(store, &frozen.family.id)
                .map_err(factor_warehouse::map_w3_replay_error)?;
        let previous = alfars_warehouse::legacy::w2_diag::replay_w3_family_context(
            store,
            &history,
            &frozen.family.id,
        )
        .map_err(factor_warehouse::map_w3_replay_error)?;
        let (attempts, links, oos) = if let Some(previous) = previous {
            if previous.policy != plan.policy {
                return Err(invalid("committed family policy changed"));
            }
            (
                previous.attempts,
                previous.links,
                previous.out_of_sample_entries,
            )
        } else {
            (vec![], vec![], vec![])
        };
        let keys = plan
            .candidates
            .iter()
            .map(|c| c.checkpoint_key.clone())
            .collect::<Vec<_>>();
        // Retain a conservative profile of the entire frozen owner, including
        // both coverage maps and the request. W2 separately charges its small
        // borrowed family/policy/cohort inputs; this overlap is intentional.
        let key_bytes = factor_warehouse::retained_vec_bytes(&keys)?;
        let caller_bytes = factor_warehouse::retained_owner_bytes(&(frozen, &*progress))?
            .checked_add(factor_warehouse::retained_vec_bytes(&progress.failures)?)
            .and_then(|bytes| bytes.checked_add(key_bytes))
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "onboarding caller allocation bound overflow".into(),
            })?;
        let grants = factor_warehouse::finalization_grants(
            plan.resources.max_allocation_bytes,
            caller_bytes,
            &history,
            &attempts,
            &links,
            &oos,
        )?;
        let owners = factor_warehouse::reopen_checkpoint_cohort(
            store,
            &frozen.family,
            &frozen.cohort,
            &keys,
            &operators,
            grants.checkpoint_bytes,
        )?;
        drop(keys);
        let loader = factor_warehouse::CheckpointCohortLoader {
            store,
            owners: &owners,
            operators: &operators,
            peers: &[],
        };
        let input = W2StreamedCohortResourcePlanInput {
            family: &frozen.family,
            family_alias: &frozen.family_alias,
            policy: &plan.policy,
            cohort: &frozen.cohort,
            ordered_candidates: &owners.candidates,
            prior_attempts: &attempts,
            prior_links: &links,
            prior_out_of_sample_entries: &oos,
            potential_peers: &[],
            reference_window: frozen.request.window,
            inference_declaration: owners.candidates[0].inference_declaration(),
            max_task_allocation_bytes: grants.statistical_bytes,
            code_git_hash: &context.code_git_hash,
        };
        let prepared = factor_warehouse::prepare_streamed_w2_cohort_run(
            &input, &owners, &loader, store, context,
        )?;
        factor_warehouse::publish_checkpoint_cohort(
            prepared,
            owners,
            &frozen.family,
            &frozen.family_alias,
            &plan.policy,
            &frozen.cohort,
            &attempts,
            &links,
            &oos,
            store,
            context,
            factor_registry_mut(self),
            history,
            &frozen.request.actor,
            &frozen.request.reason,
        )?;
        progress.status = OnboardingState::Complete;
        save_progress(store, &plan.plan_id, progress, context)
    }

    fn verify_onboarding_share_exchange(
        &self,
        frozen: &FrozenOnboarding,
        research: alfars_core::time::ResearchCtx,
    ) -> Result<(), LabError> {
        if let Some(expected) = &frozen.request.share_exchange {
            let catalog = frozen
                .projection
                .data_dependencies
                .get("share_exchange_catalog")
                .ok_or_else(|| invalid("frozen share-exchange catalog absent"))?;
            let current = self
                .data_env_ref()
                .ok_or_else(|| invalid("Data environment absent"))?
                .env
                .share_exchange_snapshot(
                    catalog,
                    &scheduler::research_share_exchange_query(research)?.1,
                    16 * 1024 * 1024,
                )
                .map_err(|e| invalid(format!("share-exchange source: {e:?}")))?;
            if current.fingerprint() != expected.fingerprint() {
                return Err(invalid(
                    "share-exchange source differs from frozen snapshot",
                ));
            }
        }
        Ok(())
    }

    fn plan_factor_onboarding_with_policy_inner(
        &mut self,
        ids: Option<Vec<String>>,
        chunk_size: usize,
        max_allocation_bytes: u64,
        evaluation: OnboardingEvaluation,
        share_exchange_catalog: Option<String>,
    ) -> Result<OnboardingPlan, LabError> {
        if chunk_size == 0
            || max_allocation_bytes == 0
            || max_allocation_bytes > 4 * 1024 * 1024 * 1024
        {
            return Err(invalid(
                "chunk_size must be positive and allocation ceiling at most 4 GiB",
            ));
        }
        let store = warehouse_state(self)
            .and_then(|s| s.factor_warehouse.clone())
            .ok_or_else(|| invalid("configure the local factor warehouse first"))?;
        let profile = warehouse_state(self)
            .and_then(|s| s.factor_research_profile.clone())
            .ok_or_else(|| invalid("configure the factor research profile first"))?;
        profile.validate()?;
        if profile.fdr_method != alfars_warehouse::FalseDiscoveryRateMethod::BenjaminiHochberg
            || profile.fdr_alpha != 0.05
            || profile.minimum_effect != 0.02
            || profile.desired_power != 0.8
        {
            return Err(invalid(
                "daily library policy requires BH 5%, positive mean RankIC 0.02, power 0.8",
            ));
        }
        let (holdout, last_validation_year) = evaluation.chronology()?;
        let context = self
            .research_ctx()
            .ok_or_else(|| invalid("set the research cutoff before planning"))?;
        if !context
            .cutoff()
            .admits_research_date(TradingDate::from(holdout.end()))
        {
            return Err(invalid("research cutoff does not admit the evaluation end"));
        }
        let share_exchange = share_exchange_catalog
            .as_ref()
            .map(|catalog| {
                self.data_env_ref()
                    .ok_or_else(|| invalid("Data environment absent"))?
                    .env
                    .share_exchange_snapshot(
                        catalog,
                        &scheduler::research_share_exchange_query(context)?.1,
                        usize::try_from(max_allocation_bytes.min(16 * 1024 * 1024))
                            .map_err(|_| invalid("share-exchange allocation exceeds usize"))?,
                    )
                    .map_err(|e| invalid(format!("share-exchange source: {e:?}")))
            })
            .transpose()?;
        let catalog = self.factor_catalog(None)?;
        let mut selected = BTreeSet::new();
        match ids {
            None => {
                for source in catalog.sources.iter().filter(|source| {
                    // The historical onboarding surface is daily-only; ready
                    // Q1 definitions need the separate 1q FactorRun route.
                    source.readiness == DefinitionReadiness::Ready && source.frequency == "D1"
                }) {
                    selected.extend(source.definition_ids.iter().cloned());
                }
            }
            Some(ids) => {
                for id in ids {
                    if let Some(source) =
                        catalog.sources.iter().find(|source| source.source_id == id)
                    {
                        if source.readiness != DefinitionReadiness::Ready {
                            return Err(invalid(format!("{id}: {:?}", source.blocking_reasons)));
                        }
                        selected.extend(source.definition_ids.iter().cloned());
                    } else {
                        selected.insert(self.factor_definition(&id)?.definition_id);
                    }
                }
            }
        }
        if selected.is_empty() {
            return Err(invalid("no selected definitions"));
        }
        let ready_ids = catalog
            .sources
            .iter()
            .filter(|source| source.readiness == DefinitionReadiness::Ready)
            .flat_map(|source| source.definition_ids.iter())
            .collect::<BTreeSet<_>>();
        if let Some(id) = selected.iter().find(|id| !ready_ids.contains(id)) {
            let reasons = catalog
                .sources
                .iter()
                .filter(|source| source.definition_ids.contains(id))
                .flat_map(|source| source.blocking_reasons.iter())
                .collect::<Vec<_>>();
            return Err(invalid(format!(
                "definition {id} is not ready: {reasons:?}"
            )));
        }
        let definitions = selected
            .iter()
            .map(|id| self.factor_definition(id))
            .collect::<Result<Vec<_>, _>>()?;
        let mut required = BTreeMap::new();
        for definition in &definitions {
            for field in &definition.required_fields {
                required.insert(
                    field.name.trim_start_matches("1d:").to_string(),
                    field.unit.clone(),
                );
            }
        }
        // Strict execution and same-date return labels require these Data inputs
        // even for a definition using only volume or valuation ratios.
        for (field, unit) in [
            ("open", "CNY"),
            ("close", "CNY"),
            ("prev_close", "CNY"),
            ("amount", "CNY"),
            ("volume", "shares"),
            ("vwap", "CNY"),
            ("adj_factor", "1"),
        ] {
            required.insert(field.into(), unit.into());
        }
        let universe = load_universes_from_store(self.checkpoint_store())?
            .get(&profile.universe)
            .cloned()
            .ok_or_else(|| invalid("define the profile's historical CSI 300 universe first"))?;
        let selection = configured_universe_lake_for_lab(self)?
            .resolve_selection(&universe)
            .map_err(|e| invalid(e.to_string()))?;
        if selection.resolved_base() != "000300.SH" || !selection.sorted_excludes().is_empty() {
            return Err(invalid(
                "initial factor library requires historical CSI 300 membership without extra exclusions",
            ));
        }
        let coverage = self
            .data_env_ref()
            .ok_or_else(|| invalid("configured Data environment is absent"))?
            .env
            .daily_factor_coverage(
                &universe,
                &required,
                range(civil(2005, 4, 29)?, holdout.end())?,
                max_allocation_bytes,
            )
            .map_err(|e| invalid(format!("Data coverage: {e:?}")))?;
        let last = coverage
            .days
            .last()
            .ok_or_else(|| invalid("Data calendar contains no requested dates"))?;
        if last.date != holdout.end() {
            return Err(invalid(format!(
                "final evaluation is not fully covered through {}: {:?}",
                fmt_date(holdout.end()),
                last.issues
            )));
        }
        let calculation_index = coverage
            .days
            .iter()
            .position(|day| day.raw_available)
            .ok_or_else(|| invalid("no acquirable calculation history"))?;
        if let Some(gap) = coverage.days[calculation_index..]
            .iter()
            .find(|day| !day.raw_available)
        {
            return Err(invalid(format!(
                "calculation history cannot be acquired on {}: {}; repair the source before freezing",
                fmt_date(gap.date),
                gap.issues.join("; ")
            )));
        }
        // Coverage of a large historical union is not proof for an execution
        // suffix. Test its own union, starting with the immutable holdout: a
        // failure there cannot be repaired by choosing an earlier start.
        let env = &self
            .data_env_ref()
            .ok_or_else(|| invalid("Data environment absent"))?
            .env;
        let mut execution_coverage = env
            .daily_factor_coverage(&universe, &required, holdout, max_allocation_bytes)
            .map_err(|e| invalid(format!("holdout Data coverage: {e:?}")))?;
        let complete = |value: &DailyFactorCoverage| {
            value
                .days
                .iter()
                .all(|day| day.observations_available && day.execution_available)
        };
        if let Some(gap) = execution_coverage
            .days
            .iter()
            .find(|day| !day.observations_available || !day.execution_available)
        {
            return Err(invalid(format!(
                "the fixed final-evaluation window contains unavailable inputs on {}: {}; repair the authoritative Data dependency before freezing a cohort",
                fmt_date(gap.date),
                gap.issues.join("; ")
            )));
        }
        let mut last_execution_gap = None;
        let execution_index = if complete(&coverage) {
            execution_coverage = coverage.clone();
            0
        } else {
            let mut invalid_start = 0;
            let mut valid_start = coverage
                .days
                .iter()
                .position(|day| day.date == holdout.start())
                .ok_or_else(|| invalid("holdout start is off the Data calendar"))?;
            // Suffix validity is monotone: moving the start forward removes
            // dates and union members; it never introduces a state cell.
            while valid_start > invalid_start + 1 {
                let middle = invalid_start + (valid_start - invalid_start) / 2;
                let probe = env
                    .daily_factor_coverage(
                        &universe,
                        &required,
                        range(coverage.days[middle].date, last.date)?,
                        max_allocation_bytes,
                    )
                    .map_err(|e| invalid(format!("execution Data coverage: {e:?}")))?;
                if probe.observation_versions != coverage.observation_versions
                    || probe.calendar_fingerprint != coverage.calendar_fingerprint
                {
                    return Err(invalid("Data changed while resolving the execution window"));
                }
                if complete(&probe) {
                    execution_coverage = probe;
                    valid_start = middle;
                } else {
                    last_execution_gap = probe
                        .days
                        .iter()
                        .rfind(|day| !day.observations_available || !day.execution_available)
                        .cloned();
                    invalid_start = middle;
                }
            }
            valid_start
        };
        let execution_window = range(coverage.days[execution_index].date, last.date)?;
        if execution_index < calculation_index {
            return Err(invalid(
                "strict execution precedes acquirable calculation history",
            ));
        }
        // Keep all earlier observations for recursive and nested calculations.
        // The raw support count excludes the single publication lag, so index
        // first + minimum_observations is the first lag-aware mature row.
        let mut mature_index = execution_index
            .checked_add(1)
            .ok_or_else(|| invalid("initialization index overflow"))?;
        for definition in &definitions {
            let first = definition
                .required_fields
                .iter()
                .map(|field| {
                    coverage
                        .fields
                        .get(field.name.trim_start_matches("1d:"))
                        .and_then(|field| field.first_observation)
                        .ok_or_else(|| invalid(format!("{} has no real observations", field.name)))
                })
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .max()
                .ok_or_else(|| invalid("definition has no observed input"))?;
            let first_index = coverage
                .days
                .iter()
                .position(|day| day.date == first)
                .ok_or_else(|| invalid("field start is off the Data calendar"))?;
            let support = usize::try_from(definition.warmup.minimum_observations)
                .map_err(|_| invalid("warmup overflow"))?;
            mature_index = mature_index.max(
                first_index
                    .checked_add(support)
                    .ok_or_else(|| invalid("warmup overflow"))?,
            );
        }
        let admission_start = coverage
            .days
            .get(mature_index)
            .ok_or_else(|| invalid("insufficient factor warmup history"))?
            .date;
        let window = range(coverage.days[calculation_index].date, last.date)?;
        let folds = onboarding_folds(
            &coverage.days.iter().map(|d| d.date).collect::<Vec<_>>(),
            admission_start,
            last_validation_year,
        )
        .map_err(|e| {
            invalid(format!(
                "{e:?}; execution window starts {}; last rejected coverage: {last_execution_gap:?}",
                fmt_date(execution_window.start())
            ))
        })?;
        let cells =
            (coverage.days.len() - calculation_index) as u64 * coverage.symbols.len() as u64;
        let matrix_bytes = cells
            .checked_mul(required.len() as u64)
            .and_then(|n| {
                n.checked_mul(
                    (std::mem::size_of::<f64>()
                        + std::mem::size_of::<
                            Option<alfars_contracts::market::missing::MissingReason>,
                        >()) as u64,
                )
            })
            .ok_or_else(|| invalid("input matrix size overflow"))?;
        let membership_entries = coverage.days[calculation_index..]
            .iter()
            .try_fold(0usize, |n, day| n.checked_add(day.members))
            .ok_or_else(|| invalid("membership size overflow"))?;
        let input_retained_bytes =
            alfars_data::legacy::research::factor_inputs::daily_factor_input_allocation(
                coverage.days.len() - calculation_index,
                coverage.symbols.len(),
                required.len(),
                membership_entries,
                max_allocation_bytes,
            )
            .map_err(|e| invalid(format!("Data allocation: {e:?}")))?;
        let context_bytes = self
            .data_env_ref()
            .ok_or_else(|| invalid("configured Data environment is absent"))?
            .env
            .code_history_budget(&coverage.source, 5, max_allocation_bytes)
            .map_err(|e| invalid(format!("Data context allocation: {e:?}")))?;
        let input_retained_bytes = input_retained_bytes
            .checked_add(context_bytes)
            .ok_or_else(|| invalid("retained input context allocation overflow"))?;
        if input_retained_bytes
            .checked_add(coverage.largest_partition_allocation_bytes)
            .is_none_or(|n| n > max_allocation_bytes)
        {
            return Err(LabError::ResourceLimit {
                detail: format!(
                    "retained inputs need {input_retained_bytes} bytes plus a {}-byte source/verification allocation; cap {max_allocation_bytes}",
                    coverage.largest_partition_allocation_bytes
                ),
            });
        }
        // Reject an insufficient grant before reserving candidates or freezing
        // warehouse state. Strict execution uses its own suffix and union;
        // the earlier calculation history remains retained alongside it.
        scheduler::factor_allocation_plan_with_code_history(
            execution_coverage.days.len(),
            execution_coverage.symbols.len(),
            input_retained_bytes,
            max_allocation_bytes,
            share_exchange.as_ref(),
            execution_coverage.security_code_history.as_ref(),
        )?;
        // Check every selected definition before any reservation or freeze. A
        // resource failure must not first appear after holdout work has begun.
        let operators = OperatorRegistry::platform();
        for definition in &definitions {
            let expression = alfars_expr::parse_checked_program(&definition.expression, &operators)
                .map_err(|e| invalid(format!("{}: {e:?}", definition.definition_id)))?;
            scheduler::onboarding_expression_allocation_with_code_history(
                &expression,
                coverage.days.len() - calculation_index,
                coverage.symbols.len(),
                input_retained_bytes,
                max_allocation_bytes,
                coverage.security_code_history.as_ref(),
            )
            .map_err(|error| match error {
                LabError::ResourceLimit { detail } => LabError::ResourceLimit {
                    detail: format!(
                        "{} ({}): {detail}",
                        definition.definition_id, definition.name
                    ),
                },
                other => other,
            })?;
        }
        let data_handle = self
            .data_env_ref()
            .ok_or_else(|| invalid("Data environment absent"))?
            .env
            .registry
            .resolve(&coverage.dataset)
            .map_err(|e| invalid(format!("dataset identity: {e:?}")))?;
        let code_id = alfars_core::provenance::git_hash().to_string();
        let mut candidates = Vec::new();
        let mut candidate_definitions = BTreeMap::new();
        for definition in &definitions {
            let directions = match definition.direction {
                LibraryDirection::Positive => vec![FactorDirection::Long],
                LibraryDirection::Negative => vec![FactorDirection::Reverse],
                LibraryDirection::Both => vec![FactorDirection::Long, FactorDirection::Reverse],
            };
            for direction in directions {
                let candidate = factor_warehouse::definition_candidate(
                    definition,
                    data_handle,
                    &profile.market,
                    &profile.universe,
                    direction,
                    &profile.actor,
                )?;
                let reservation = self.reserve_factor_candidate(&candidate)?;
                candidate_definitions.insert(
                    reservation.candidate_id.clone(),
                    (
                        candidate.clone(),
                        definition.definition_id.clone(),
                        definition.source_ids.clone(),
                        reservation,
                    ),
                );
                candidates.push(candidate);
            }
        }
        if candidates.len() > store.config().max_batch_candidates {
            return Err(invalid(
                "frozen roster exceeds configured max_batch_candidates; raise the configured limit without splitting admissions",
            ));
        }
        let mut request = self.default_factor_batch_request(
            candidates,
            None,
            Some("daily definition library onboarding".into()),
        )?;
        request.window = window;
        request.share_exchange = share_exchange.clone();
        request.folds = folds.clone();
        request.final_holdout = holdout;
        request.max_task_allocation_bytes = max_allocation_bytes;
        request.candidates = candidate_definitions
            .values()
            .map(|(c, _, _, _)| c.clone())
            .collect();
        request.validate()?;
        let first = candidate_definitions
            .values()
            .next()
            .ok_or_else(|| invalid("candidate definitions roster is empty"))?;
        let operators = OperatorRegistry::platform();
        let release = factor_registry_ref(self)
            .and_then(|r| r.stable_input_for_local(&first.3.local_factor_id))
            .ok_or_else(|| invalid("reserved release missing"))?;
        let scope = release
            .research_scope_id(&operators)
            .map_err(|e| invalid(format!("research scope: {e:?}")))?;
        let family = FactorFamily::derive(
            store.config().research_namespace.clone(),
            scope,
            alfars_diag::legacy::factor_evidence::LabelCaliber::SameDateCloseOverExRightPrevClose,
            FactorEffectCaliber::PositiveMeanHoldoutRankIc,
        )
        .map_err(|e| invalid(format!("family: {e:?}")))?;
        let active_key = key("active-family", family.id.as_str())?;
        let _lease = store
            .checkpoint_lease(&active_key)
            .map_err(Self::research_persistence_error)?;
        let history =
            alfars_warehouse::legacy::w2_diag::replay_w3_decision_history(&store, &family.id)
                .map_err(factor_warehouse::map_w3_replay_error)?;
        let previous = alfars_warehouse::legacy::w2_diag::replay_w3_family_context(
            &store, &history, &family.id,
        )
        .map_err(factor_warehouse::map_w3_replay_error)?;
        let at = self.clock_now().micros();
        let (policy, alias, sequence) = match previous {
            Some(previous) => {
                if previous.policy.method != request.fdr_method
                    || previous.policy.alpha != request.fdr_alpha
                    || previous.policy.minimum_effect != request.minimum_effect
                    || previous.policy.desired_power != request.desired_power
                {
                    return Err(invalid(
                        "current family policy differs from frozen library policy",
                    ));
                }
                (
                    previous.policy,
                    previous.family_alias,
                    history
                        .candidate_aliases
                        .iter()
                        .map(|(n, _)| *n)
                        .max()
                        .unwrap_or(0)
                        + 1,
                )
            }
            None => (
                FactorFamilyPolicy::initial(
                    family.id.clone(),
                    request.fdr_method,
                    request.fdr_alpha,
                    request.minimum_effect,
                    request.desired_power,
                )
                .map_err(|e| invalid(format!("policy: {e:?}")))?,
                FactorFamilyAlias::derive(
                    family.id.clone(),
                    profile.family_alias.clone(),
                    profile.family_description.clone(),
                    profile.actor.clone(),
                    at,
                )
                .map_err(|e| invalid(format!("family alias: {e:?}")))?,
                1,
            ),
        };
        let cutoff = crate::legacy::local_mine_legacy::mine_phase::simple_hash(&format!(
            "{:?}|{}",
            context.cutoff(),
            context.generation()
        ))
        .to_string();
        let declaration =
            factor_research::strict_backtest_for_candidate(&request, &first.3, &first.0)?
                .test_declaration_fingerprint()
                .map_err(|e| invalid(format!("test declaration: {e:?}")))?;
        let plan_id = hash(&(
            "daily-onboarding-1",
            &selected,
            &request,
            &coverage.content_fingerprint,
            (&execution_window, &execution_coverage.content_fingerprint),
            &policy,
            &cutoff,
            &code_id,
            alfars_core::provenance::source_build_id(),
            chunk_size,
        ))?;
        let plan_key = key("plan", &plan_id)?;
        let active_head = store
            .checkpoint(&active_key)
            .map_err(Self::research_persistence_error)?;
        if let Some(active) = read_state::<String>(&store, &active_key)?
            && active != plan_id
        {
            let prior = load_plan(&store, &active)?;
            if self.onboarding_publication(&prior)?.is_none() {
                return Err(invalid(format!(
                    "family already has frozen plan {active}; resume it before creating another"
                )));
            }
        }
        let write_context = ArtifactWriteContext {
            attempted_at_micros: at,
            code_git_hash: code_id.clone(),
        };
        if store
            .checkpoint(&plan_key)
            .map_err(Self::research_persistence_error)?
            .is_some()
        {
            let existing = load_plan(&store, &plan_id)?;
            save_state(
                &store,
                &active_key,
                active_head
                    .as_ref()
                    .map(|p| p.deterministic_fingerprint.as_str()),
                &plan_id,
                &write_context,
            )?;
            return Ok(existing.projection);
        }
        let cohort = FactorCohort::freeze(
            &family,
            &policy,
            candidate_definitions.keys().cloned().collect(),
            declaration,
            cutoff,
            context.generation() as u64,
            sequence,
            at,
            plan_id.clone(),
            plan_id.clone(),
        )
        .map_err(|e| invalid(format!("cohort: {e:?}")))?;
        // Validate exact runtime adjustment semantics on the chosen suffix:
        // every union member needs its own close and VWAP FirstValid anchor.
        // This inspects input readiness only; no factor or holdout statistic is
        // calculated before the frozen roster is published.
        let (as_of, visibility) = scheduler::research_panel_query(context)?;
        {
            let env = &mut self
                .data_env_mut()
                .ok_or_else(|| invalid("Data environment absent"))?
                .env;
            let prepared = env
                .materialize_daily_factor_inputs(
                    &coverage,
                    &required,
                    window,
                    as_of,
                    &visibility,
                    max_allocation_bytes,
                )
                .map_err(|e| invalid(format!("calculation acquisition preflight: {e:?}")))?;
            prepared
                .validate_execution_prices(env, execution_window)
                .map_err(|e| invalid(format!("strict price readiness: {e:?}")))?;
        }
        let mut dependencies = BTreeMap::from([
            ("dataset".into(), coverage.dataset.clone()),
            ("source".into(), coverage.source.clone()),
            ("content".into(), coverage.content_fingerprint.clone()),
            ("calendar".into(), coverage.calendar_fingerprint.clone()),
        ]);
        if let (Some(catalog), Some(source)) = (share_exchange_catalog, share_exchange) {
            dependencies.insert("share_exchange_catalog".into(), catalog);
            dependencies.insert(
                "share_exchange_fingerprint".into(),
                source.fingerprint().into(),
            );
        }
        let projection = OnboardingPlan {
            format_version: 1,
            plan_id: plan_id.clone(),
            status: OnboardingState::Planned,
            library_version: catalog.library_version,
            definition_ids: selected.into_iter().collect(),
            candidates: candidate_definitions
                .iter()
                .map(|(id, (candidate, definition, sources, reservation))| {
                    Ok(OnboardingCandidate {
                        definition_id: definition.clone(),
                        source_ids: sources.clone(),
                        direction: candidate.direction,
                        candidate_id: id.clone(),
                        release_id: reservation.release_id.clone(),
                        checkpoint_key: key("candidate", &format!("{plan_id}:{}", id.as_str()))?,
                        calculation_window: window,
                    })
                })
                .collect::<Result<_, LabError>>()?,
            blocked_sources: catalog
                .sources
                .into_iter()
                .filter(|s| s.readiness != DefinitionReadiness::Ready)
                .map(|s| (s.source_id, s.blocking_reasons))
                .collect(),
            data_dependencies: dependencies,
            calculation_windows: definitions
                .iter()
                .map(|d| (d.definition_id.clone(), window))
                .collect(),
            admission_window: range(admission_start, last.date)?,
            execution_window,
            folds,
            final_holdout: holdout,
            policy,
            resources: OnboardingResources {
                workers: 1,
                chunk_size,
                max_allocation_bytes,
                cells_per_candidate: cells,
                input_matrix_bytes: matrix_bytes,
                input_retained_bytes,
                largest_partition_allocation_bytes: coverage.largest_partition_allocation_bytes,
            },
            errors: vec![],
        };
        let frozen = FrozenOnboarding {
            format_version: 1,
            projection: projection.clone(),
            coverage,
            execution_coverage,
            required_fields: required,
            request,
            family,
            family_alias: alias,
            cohort,
            code_id: code_id.clone(),
            source_build_id: alfars_core::provenance::source_build_id().into(),
            profile_fingerprint: profile.deterministic_fingerprint,
            resource_revision: None,
            declaration_repair: None,
            execution_repair: None,
        };
        let write_context = ArtifactWriteContext {
            attempted_at_micros: at,
            code_git_hash: code_id,
        };
        save_state(&store, &plan_key, None, &frozen, &write_context)?;
        save_state(
            &store,
            &active_key,
            active_head
                .as_ref()
                .map(|p| p.deterministic_fingerprint.as_str()),
            &plan_id,
            &write_context,
        )?;
        Ok(projection)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the public repair test's retained genuine completed checkpoints"]
    fn factor_library_onboarding_suspended_start_real() {
        fn backtest(
            store: &FactorWarehouseStore,
            candidate: &OnboardingCandidate,
        ) -> records::FactorBacktestRecord {
            let checkpoint = store
                .checkpoint(&candidate.checkpoint_key)
                .unwrap()
                .unwrap();
            let artifact = checkpoint
                .artifacts
                .iter()
                .find(|m| m.artifact_kind == "factor-backtest-record")
                .unwrap();
            let mut reader = store
                .open_checkpoint_artifact(&checkpoint, &artifact.id)
                .unwrap();
            let mut json = String::new();
            reader.read_to_string(&mut json).unwrap();
            records::FactorBacktestRecord::decode(&json).expect("decode test backtest record")
        }
        let path = std::path::PathBuf::from(
            std::env::var_os("ALFARS_TEST_ONBOARDING_REPAIRED_CONFIG").unwrap(),
        );
        let (config, _) = factor_research::load_factor_warehouse_config(&path)
            .unwrap()
            .unwrap();
        let projection: OnboardingPlan = serde_json::from_slice(
            &std::fs::read(path.with_file_name("repaired-plan.json")).unwrap(),
        )
        .unwrap();
        let store = FactorWarehouseStore::open(&config).unwrap();
        let repaired = load_plan(&store, &projection.plan_id).unwrap();
        let prior = load_plan(
            &store,
            &repaired.declaration_repair.as_ref().unwrap().plan_id,
        )
        .unwrap();
        assert_eq!(
            repaired.cohort.test_declaration_fingerprint,
            factor_research::strict_test_declaration(&repaired.request)
                .expect("repaired test decl")
        );
        for ordinal in 0..3 {
            let actual = backtest(&store, &repaired.projection.candidates[ordinal]);
            assert_eq!(
                actual.test_declaration_fingerprint,
                repaired.cohort.test_declaration_fingerprint
            );
            if ordinal < 2 {
                let before = backtest(&store, &prior.projection.candidates[ordinal]);
                assert_eq!(actual.dates, before.dates);
                assert_eq!(actual.instruments, before.instruments);
                for (new, old) in [
                    (
                        &actual.result.executed_delta.quantities,
                        &before.result.executed_delta.quantities,
                    ),
                    (
                        &actual.result.ending_position.quantities,
                        &before.result.ending_position.quantities,
                    ),
                    (&actual.result.holding_pnl, &before.result.holding_pnl),
                    (&actual.result.trade_pnl, &before.result.trade_pnl),
                    (&actual.result.terminal_pnl, &before.result.terminal_pnl),
                    (&actual.result.commission, &before.result.commission),
                    (&actual.result.slippage, &before.result.slippage),
                    (&actual.result.net_pnl, &before.result.net_pnl),
                    (
                        &actual.result.executed_turnover,
                        &before.result.executed_turnover,
                    ),
                    (
                        &actual.result.normalized_wealth,
                        &before.result.normalized_wealth,
                    ),
                ] {
                    assert_eq!(new.len(), old.len());
                    assert!(new.iter().zip(old).all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            } else {
                let i = actual
                    .instruments
                    .iter()
                    .position(|id| {
                        *id == alfars_data::storage::sources::stable_instrument_id("600739.SH")
                    })
                    .unwrap();
                let cell = actual.instruments.len() + i;
                assert_eq!(
                    actual.dates[1],
                    TradingDate::from(civil(2010, 1, 5).unwrap())
                );
                assert_ne!(actual.long_short_weights.weights[cell], 0.0);
                for index in [i, cell] {
                    assert_eq!(
                        actual.state.cells[index].market,
                        Some(alfars_data::legacy::research::MarketTradableState::Suspended)
                    );
                    assert_eq!(actual.result.executed_delta.quantities[index], 0.0);
                    assert_eq!(actual.result.ending_position.quantities[index], 0.0);
                    assert_eq!(actual.result.valuation_marks.prices[index], None);
                }
                assert!(
                    !actual
                        .result
                        .block_events
                        .iter()
                        .any(|e| e.date == actual.dates[1] && e.instrument == actual.instruments[i])
                );
            }
        }
        println!(
            "REAL_SUSPENDED_START three owner joins; two full histories bitwise unchanged; 600739.SH empty/unmarked suspension has no fabricated mark or delta"
        );
    }

    #[test]
    #[ignore = "requires local Tushare lake"]
    fn factor_library_onboarding_pre2020_calendar() {
        let (holdout, end_year) = OnboardingEvaluation::Pre2020Lgbm.chronology().unwrap();
        let (dates, _, _) = alfars_data::storage::sources::tushare::source::real_calendar_snapshot(
            alfars_data::testkit::require_tushare_root("pre2020 calendar"),
            range(civil(2010, 1, 1).unwrap(), holdout.end()).expect("valid pre2020 test range"),
        )
        .unwrap();
        assert_eq!(dates[0], civil(2010, 1, 4).unwrap());
        assert!(dates.contains(&holdout.start()));
        assert_eq!(dates.last(), Some(&holdout.end()));
        let folds = onboarding_folds(&dates, dates[0], end_year).unwrap();
        assert_eq!(folds.len(), 3);
        assert_eq!(
            folds[0].train.start,
            TradingDate::from(civil(2010, 1, 4).unwrap())
        );
        assert_eq!(
            folds[0].train.end,
            TradingDate::from(civil(2014, 12, 31).unwrap())
        );
        assert_eq!(
            folds[2].validation.end,
            TradingDate::from(civil(2017, 12, 29).unwrap())
        );
        assert!(folds.iter().all(|f| {
            f.train.end < f.validation.start
                && f.validation.end < TradingDate::from(holdout.start())
        }));
        assert!(onboarding_folds(&dates, civil(2013, 1, 4).unwrap(), end_year).is_err());
        assert_eq!(
            OnboardingEvaluation::DailyLibrary.chronology().unwrap(),
            (
                range(civil(2025, 1, 2).unwrap(), civil(2026, 9, 18).unwrap()).unwrap(),
                2024
            )
        );
    }
}
