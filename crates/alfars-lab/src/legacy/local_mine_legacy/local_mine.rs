//! Durable local discovery and explicit admission. Financial kernels remain
//! owned by Mine, Data, Expr, Diag and the existing warehouse pipeline.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use crate::Sha256Hasher;
use serde::{Deserialize, Serialize};

use super::inputs as local_mine_inputs;
use super::mine_phase::MinePhaseInputRecord;
use crate::error::LabError;
use crate::legacy::factor_warehouse::{
    self, FactorBatchTaskRequest, FactorBatchTestRequest, FactorCandidateSpec,
    FactorResearchProfile, LegacyLabWarehouseExt, clear_onboarding_inputs, onboarding, research,
    set_onboarding_inputs, warehouse_state,
};
use crate::legacy::task_graph::lab_methods::{empty_factor_registry, factor_registry_ref};
use crate::legacy::task_graph::scheduler;
use crate::legacy::task_graph::tushare_hooks::{
    load_universes_from_store, save_universes_to_store,
};
use crate::session::AlfarsLab;
use alfars_core::time::{Frequency, Timestamp, TradingDate};
use alfars_data::legacy::research::LegacyResearchEnvExt;
use alfars_data::legacy::research::factor_coverage::DailyFactorCoverage;
pub use alfars_mine::provider::MineProviderSelection;
use alfars_mine::provider::{MineProviderProfileV2, ProviderCheckpointStore};
use alfars_mine::{MinePhase, MineRunRequest, MineRunSourceDecl};
use alfars_warehouse::BytesArtifactEncoder;
use alfars_warehouse::{ArtifactWriteContext, FactorWarehouseStore, WarehouseForeignId};

#[cfg(test)]
thread_local! {
    static LOCAL_MINE_FAULT: std::cell::RefCell<Option<(MineWorkflowId, MineWorkflowStage)>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn inject_local_mine_fault(id: &MineWorkflowId, stage: MineWorkflowStage) {
    LOCAL_MINE_FAULT.with(|fault| *fault.borrow_mut() = Some((id.clone(), stage)));
}

#[cfg(test)]
fn check_local_mine_fault(id: &MineWorkflowId, stage: MineWorkflowStage) -> Result<(), LabError> {
    LOCAL_MINE_FAULT.with(|fault| {
        let mut fault = fault.borrow_mut();
        if fault
            .as_ref()
            .is_some_and(|(owner, point)| owner == id && *point == stage)
        {
            fault.take();
            Err(invalid("injected local mining interruption"))
        } else {
            Ok(())
        }
    })
}

fn invalid(detail: impl Into<String>) -> LabError {
    LabError::Internal(format!("local mining: {}", detail.into()))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DirectedMineCandidate {
    pub definition_id: String,
    pub expression: String,
    pub direction: alfars_contracts::domain_ids::expr::FactorDirection,
    pub source_owner_id: String,
}

pub fn directed_definition(expression: &str, market: &str) -> Result<(String, String), LabError> {
    use alfars_contracts::domain_ids::distributed::DistributedResearchErrorCode;

    let err = |detail: String| LabError::DistributedResearch {
        code: DistributedResearchErrorCode::InvalidResult,
        detail,
    };
    let operators = alfars_expr::OperatorRegistry::platform();
    let expression =
        alfars_expr::parse_checked_program(expression, &operators).map_err(|error| {
            err(format!(
                "recommended factor expression is invalid: {error:?}"
            ))
        })?;
    let output_freq = expression.root_frequency();
    let operator_refs = expression
        .operator_construction_closure()
        .iter()
        .map(|entry| entry.operator().clone())
        .collect();
    let contract = alfars_expr::legacy::registry::FactorContract {
        id: alfars_contracts::domain_ids::expr::FactorId::unassigned(),
        output_freq,
        market_params: alfars_expr::legacy::registry::MarketParamsDecl {
            markets: vec![alfars_expr::legacy::registry::MarketParams {
                market: market.to_string(),
                params: Vec::new(),
                version: "cn-equity-daily".to_string(),
            }],
        },
        coverage: alfars_expr::legacy::registry::CoverageDecl {
            covered_range: None,
            min_coverage: 0.0,
            expected_missing_ratio: 0.0,
            changes_watch: false,
        },
        premise: alfars_expr::legacy::registry::PremiseDecl {
            premises: Vec::new(),
        },
        dependencies: Vec::new(),
        cs_pipeline: None,
        operator_refs,
        expression: expression.normalized().clone(),
    };
    let checked_contract =
        alfars_expr::legacy::registry::CheckedFactorContract::check(contract, &operators)
            .map_err(|error| err(format!("recommended factor contract is invalid: {error:?}")))?;
    let definition = alfars_expr::legacy::factor_warehouse::FactorDefinition::derive_checked(
        &checked_contract,
        &operators,
    )
    .map_err(|error| {
        err(format!(
            "recommended factor definition is invalid: {error:?}"
        ))
    })?;
    Ok((
        definition.id.as_str().to_string(),
        definition.canonical_expression,
    ))
}

pub fn insert_directed_definition(
    definitions: &mut BTreeMap<String, (String, String, String)>,
    expression: &str,
    source_owner_id: &str,
    market: &str,
) -> Result<(), LabError> {
    use alfars_contracts::domain_ids::distributed::DistributedResearchErrorCode;

    let (definition_id, canonical_expression) = directed_definition(expression, market)?;
    match definitions.entry(definition_id) {
        std::collections::btree_map::Entry::Vacant(entry) => {
            entry.insert((
                expression.to_string(),
                canonical_expression,
                source_owner_id.to_string(),
            ));
        }
        std::collections::btree_map::Entry::Occupied(mut entry) => {
            let (existing_expression, existing_canonical, existing_source) = entry.get_mut();
            if existing_canonical != &canonical_expression {
                return Err(LabError::DistributedResearch {
                    code: DistributedResearchErrorCode::Integrity,
                    detail: "one factor definition maps to different canonical expressions".into(),
                });
            }
            if (source_owner_id, expression)
                < (existing_source.as_str(), existing_expression.as_str())
            {
                *existing_expression = expression.to_string();
                *existing_source = source_owner_id.to_string();
            }
        }
    }
    Ok(())
}

pub fn expand_directed_definitions(
    definitions: BTreeMap<String, (String, String, String)>,
    maximum: usize,
) -> Result<Vec<DirectedMineCandidate>, LabError> {
    use alfars_contracts::domain_ids::distributed::DistributedResearchErrorCode;

    let limit_err = |detail: &'static str| LabError::DistributedResearch {
        code: DistributedResearchErrorCode::ResourceLimit,
        detail: detail.into(),
    };
    let directed_count = definitions
        .len()
        .checked_mul(2)
        .ok_or_else(|| limit_err("directed candidate count overflow"))?;
    if directed_count > maximum {
        return Err(limit_err("directed candidate cohort exceeds its cap"));
    }
    let mut directed = Vec::new();
    directed
        .try_reserve_exact(directed_count)
        .map_err(|_| limit_err("directed candidate cohort reservation failed"))?;
    for (definition_id, (expression, _, source_owner_id)) in definitions {
        for direction in [
            alfars_contracts::domain_ids::expr::FactorDirection::Long,
            alfars_contracts::domain_ids::expr::FactorDirection::Reverse,
        ] {
            directed.push(DirectedMineCandidate {
                definition_id: definition_id.clone(),
                expression: expression.clone(),
                direction,
                source_owner_id: source_owner_id.clone(),
            });
        }
    }
    Ok(directed)
}
fn resource(detail: impl Into<String>) -> LabError {
    LabError::ResourceLimit {
        detail: format!("local mining: {}", detail.into()),
    }
}
fn provider_error(error: alfars_mine::provider::ProviderError) -> LabError {
    match error {
        alfars_mine::provider::ProviderError::Resource(detail) => resource(detail),
        alfars_mine::provider::ProviderError::Ambiguous(request_id) => {
            LabError::AmbiguousExternalRequest { request_id }
        }
        other => invalid(other.to_string()),
    }
}
fn hash<T: Serialize>(value: &T) -> Result<String, LabError> {
    let bytes = serde_json::to_vec(value).map_err(|e| invalid(e.to_string()))?;
    let mut h = Sha256Hasher::new();
    h.update(b"alfars.local-mine.v2\0");
    h.update((bytes.len() as u64).to_be_bytes());
    h.update(bytes);
    Ok(h.finalize_hex())
}
fn key(kind: &str, owner: &str) -> Result<WarehouseForeignId, LabError> {
    WarehouseForeignId::parse(hash(&(kind, owner))?).map_err(|e| invalid(e.to_string()))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MineWorkflowRequest {
    pub profile: FactorResearchProfile,
    pub discovery_requests: Vec<MineWorkflowDiscoveryRequest>,
    pub seed: u64,
    pub max_cache_bytes: u64,
    pub max_task_allocation_bytes: u64,
    pub max_directed_candidates: usize,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MineWorkflowDiscoveryRequest {
    pub request: MineRunRequest,
    pub provider: Option<MineProviderSelection>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct MineWorkflowId(String);
impl MineWorkflowId {
    pub fn parse(value: String) -> Result<Self, LabError> {
        if value.len() != 64
            || !value
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err(invalid("workflow ID must be lowercase SHA256"));
        }
        Ok(Self(value))
    }
    pub fn as_str(&self) -> &str {
        &self.0
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MineWorkflowStage {
    Planned,
    Discovering,
    Discovered,
    Frozen,
    Evaluating,
    Published,
    ReconciliationRequired,
    Failed,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MineWorkflowStatus {
    pub workflow_id: MineWorkflowId,
    pub stage: MineWorkflowStage,
    pub completed_discovery_requests: usize,
    pub total_discovery_requests: usize,
    pub recommendation_count: usize,
    pub directed_candidate_count: usize,
    pub provider_requests_used: u64,
    pub publication_id: Option<String>,
    pub incomplete: bool,
    pub failure: Option<String>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MineWorkflowPreflight {
    pub planned_peak_bytes: u64,
    pub max_task_allocation_bytes: u64,
    pub request_count: usize,
    pub maximum_provider_requests: u64,
    pub maximum_directed_candidates: usize,
}

impl MineWorkflowRequest {
    pub fn from_path(path: &Path) -> Result<Self, LabError> {
        const CAP: u64 = 1_048_576;
        let file = std::fs::File::open(path).map_err(|e| invalid(format!("request file: {e}")))?;
        let mut bytes = Vec::new();
        file.take(CAP + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| invalid(e.to_string()))?;
        if bytes.len() as u64 > CAP {
            return Err(resource("request file exceeds 1 MiB"));
        }
        let request: Self =
            serde_json::from_slice(&bytes).map_err(|e| invalid(format!("request JSON: {e}")))?;
        request.validate()?;
        Ok(request)
    }
    pub fn validate(&self) -> Result<(), LabError> {
        self.profile.validate()?;
        if self.discovery_requests.is_empty()
            || self.discovery_requests.len() != self.profile.folds.len()
            || self.max_task_allocation_bytes == 0
            || self.max_directed_candidates < 2
        {
            return Err(invalid(
                "one discovery request per fold and explicit positive limits are required",
            ));
        }
        let first = &self.discovery_requests[0];
        for (entry, fold) in self.discovery_requests.iter().zip(&self.profile.folds) {
            let request = &entry.request;
            request.validate().map_err(invalid)?;
            if !matches!(request.source, MineRunSourceDecl::Gp)
                || request.test.is_some()
                || TradingDate::from(request.train.start()) != fold.train.start
                || TradingDate::from(request.train.end()) != fold.train.end
                || TradingDate::from(request.validation.start()) != fold.validation.start
                || TradingDate::from(request.validation.end()) != fold.validation.end
                || request.validation.end() >= self.profile.final_holdout.start()
                || request.train.start() < self.profile.window.start()
                || request.validation.end() > self.profile.window.end()
                || request.universe != first.request.universe
                || request.fields != first.request.fields
                || request.operators != first.request.operators
                || request.objective != first.request.objective
                || request.budget != first.request.budget
                || entry.provider != first.provider
            {
                return Err(invalid(
                    "discovery requires neutral GP carriers, exact profile folds, one grammar/budget/universe/provider, and no holdout",
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FrozenFold {
    request: MineRunRequest,
    provider: Option<MineProviderProfileV2>,
    train_owner: String,
    validation_owner: String,
    seed: u64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FrozenPlan {
    format_version: u16,
    request: MineWorkflowRequest,
    folds: Vec<FrozenFold>,
    coverage: DailyFactorCoverage,
    execution_coverage: DailyFactorCoverage,
    required_fields: BTreeMap<String, String>,
    cutoff_micros: u64,
    generation: u32,
    source_build: String,
    namespace: String,
    warehouse_root: String,
    preflight: MineWorkflowPreflight,
    input_retained_bytes: u64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FoldResult {
    format_version: u16,
    workflow_id: MineWorkflowId,
    ordinal: usize,
    fold_fingerprint: String,
    candidates: Vec<alfars_mine::MineCandidateScore>,
    recommendations: Vec<(String, f64)>,
    train_evaluations: u64,
    validation_evaluations: u64,
    provider_source: Option<alfars_mine::provider::ProviderSourceBatchV2>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FrozenAdmission {
    format_version: u16,
    workflow_id: MineWorkflowId,
    request: FactorBatchTestRequest,
    cohort: alfars_warehouse::legacy::w2_diag::FactorCohort,
}

/// Each object is bounded, immutable and reached only through a verified
/// warehouse checkpoint. A CAS head is the sole mutable progress pointer.
struct PlannedInputs {
    required: BTreeMap<String, String>,
    coverage: DailyFactorCoverage,
    input_retained_bytes: u64,
}

struct Journal {
    store: FactorWarehouseStore,
    context: ArtifactWriteContext,
    cap: u64,
}
impl Journal {
    fn read_bytes(&self, key: &WarehouseForeignId) -> Result<Option<Vec<u8>>, LabError> {
        let Some(head) = self
            .store
            .checkpoint(key)
            .map_err(AlfarsLab::research_persistence_error)?
        else {
            return Ok(None);
        };
        if head.state.artifact_kind != "local-mine"
            || head.state.semantic_version != "local-mine-2"
            || head.state.source_fingerprint != key.as_str()
            || !head.artifacts.is_empty()
        {
            return Err(invalid("checkpoint owner mismatch"));
        }
        let len = head.state.total_uncompressed_bytes;
        if len > self.cap || len > self.store.config().max_artifact_bytes {
            return Err(resource("checkpoint exceeds frozen read limit"));
        }
        let reader = self
            .store
            .open_checkpoint_artifact(&head, &head.state.id)
            .map_err(AlfarsLab::research_persistence_error)?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(
                usize::try_from(len).map_err(|_| resource("checkpoint address width"))?,
            )
            .map_err(|_| resource("checkpoint read allocation"))?;
        reader
            .take(
                len.checked_add(1)
                    .ok_or_else(|| resource("checkpoint length overflow"))?,
            )
            .read_to_end(&mut bytes)
            .map_err(|e| invalid(e.to_string()))?;
        if bytes.len() as u64 != len {
            return Err(invalid("checkpoint length mismatch"));
        }
        Ok(Some(bytes))
    }
    fn read<T: for<'de> Deserialize<'de> + Serialize>(
        &self,
        key: &WarehouseForeignId,
    ) -> Result<Option<T>, LabError> {
        self.read_bytes(key)?
            .map(|bytes| {
                let value: T = serde_json::from_slice(&bytes)
                    .map_err(|e| invalid(format!("checkpoint decode: {e}")))?;
                if serde_json::to_vec(&value).map_err(|e| invalid(e.to_string()))? != bytes {
                    return Err(invalid("noncanonical checkpoint"));
                }
                Ok(value)
            })
            .transpose()
    }
    fn write_bytes(
        &self,
        key: &WarehouseForeignId,
        expected: Option<&[u8]>,
        bytes: &[u8],
    ) -> Result<bool, LabError> {
        if bytes.len() as u64 > self.cap
            || bytes.len() as u64 > self.store.config().max_artifact_bytes
        {
            return Err(resource("checkpoint exceeds frozen write limit"));
        }
        let _lease = self
            .store
            .checkpoint_lease(key)
            .map_err(AlfarsLab::research_persistence_error)?;
        let current = self.read_bytes(key)?;
        if current.as_deref() != expected {
            return Ok(false);
        }
        let previous = self
            .store
            .checkpoint(key)
            .map_err(AlfarsLab::research_persistence_error)?;
        let artifact = self
            .store
            .put_artifact(
                &BytesArtifactEncoder {
                    kind: "local-mine",
                    semantic_version: "local-mine-2",
                    source_fingerprint: key.as_str(),
                    bytes,
                },
                &self.context,
            )
            .map_err(AlfarsLab::research_persistence_error)?;
        self.store
            .save_checkpoint(
                key,
                previous
                    .as_ref()
                    .map(|v| v.deterministic_fingerprint.as_str()),
                &artifact,
                &[],
            )
            .map_err(AlfarsLab::research_persistence_error)?;
        Ok(true)
    }
    fn put<T: Serialize>(&self, key: &WarehouseForeignId, value: &T) -> Result<(), LabError> {
        let bytes = serde_json::to_vec(value).map_err(|e| invalid(e.to_string()))?;
        if self.write_bytes(key, None, &bytes)?
            || self.read_bytes(key)?.as_deref() == Some(bytes.as_slice())
        {
            Ok(())
        } else {
            Err(invalid(
                "immutable checkpoint already contains another owner",
            ))
        }
    }
    fn status(&self, id: &MineWorkflowId, next: &MineWorkflowStatus) -> Result<(), LabError> {
        let k = key("progress", id.as_str())?;
        let old = self.read_bytes(&k)?;
        let bytes = serde_json::to_vec(next).map_err(|e| invalid(e.to_string()))?;
        if !self.write_bytes(&k, old.as_deref(), &bytes)? {
            return Err(invalid("progress CAS lost"));
        }
        Ok(())
    }
}
impl ProviderCheckpointStore for Journal {
    fn load(&self, name: &str) -> Result<Option<Vec<u8>>, String> {
        key("provider", name)
            .and_then(|k| self.read_bytes(&k))
            .map_err(|e| e.to_string())
    }
    fn insert_if_absent(&self, name: &str, bytes: &[u8]) -> Result<bool, String> {
        key("provider", name)
            .and_then(|k| self.write_bytes(&k, None, bytes))
            .map_err(|e| e.to_string())
    }
    fn compare_exchange(&self, name: &str, expected: &[u8], next: &[u8]) -> Result<bool, String> {
        key("provider", name)
            .and_then(|k| self.write_bytes(&k, Some(expected), next))
            .map_err(|e| e.to_string())
    }
}

pub(super) fn mine_preflight_impl(
    lab: &AlfarsLab,
    request: &MineWorkflowRequest,
) -> Result<MineWorkflowPreflight, LabError> {
    lab.mine_preflight_inner(request)
}

pub(super) fn mine_plan_impl(
    lab: &mut AlfarsLab,
    request: MineWorkflowRequest,
) -> Result<MineWorkflowStatus, LabError> {
    lab.mine_plan_inner(request)
}

pub(super) fn mine_status_impl(
    lab: &AlfarsLab,
    id: &MineWorkflowId,
) -> Result<MineWorkflowStatus, LabError> {
    lab.mine_status_inner(id)
}

pub(super) fn mine_discover_impl(
    lab: &mut AlfarsLab,
    id: &MineWorkflowId,
    env_file: Option<&Path>,
) -> Result<MineWorkflowStatus, LabError> {
    lab.mine_discover_inner_pub(id, env_file)
}

pub(super) fn mine_resume_impl(
    lab: &mut AlfarsLab,
    id: &MineWorkflowId,
    env_file: Option<&Path>,
) -> Result<MineWorkflowStatus, LabError> {
    lab.mine_resume_inner(id, env_file)
}

pub(super) fn mine_freeze_and_evaluate_impl(
    lab: &mut AlfarsLab,
    id: &MineWorkflowId,
) -> Result<MineWorkflowStatus, LabError> {
    lab.mine_freeze_and_evaluate_inner(id)
}

trait LocalMineInternalExt {
    fn mine_journal(&self, cap: u64) -> Result<Journal, LabError>;
    fn mine_load(
        &self,
        id: &MineWorkflowId,
    ) -> Result<(Journal, FrozenPlan, MineWorkflowStatus), LabError>;
    fn mine_restore(&mut self, plan: &FrozenPlan) -> Result<(), LabError>;
    fn mine_verify_data(&self, plan: &FrozenPlan) -> Result<(), LabError>;
    fn mine_preflight_inner(
        &self,
        request: &MineWorkflowRequest,
    ) -> Result<MineWorkflowPreflight, LabError>;
    fn mine_resolve_provider(
        &self,
        request: &MineWorkflowRequest,
    ) -> Result<Option<MineProviderProfileV2>, LabError>;
    fn mine_preflight_resolved(
        &self,
        request: &MineWorkflowRequest,
        provider: Option<&MineProviderProfileV2>,
    ) -> Result<MineWorkflowPreflight, LabError>;
    fn mine_preflight_inputs(
        &self,
        request: &MineWorkflowRequest,
        preflight: &mut MineWorkflowPreflight,
    ) -> Result<PlannedInputs, LabError>;
    fn mine_plan_inner(
        &mut self,
        request: MineWorkflowRequest,
    ) -> Result<MineWorkflowStatus, LabError>;
    fn mine_status_inner(&self, id: &MineWorkflowId) -> Result<MineWorkflowStatus, LabError>;
    fn mine_provider_status(
        &self,
        id: &MineWorkflowId,
        plan: &FrozenPlan,
        journal: &Journal,
        status: &mut MineWorkflowStatus,
    ) -> Result<(), LabError>;
    fn mine_discover_inner_pub(
        &mut self,
        id: &MineWorkflowId,
        env_file: Option<&Path>,
    ) -> Result<MineWorkflowStatus, LabError>;
    fn mine_discover_inner(
        &mut self,
        id: &MineWorkflowId,
        plan: &FrozenPlan,
        journal: &Journal,
        status: &mut MineWorkflowStatus,
        env_file: Option<&Path>,
    ) -> Result<(), LabError>;
    fn mine_resume_inner(
        &mut self,
        id: &MineWorkflowId,
        env_file: Option<&Path>,
    ) -> Result<MineWorkflowStatus, LabError>;
    fn mine_freeze_and_evaluate_inner(
        &mut self,
        id: &MineWorkflowId,
    ) -> Result<MineWorkflowStatus, LabError>;
    fn mine_evaluate(
        &mut self,
        id: &MineWorkflowId,
        allow_freeze: bool,
    ) -> Result<MineWorkflowStatus, LabError>;
    fn mine_evaluate_inner(
        &mut self,
        id: &MineWorkflowId,
        plan: &FrozenPlan,
        journal: &Journal,
        status: &mut MineWorkflowStatus,
        allow_freeze: bool,
    ) -> Result<(), LabError>;
}

impl LocalMineInternalExt for AlfarsLab {
    fn mine_journal(&self, cap: u64) -> Result<Journal, LabError> {
        self.ensure_open()?;
        Ok(Journal {
            store: warehouse_state(self)
                .and_then(|s| s.factor_warehouse.clone())
                .ok_or_else(|| invalid("configured warehouse required"))?,
            context: ArtifactWriteContext {
                attempted_at_micros: self.clock_now().micros(),
                code_git_hash: alfars_core::provenance::git_hash().into(),
            },
            cap,
        })
    }
    fn mine_load(
        &self,
        id: &MineWorkflowId,
    ) -> Result<(Journal, FrozenPlan, MineWorkflowStatus), LabError> {
        MineWorkflowId::parse(id.0.clone())?;
        let store = warehouse_state(self)
            .and_then(|s| s.factor_warehouse.as_ref())
            .ok_or_else(|| invalid("configured warehouse required"))?;
        // Plan/progress records are metadata. Large phase artifacts are opened
        // later with the frozen task bound, never with an untrusted payload cap.
        let mut journal = self.mine_journal(store.config().max_batch_metadata_bytes as u64)?;
        let plan: FrozenPlan = journal
            .read(&key("plan", id.as_str())?)?
            .ok_or_else(|| invalid("unknown workflow"))?;
        if plan.format_version != 2 || hash(&plan)? != id.0 {
            return Err(invalid("frozen plan identity mismatch"));
        }
        plan.request.validate()?;
        if plan.namespace != store.config().research_namespace
            || plan.warehouse_root != store.config().root.to_string_lossy()
        {
            return Err(invalid("workflow warehouse binding differs"));
        }
        let status: MineWorkflowStatus =
            journal
                .read(&key("progress", id.as_str())?)?
                .unwrap_or(MineWorkflowStatus {
                    workflow_id: id.clone(),
                    stage: MineWorkflowStage::Planned,
                    completed_discovery_requests: 0,
                    total_discovery_requests: plan.folds.len(),
                    recommendation_count: 0,
                    directed_candidate_count: 0,
                    provider_requests_used: 0,
                    publication_id: None,
                    incomplete: plan.coverage.days.iter().any(|day| {
                        !day.raw_available
                            || !day.observations_available
                            || !day.execution_available
                    }),
                    failure: None,
                });
        if status.workflow_id != *id
            || status.total_discovery_requests != plan.folds.len()
            || status.completed_discovery_requests > plan.folds.len()
        {
            return Err(invalid("progress identity mismatch"));
        }
        journal.cap = plan.request.max_task_allocation_bytes / 4;
        Ok((journal, plan, status))
    }
    fn mine_restore(&mut self, plan: &FrozenPlan) -> Result<(), LabError> {
        if plan.source_build != alfars_core::provenance::source_build_id() {
            return Err(invalid("source build differs from frozen plan"));
        }
        if warehouse_state(self).and_then(|s| s.factor_research_profile.as_ref())
            != Some(&plan.request.profile)
        {
            return Err(invalid(
                "configured research profile differs from frozen plan",
            ));
        }
        if let Some(cutoff) = self.epoch_cutoff() {
            if cutoff.micros() != plan.cutoff_micros || self.epoch_generation() != plan.generation {
                return Err(invalid("cutoff or generation differs from frozen plan"));
            }
        } else {
            self.restore_epoch_and_persist(
                Timestamp::from_micros(plan.cutoff_micros),
                plan.generation,
            )?;
        }
        let mut universes = load_universes_from_store(self.checkpoint_store())?;
        if universes
            .get(&plan.request.profile.universe)
            .is_some_and(|u| u != &plan.coverage.universe)
        {
            return Err(invalid("named universe differs from frozen plan"));
        }
        universes.insert(
            plan.request.profile.universe.clone(),
            plan.coverage.universe.clone(),
        );
        save_universes_to_store(self.checkpoint_store(), &universes)?;
        Ok(())
    }
    fn mine_verify_data(&self, plan: &FrozenPlan) -> Result<(), LabError> {
        let env = &self
            .data_env_ref()
            .ok_or_else(|| invalid("configured Data required"))?
            .env;
        env.verify_daily_factor_coverage(
            &plan.coverage,
            &plan.required_fields,
            plan.request.profile.window,
            plan.request.max_task_allocation_bytes,
        )
        .map_err(|e| scheduler::data_resource_error("Data coverage", e))?;
        // Strict CPU execution spans the complete declared research window,
        // including folds. Its input closure is included in `required_fields`.
        if plan.coverage != plan.execution_coverage {
            return Err(invalid(
                "execution Data identity changed; evidence is incomplete",
            ));
        }
        Ok(())
    }
    fn mine_preflight_inner(
        &self,
        request: &MineWorkflowRequest,
    ) -> Result<MineWorkflowPreflight, LabError> {
        let provider = self.mine_resolve_provider(request)?;
        let mut preflight = self.mine_preflight_resolved(request, provider.as_ref())?;
        self.mine_preflight_inputs(request, &mut preflight)?;
        Ok(preflight)
    }
    fn mine_resolve_provider(
        &self,
        request: &MineWorkflowRequest,
    ) -> Result<Option<MineProviderProfileV2>, LabError> {
        self.ensure_open()?;
        request.validate()?;
        request.discovery_requests[0]
            .provider
            .as_ref()
            .map(|selection| selection.load_profile().map_err(provider_error))
            .transpose()
    }
    fn mine_preflight_resolved(
        &self,
        request: &MineWorkflowRequest,
        provider: Option<&MineProviderProfileV2>,
    ) -> Result<MineWorkflowPreflight, LabError> {
        self.ensure_open()?;
        request.validate()?;
        if warehouse_state(self).and_then(|s| s.factor_research_profile.as_ref())
            != Some(&request.profile)
        {
            return Err(invalid("request must use the configured research profile"));
        }
        let store = warehouse_state(self)
            .and_then(|s| s.factor_warehouse.as_ref())
            .ok_or_else(|| invalid("configured warehouse required"))?;
        if request.max_directed_candidates > store.config().max_batch_candidates {
            return Err(resource(
                "directed candidate cap exceeds warehouse batch limit",
            ));
        }
        let mut peak = 0u64;
        let mut provider_count = 0u64;
        for fold in &request.discovery_requests {
            fold.request
                .validate_operators()
                .map_err(|reason| LabError::DependencyFailed {
                    task: "MineRun".into(),
                    reason,
                })?;
            scheduler::preflight_mine_data_fields(
                &fold.request,
                self.data_env_ref()
                    .ok_or_else(|| invalid("Data environment missing"))?,
            )?;
            let mut fold_peak = alfars_mine::mine_task_allocation_plan(&fold.request, None)
                .map_err(invalid)?
                .planned_peak_bytes;
            if let Some(profile) = provider {
                let prepared =
                    alfars_mine::provider::prepare_provider_request(&fold.request, profile)
                        .map_err(provider_error)?;
                fold_peak = fold_peak.max(prepared.planned_peak_bytes());
                provider_count = provider_count
                    .checked_add(profile.max_requests)
                    .ok_or_else(|| resource("provider count overflow"))?;
            }
            let stage = fold_peak
                .checked_mul(2)
                .and_then(|v| {
                    request
                        .max_cache_bytes
                        .checked_mul(2)
                        .and_then(|c| v.checked_add(c))
                })
                .and_then(|v| {
                    v.checked_add((store.config().max_batch_metadata_bytes as u64).checked_mul(4)?)
                })
                .ok_or_else(|| resource("stage allocation overflow"))?;
            peak = peak.max(stage);
        }
        // Data's coverage inspector has an explicit 64 MiB minimum. Checkpoint
        // bytes, decoded owners and encoding scratch have separate allowances.
        peak = peak.max(64 * 1024 * 1024);
        if peak > request.max_task_allocation_bytes {
            return Err(resource(format!(
                "planned peak {peak} exceeds task cap {}",
                request.max_task_allocation_bytes
            )));
        }
        Ok(MineWorkflowPreflight {
            planned_peak_bytes: peak,
            max_task_allocation_bytes: request.max_task_allocation_bytes,
            request_count: request.discovery_requests.len(),
            maximum_provider_requests: provider_count,
            maximum_directed_candidates: request.max_directed_candidates,
        })
    }
    fn mine_preflight_inputs(
        &self,
        request: &MineWorkflowRequest,
        preflight: &mut MineWorkflowPreflight,
    ) -> Result<PlannedInputs, LabError> {
        let cutoff_micros = self
            .epoch_cutoff()
            .ok_or_else(|| invalid("set a research cutoff before preflight or planning"))?
            .micros();
        let universe = load_universes_from_store(self.checkpoint_store())?
            .get(&request.profile.universe)
            .cloned()
            .ok_or_else(|| {
                invalid("define the profile's named historical universe before planning")
            })?;
        let mut required = BTreeMap::new();
        let env = &self
            .data_env_ref()
            .ok_or_else(|| invalid("Data environment missing"))?
            .env;
        let binding = env
            .market_input("CN", Frequency::D1)
            .map_err(|e| invalid(format!("market binding: {e:?}")))?;
        let dataset = env
            .registry
            .resolve(binding.dataset())
            .map_err(|e| invalid(format!("dataset: {e:?}")))?;
        let metadata = env
            .registry
            .panel_metadata(&dataset)
            .map_err(|e| invalid(format!("dataset metadata: {e:?}")))?;
        for field in &request.discovery_requests[0].request.fields {
            let decl = metadata
                .contract
                .fields
                .iter()
                .find(|d| d.name.as_str() == field)
                .ok_or_else(|| invalid("unknown discovery field"))?;
            required.insert(field.clone(), decl.unit.clone());
        }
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
        let coverage = env
            .daily_factor_coverage_as_of(
                &universe,
                &required,
                request.profile.window,
                request.max_task_allocation_bytes,
                Timestamp::from_micros(cutoff_micros),
            )
            .map_err(|e| scheduler::data_resource_error("Data coverage", e))?;
        let instruments = request.discovery_requests[0]
            .request
            .universe
            .iter()
            .copied()
            .map(alfars_core::ids::InstrumentId::new)
            .collect::<Vec<_>>();
        env.local_mine_symbols(&instruments, Some(&coverage))
            .map_err(|e| scheduler::data_resource_error("discovery universe", e))?;
        let members = coverage
            .days
            .iter()
            .try_fold(0usize, |sum, d| sum.checked_add(d.members))
            .ok_or_else(|| resource("membership count overflow"))?;
        let input_retained_bytes =
            alfars_data::legacy::research::factor_inputs::daily_factor_input_allocation(
                coverage.days.len(),
                coverage.symbols.len(),
                required.len(),
                members,
                request.max_task_allocation_bytes,
            )
            .map_err(|e| resource(format!("Data allocation: {e:?}")))?;
        let acquisition_peak = input_retained_bytes
            .checked_add(coverage.largest_partition_allocation_bytes)
            .and_then(|v| v.checked_add(64 * 1024 * 1024))
            .ok_or_else(|| resource("Data stage allocation overflow"))?;
        preflight.planned_peak_bytes = preflight.planned_peak_bytes.max(acquisition_peak);
        if preflight.planned_peak_bytes > request.max_task_allocation_bytes {
            return Err(resource(
                "Data inputs, partition, and metadata exceed total allocation cap",
            ));
        }
        Ok(PlannedInputs {
            required,
            coverage,
            input_retained_bytes,
        })
    }
    fn mine_plan_inner(
        &mut self,
        request: MineWorkflowRequest,
    ) -> Result<MineWorkflowStatus, LabError> {
        // Resolve once. A profile-file edit during planning cannot mix sources
        // or invalidate the resource calculation for later folds.
        let provider = self.mine_resolve_provider(&request)?;
        let mut preflight = self.mine_preflight_resolved(&request, provider.as_ref())?;
        let research = self
            .research_ctx()
            .ok_or_else(|| invalid("set a research cutoff before planning"))?;
        let cutoff_micros = self
            .epoch_cutoff()
            .ok_or_else(|| invalid("cutoff missing"))?
            .micros();
        let PlannedInputs {
            required,
            coverage,
            input_retained_bytes,
        } = self.mine_preflight_inputs(&request, &mut preflight)?;
        let execution_coverage = coverage.clone();
        let journal = self.mine_journal(request.max_task_allocation_bytes / 4)?;
        let mut folds = Vec::new();
        for (ordinal, entry) in request.discovery_requests.iter().enumerate() {
            let fingerprint = entry.request.deterministic_fingerprint().map_err(invalid)?;
            let data = self
                .data_env_mut()
                .ok_or_else(|| invalid("Data environment missing"))?;
            let train = local_mine_inputs::assemble_local_mine_phase(
                &entry.request,
                MinePhase::Train,
                &fingerprint,
                data,
                research,
                request.max_task_allocation_bytes / 2,
                Some(&coverage),
            )?;
            journal.put(&key("phase", &train.deterministic_fingerprint)?, &train)?;
            let train_owner = train.deterministic_fingerprint.clone();
            drop(train);
            let validation = local_mine_inputs::assemble_local_mine_phase(
                &entry.request,
                MinePhase::Validation,
                &fingerprint,
                data,
                research,
                request.max_task_allocation_bytes / 2,
                Some(&coverage),
            )?;
            journal.put(
                &key("phase", &validation.deterministic_fingerprint)?,
                &validation,
            )?;
            let seed_hash = hash(&(
                request.seed,
                ordinal,
                &fingerprint,
                &train_owner,
                &validation.deterministic_fingerprint,
            ))?;
            folds.push(FrozenFold {
                request: entry.request.clone(),
                provider: provider.clone(),
                train_owner,
                validation_owner: validation.deterministic_fingerprint,
                seed: u64::from_str_radix(&seed_hash[..16], 16)
                    .map_err(|e| invalid(e.to_string()))?,
            });
        }
        let plan = FrozenPlan {
            format_version: 2,
            request,
            folds,
            coverage,
            execution_coverage,
            required_fields: required,
            cutoff_micros,
            generation: self.epoch_generation(),
            source_build: alfars_core::provenance::source_build_id().into(),
            namespace: journal.store.config().research_namespace.clone(),
            warehouse_root: journal.store.config().root.to_string_lossy().into_owned(),
            preflight,
            input_retained_bytes,
        };
        self.mine_verify_data(&plan)?;
        let id = MineWorkflowId::parse(hash(&plan)?)?;
        let bytes = serde_json::to_vec(&plan).map_err(|e| invalid(e.to_string()))?;
        if bytes.len() > journal.store.config().max_batch_metadata_bytes {
            return Err(resource("plan exceeds warehouse metadata cap"));
        }
        journal.put(&key("plan", id.as_str())?, &plan)?;
        self.mine_status_inner(&id)
    }

    fn mine_status_inner(&self, id: &MineWorkflowId) -> Result<MineWorkflowStatus, LabError> {
        let (journal, plan, mut status) = self.mine_load(id)?;
        self.mine_provider_status(id, &plan, &journal, &mut status)?;
        if let Some(admission) = journal.read::<FrozenAdmission>(&key("admission", id.as_str())?)? {
            if let Some(batch) =
                onboarding::onboarding_publication_id(&journal.store, &admission.cohort.id)?
            {
                let empty_registry = empty_factor_registry();
                let registry = factor_registry_ref(self).unwrap_or(&empty_registry);
                factor_warehouse::reconstruct_factor_batch_report(
                    &journal.store,
                    registry,
                    &batch,
                )?;
                status.stage = MineWorkflowStage::Published;
                status.publication_id = Some(batch.as_str().into());
                status.directed_candidate_count = admission.request.candidates.len();
                status.incomplete = false;
                status.failure = None;
            } else if matches!(
                status.stage,
                MineWorkflowStage::Planned | MineWorkflowStage::Discovered
            ) {
                status.stage = MineWorkflowStage::Frozen;
            }
        }
        Ok(status)
    }
    fn mine_provider_status(
        &self,
        id: &MineWorkflowId,
        plan: &FrozenPlan,
        journal: &Journal,
        status: &mut MineWorkflowStatus,
    ) -> Result<(), LabError> {
        status.provider_requests_used = 0;
        for (ordinal, fold) in plan.folds.iter().enumerate() {
            if let Some(profile) = &fold.provider {
                let owner = hash(&(id, ordinal, fold))?;
                if let Some(checkpoint) = alfars_mine::provider::inspect_provider_checkpoint(
                    journal,
                    &owner,
                    &fold.request,
                    profile,
                )
                .map_err(provider_error)?
                {
                    status.provider_requests_used += 1;
                    if matches!(
                        checkpoint.state,
                        alfars_mine::provider::ProviderRequestStateV2::Running
                    ) {
                        status.stage = MineWorkflowStage::ReconciliationRequired;
                        status.incomplete = true;
                        status.failure = Some(format!(
                            "provider request {owner} has an uncertain outcome; reconciliation is required"
                        ));
                    }
                }
            }
        }
        Ok(())
    }
    fn mine_discover_inner_pub(
        &mut self,
        id: &MineWorkflowId,
        env_file: Option<&Path>,
    ) -> Result<MineWorkflowStatus, LabError> {
        let (journal, plan, mut status) = self.mine_load(id)?;
        let _lease = journal
            .store
            .checkpoint_lease(&key("workflow-lease", id.as_str())?)
            .map_err(AlfarsLab::research_persistence_error)?;
        if journal
            .read_bytes(&key("admission", id.as_str())?)?
            .is_some()
            || status.stage == MineWorkflowStage::Discovered
        {
            return self.mine_status_inner(id);
        }
        let result = self.mine_discover_inner(id, &plan, &journal, &mut status, env_file);
        if let Err(error) = result {
            status.stage = if matches!(error, LabError::AmbiguousExternalRequest { .. }) {
                MineWorkflowStage::ReconciliationRequired
            } else {
                MineWorkflowStage::Failed
            };
            status.incomplete = true;
            status.failure = Some(error.to_string());
            self.mine_provider_status(id, &plan, &journal, &mut status)?;
            journal.status(id, &status)?;
            return Err(error);
        }
        journal.status(id, &status)?;
        Ok(status)
    }
    fn mine_discover_inner(
        &mut self,
        id: &MineWorkflowId,
        plan: &FrozenPlan,
        journal: &Journal,
        status: &mut MineWorkflowStatus,
        env_file: Option<&Path>,
    ) -> Result<(), LabError> {
        self.mine_restore(plan)?;
        self.mine_verify_data(plan)?;
        status.stage = MineWorkflowStage::Discovering;
        status.failure = None;
        status.incomplete = plan.coverage.days.iter().any(|day| {
            !day.raw_available || !day.observations_available || !day.execution_available
        });
        status.completed_discovery_requests = 0;
        status.recommendation_count = 0;
        status.provider_requests_used = 0;
        journal.status(id, status)?;
        for (ordinal, fold) in plan.folds.iter().enumerate() {
            let result_key = key("fold-result", &format!("{}:{ordinal}", id.as_str()))?;
            let owner = hash(&(id, ordinal, fold))?;
            let existing: Option<FoldResult> = journal.read(&result_key)?;
            let result = if let Some(existing) = existing {
                existing
            } else {
                let train: MinePhaseInputRecord = journal
                    .read(&key("phase", &fold.train_owner)?)?
                    .ok_or_else(|| invalid("train owner missing"))?;
                let validation: MinePhaseInputRecord = journal
                    .read(&key("phase", &fold.validation_owner)?)?
                    .ok_or_else(|| invalid("validation owner missing"))?;
                train.validate().map_err(invalid)?;
                validation.validate().map_err(invalid)?;
                if train.deterministic_fingerprint != fold.train_owner
                    || validation.deterministic_fingerprint != fold.validation_owner
                {
                    return Err(invalid("phase identity mismatch"));
                }
                let registry = &self
                    .data_env_ref()
                    .ok_or_else(|| invalid("Data missing"))?
                    .env
                    .registry;
                let train = scheduler::mine_phase_evaluator(&train, registry)?
                    .with_cache_budget(plan.request.max_cache_bytes)
                    .map_err(|e| resource(format!("train cache: {e:?}")))?;
                let validation = scheduler::mine_phase_evaluator(&validation, registry)?
                    .with_cache_budget(plan.request.max_cache_bytes)
                    .map_err(|e| resource(format!("validation cache: {e:?}")))?;
                let (
                    candidates,
                    recommendations,
                    train_evaluations,
                    validation_evaluations,
                    provider_source,
                ) = if let Some(profile) = &fold.provider {
                    let prepared =
                        alfars_mine::provider::prepare_provider_request(&fold.request, profile)
                            .map_err(provider_error)?;
                    if prepared.checkpoint_byte_cap() > journal.cap {
                        return Err(resource("provider checkpoint exceeds workflow grant"));
                    }
                    let source = alfars_mine::provider::complete_provider_request(
                        journal,
                        &owner,
                        &fold.request,
                        &prepared,
                        env_file,
                    )
                    .map_err(provider_error)?;
                    let result = alfars_mine::run_external_search(
                        &fold.request,
                        alfars_mine::provider::accepted_provider_candidates(&source),
                        &train,
                        &validation,
                    )
                    .map_err(|e| invalid(format!("external candidate evaluation: {e:?}")))?;
                    (
                        result.candidates,
                        result.recommendations,
                        result.train_evaluations,
                        result.validation_evaluations,
                        Some(source),
                    )
                } else {
                    let result = alfars_mine::run_gp_search(
                        &owner,
                        &fold.request,
                        fold.seed,
                        Box::new(train),
                        &validation,
                    )
                    .map_err(|e| invalid(format!("GP evaluation: {e:?}")))?;
                    (
                        result.candidates,
                        result.recommendations,
                        result.train_evaluations,
                        result.validation_evaluations,
                        None,
                    )
                };
                let result = FoldResult {
                    format_version: 2,
                    workflow_id: id.clone(),
                    ordinal,
                    fold_fingerprint: hash(fold)?,
                    candidates,
                    recommendations,
                    train_evaluations,
                    validation_evaluations,
                    provider_source,
                };
                journal.put(&result_key, &result)?;
                #[cfg(test)]
                check_local_mine_fault(id, MineWorkflowStage::Discovering)?;
                result
            };
            if result.format_version != 2
                || result.workflow_id != *id
                || result.ordinal != ordinal
                || result.fold_fingerprint != hash(fold)?
                || result
                    .train_evaluations
                    .checked_add(result.validation_evaluations)
                    .is_none_or(|n| n > fold.request.budget)
            {
                return Err(invalid("completed fold owner mismatch"));
            }
            match (&fold.provider, &result.provider_source) {
                (Some(profile), Some(source)) => {
                    // Only a durable completed source is eligible for reuse.
                    // Missing checkpoints must never cause a network call here.
                    alfars_mine::provider::verify_completed_provider_source(
                        journal,
                        &owner,
                        &fold.request,
                        profile,
                        source,
                    )
                    .map_err(provider_error)?;
                }
                (None, None) => {}
                _ => {
                    return Err(invalid(
                        "fold source kind differs from frozen provider selection",
                    ));
                }
            }
            status.completed_discovery_requests += 1;
            status.recommendation_count += result.recommendations.len();
            // Exact count from completed durable owners; the running attempt is
            // counted before send above and is never an evaluation budget.
            self.mine_provider_status(id, plan, journal, status)?;
            journal.status(id, status)?;
        }
        status.stage = MineWorkflowStage::Discovered;
        Ok(())
    }

    fn mine_resume_inner(
        &mut self,
        id: &MineWorkflowId,
        env_file: Option<&Path>,
    ) -> Result<MineWorkflowStatus, LabError> {
        let (journal, _, _) = self.mine_load(id)?;
        if journal
            .read_bytes(&key("admission", id.as_str())?)?
            .is_some()
        {
            self.mine_evaluate(id, false)
        } else {
            self.mine_discover_inner_pub(id, env_file)
        }
    }
    fn mine_freeze_and_evaluate_inner(
        &mut self,
        id: &MineWorkflowId,
    ) -> Result<MineWorkflowStatus, LabError> {
        self.mine_evaluate(id, true)
    }
    fn mine_evaluate(
        &mut self,
        id: &MineWorkflowId,
        allow_freeze: bool,
    ) -> Result<MineWorkflowStatus, LabError> {
        let (journal, plan, mut status) = self.mine_load(id)?;
        let _lease = journal
            .store
            .checkpoint_lease(&key("workflow-lease", id.as_str())?)
            .map_err(AlfarsLab::research_persistence_error)?;
        let recovered = self.mine_status_inner(id)?;
        if recovered.stage == MineWorkflowStage::Published {
            journal.status(id, &recovered)?;
            return Ok(recovered);
        }
        let result = self.mine_evaluate_inner(id, &plan, &journal, &mut status, allow_freeze);
        // Drop the Data source lease on success AND every failure, including
        // failed publication. Namespace handles may outlive this operation.
        clear_onboarding_inputs(self);
        match result {
            Ok(()) => {
                journal.status(id, &status)?;
                Ok(status)
            }
            Err(error) => {
                status.stage = MineWorkflowStage::Failed;
                status.incomplete = true;
                status.failure = Some(error.to_string());
                journal.status(id, &status)?;
                Err(error)
            }
        }
    }
    fn mine_evaluate_inner(
        &mut self,
        id: &MineWorkflowId,
        plan: &FrozenPlan,
        journal: &Journal,
        status: &mut MineWorkflowStatus,
        allow_freeze: bool,
    ) -> Result<(), LabError> {
        self.mine_restore(plan)?;
        let admission_key = key("admission", id.as_str())?;
        let existing: Option<FrozenAdmission> = journal.read(&admission_key)?;
        if existing.is_none()
            && (!allow_freeze || status.completed_discovery_requests != plan.folds.len())
        {
            return Err(invalid("explicit freeze requires completed discovery"));
        }
        self.mine_verify_data(plan)?;
        if plan.coverage.days.iter().any(|d| !d.raw_available)
            || plan
                .execution_coverage
                .days
                .iter()
                .any(|d| !d.observations_available || !d.execution_available)
        {
            return Err(invalid(
                "frozen Data coverage is incomplete; admission cannot proceed",
            ));
        }
        let available = plan
            .request
            .max_task_allocation_bytes
            .checked_sub(plan.input_retained_bytes)
            .and_then(|v| v.checked_sub(64 * 1024 * 1024))
            .ok_or_else(|| resource("retained inputs and metadata exhaust task cap"))?;
        let admission = if let Some(existing) = existing {
            existing
        } else {
            let mut definitions = BTreeMap::new();
            for ordinal in 0..plan.folds.len() {
                let result: FoldResult = journal
                    .read(&key("fold-result", &format!("{}:{ordinal}", id.as_str()))?)?
                    .ok_or_else(|| invalid("completed fold missing"))?;
                if result.workflow_id != *id
                    || result.ordinal != ordinal
                    || result.fold_fingerprint != hash(&plan.folds[ordinal])?
                {
                    return Err(invalid("recommendation source mismatch"));
                }
                let owner = hash(&result)?;
                for (_, expression, _) in alfars_mine::resolve_recommended_expressions(
                    &result.candidates,
                    &result.recommendations,
                )
                .map_err(|_| {
                    invalid("recommended Mine expression has no source-expression owner")
                })? {
                    insert_directed_definition(
                        &mut definitions,
                        expression,
                        &owner,
                        &plan.request.profile.market,
                    )?;
                }
            }
            let directed =
                expand_directed_definitions(definitions, plan.request.max_directed_candidates)?;
            if directed.is_empty() {
                return Err(invalid("complete recommendation union is empty"));
            }
            let env = &self
                .data_env_ref()
                .ok_or_else(|| invalid("Data missing"))?
                .env;
            let dataset = env
                .market_input("CN", Frequency::D1)
                .map_err(|e| invalid(format!("market binding: {e:?}")))?
                .dataset();
            let dataset = env
                .registry
                .resolve(dataset)
                .map_err(|e| invalid(format!("dataset: {e:?}")))?;
            let candidates = directed
                .into_iter()
                .map(|c| FactorCandidateSpec {
                    name: format!("local-mine-{}-{:?}", c.definition_id, c.direction),
                    tags: vec!["local-mine".into()],
                    expression: c.expression,
                    evidence: alfars_expr::legacy::registry::GateEvidence {
                        definition_doc: "CR-190 local mining".into(),
                        inspection_report: format!("mine-source:{}", c.source_owner_id),
                        code_id: alfars_core::provenance::source_build_id().into(),
                        dependency_data: vec![dataset],
                        version: "local-mine-v2".into(),
                        author: plan.request.profile.actor.clone(),
                    },
                    market: plan.request.profile.market.clone(),
                    universe: plan.request.profile.universe.clone(),
                    direction: c.direction,
                    supersedes: None,
                    revision_reason: None,
                })
                .collect();
            let mut request = self.default_factor_batch_request(
                candidates,
                None,
                Some(format!("Local mining workflow {}", id.as_str())),
            )?;
            request.max_task_allocation_bytes = request.max_task_allocation_bytes.min(available);
            let cohort = research::freeze_local_mine_cohort(
                self,
                &request,
                journal.context.attempted_at_micros,
                id.as_str(),
            )?;
            let admission = FrozenAdmission {
                format_version: 2,
                workflow_id: id.clone(),
                request,
                cohort,
            };
            journal.put(&admission_key, &admission)?;
            admission
        };
        if admission.format_version != 2
            || admission.workflow_id != *id
            || admission.request.max_task_allocation_bytes > available
        {
            return Err(resource(
                "frozen admission identity or live allocation grant differs",
            ));
        }
        let expected = research::freeze_local_mine_cohort(
            self,
            &admission.request,
            admission.cohort.submitted_at_micros,
            id.as_str(),
        )?;
        if expected != admission.cohort {
            return Err(invalid("family predecessor or policy changed since freeze"));
        }
        status.stage = MineWorkflowStage::Frozen;
        status.directed_candidate_count = admission.request.candidates.len();
        status.incomplete = false;
        status.failure = None;
        journal.status(id, status)?;
        // The complete directed roster and exact cohort are durable before
        // materializing any holdout panel, return label, factor or statistic.
        #[cfg(test)]
        check_local_mine_fault(id, MineWorkflowStage::Frozen)?;
        clear_onboarding_inputs(self);
        let research_ctx = self
            .research_ctx()
            .ok_or_else(|| invalid("cutoff absent"))?;
        let (as_of, visibility) = scheduler::research_panel_query(research_ctx)?;
        let env = &mut self
            .data_env_mut()
            .ok_or_else(|| invalid("Data missing"))?
            .env;
        let inputs = env
            .materialize_daily_factor_inputs(
                &plan.coverage,
                &plan.required_fields,
                plan.request.profile.window,
                as_of,
                &visibility,
                plan.request.max_task_allocation_bytes,
            )
            .map_err(|e| scheduler::data_resource_error("frozen Data acquisition", e))?;
        if inputs.retained_allocation_bytes > plan.input_retained_bytes {
            return Err(resource(
                "Data acquisition exceeds its frozen retained-input grant",
            ));
        }
        inputs
            .validate_execution_prices(env, plan.request.profile.window)
            .map_err(|e| scheduler::data_resource_error("execution prices", e))?;
        let inputs = Arc::new(inputs);
        set_onboarding_inputs(
            self,
            id.as_str().into(),
            inputs,
            plan.request.profile.window,
        )?;
        self.set_data_range(plan.request.profile.window)?;
        status.stage = MineWorkflowStage::Evaluating;
        journal.status(id, status)?;
        #[cfg(test)]
        check_local_mine_fault(id, MineWorkflowStage::Evaluating)?;
        research::run_factor_batch_with_frozen_cohort(
            self,
            &[
                serde_json::to_string(&FactorBatchTaskRequest::TestCohort(Box::new(
                    admission.request.clone(),
                )))
                .map_err(|e| invalid(e.to_string()))?,
                admission.cohort.submitted_at_micros.to_string(),
                id.as_str().into(),
            ],
            Some(&admission.cohort),
        )?;
        let batch = onboarding::onboarding_publication_id(&journal.store, &admission.cohort.id)?
            .ok_or_else(|| invalid("publication did not return a committed cohort"))?;
        let empty_registry = empty_factor_registry();
        let registry = factor_registry_ref(self).unwrap_or(&empty_registry);
        factor_warehouse::reconstruct_factor_batch_report(&journal.store, registry, &batch)?;
        #[cfg(test)]
        check_local_mine_fault(id, MineWorkflowStage::Published)?;
        status.stage = MineWorkflowStage::Published;
        status.publication_id = Some(batch.as_str().into());
        Ok(())
    }
}
