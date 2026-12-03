//! Expression mining service (L2-P4; cr-l2-010 A-21~A-28).
//!
//! Source-agnostic: GP / external model (LLM) / manual candidates flow through
//! the same governance pipeline.

#![cfg_attr(not(test), deny(clippy::unwrap_used))]

mod distributed;
mod execution;
pub mod gp;
#[cfg(all(feature = "gpu", test))]
mod gpu_similarity;
pub mod grammar;
pub mod llm;
pub mod panel;
pub mod provider;
pub mod run;
pub mod source;

pub use distributed::DistributedMineDiscoveryPayload;
pub use distributed::{DistributedMineCheckpoint, validate_distributed_mine_result};
pub use execution::{gp_execution_decl, run_external_search, run_gp_search};
pub use gp::GpSourceConfig;
pub use grammar::validate_against_grammar;
pub use panel::PanelFitnessEvaluator;
pub use provider::{
    MineProviderProfileV2, MineProviderThinking, MineProviderTransport, ProviderSourceBatchV2,
};
pub use run::mine_task_allocation_plan;
pub use run::{
    MineCandidateScore, MineEquivalenceDisposition, MineEquivalenceEvidence,
    MineExternalCandidateDisposition, MineExternalCandidateEvidence,
    MineExternalCandidateRejection, MineExternalCompletionDecl, MineExternalModelDecl,
    MineExternalRequestCheckpoint, MineExternalRequestPlan, MineExternalRequestState,
    MineExternalSourceBatch, MineExternalSourceId, MineGpExecutionDecl, MineInputCheckpoint,
    MinePhase, MinePhaseInputRecord, MineRunRecord, MineRunRequest, MineRunSourceDecl,
    MineScoreEvidence, MineScoreRejection, MineSourcePlanDecl,
};

use std::cell::RefCell;
use std::collections::HashMap;

use sha2::{Digest, Sha256};

use alfars_audit::{DecisionEventId, FactorDecisionEvent};
use alfars_core::temporal::{Duration, Frequency, Timestamp};
use alfars_data::{DataVersion, QualityMark};
use alfars_expr::registry::{
    CoverageDecl, FactorContract, GateEvidence, MarketParamsDecl, PremiseDecl,
};
use alfars_expr::{
    CheckedExpr, CheckedFactorContract, CheckedFactorReleaseInput, CsPipelineDecl, Expr,
    ExprRegistryHandle, FactorCandidate, FactorCandidateId, FactorDefinitionId, FactorDirection,
    FactorEvaluationId, FactorFreshness, FactorLifecycle, FactorReleaseDependency, FactorReleaseId,
    OperatorRegistry, RevisionReason, UniverseSelectionDecl, parse_checked_program,
};
use alfars_persistence::{
    FactorWarehouseView, FamilyQueryIndexKind, FamilyQueryIndexValue, PersistenceStore,
    WarehouseBatchId, WarehouseEntityKind, WarehouseForeignId,
};

use source::SourceStateInner;

// ---------------------------------------------------------------------------
// Core handles and tasks
// ---------------------------------------------------------------------------

/// Safety contract (documented unsafe): `MineEngine` must not outlive the
/// `FitnessEvaluator` reference passed to `new`; lab assembly guarantees this
/// (same borrow semantics a lifetime would express, frozen constructor shape).
pub struct MineEngine {
    /// Frozen constructor contract field; consumed by the platform-registry
    /// consistency seam at lab/integration wiring (cr-l2-010 §0).
    #[allow(dead_code)]
    expr_registry: ExprRegistryHandle,
    evaluator: *const dyn CheckedFitnessEvaluator,
    sources: RefCell<Vec<Box<dyn ExprSource>>>,
    tasks: RefCell<HashMap<String, MineTask>>,
}

impl MineEngine {
    pub fn new(
        expr_registry: ExprRegistryHandle,
        _persistence: &PersistenceStore,
        evaluator: &dyn CheckedFitnessEvaluator,
        sources: Vec<Box<dyn ExprSource>>,
    ) -> Self {
        // SAFETY: DEBT-UNSAFE — `MineEngine` must not outlive the evaluator
        // reference; the legacy constructor shape cannot carry a lifetime, so
        // the reference is erased to a raw pointer for the owning session.
        #[allow(unsafe_code)]
        let evaluator = unsafe {
            std::mem::transmute::<&dyn CheckedFitnessEvaluator, &'static dyn CheckedFitnessEvaluator>(
                evaluator,
            ) as *const dyn CheckedFitnessEvaluator
        };
        Self {
            expr_registry,
            evaluator,
            sources: RefCell::new(sources),
            tasks: RefCell::new(HashMap::new()),
        }
    }

    pub fn run(&self, task: &MineTask) -> Result<MineOutput, MineError> {
        let expected = fingerprint_of(task);
        if expected != task.fingerprint {
            return Err(MineError::TaskFingerprintMismatch);
        }
        three_window_cutoff_check(&task.window)?;
        // Session task shelf (A-27): resume reacquires the task by id; the
        // cross-session path stays a lab/persistence seam.
        self.tasks
            .borrow_mut()
            .insert(task.task_id.clone(), task.clone());
        self.run_from(task, None)
    }

    pub fn resume(&self, checkpoint: &MineCheckpoint) -> Result<MineOutput, MineError> {
        let task = self
            .tasks
            .borrow()
            .get(&checkpoint.task_id)
            .cloned()
            .ok_or(MineError::CheckpointInvalid)?;
        for s in self.sources.borrow_mut().iter_mut() {
            s.resume(&checkpoint.source_state)?;
        }
        self.run_from(&task, Some(checkpoint))
    }

    pub fn land(&self, candidate: &CheckedMineCandidate) -> Result<LandingDecl, MineError> {
        // No bypass: landing requires mine/prod value pairs for dual-engine
        // compare; those are supplied by lab assembly (seam, cr-l2-010 A-26).
        let _ = candidate;
        Err(MineError::LandingGateRejected)
    }

    fn run_from(
        &self,
        task: &MineTask,
        checkpoint: Option<&MineCheckpoint>,
    ) -> Result<MineOutput, MineError> {
        let registry = OperatorRegistry::platform();
        let seed = source::simple_hash(&fingerprint_of(task));
        let mut budget = task.budget.clone();
        let mut results = Vec::new();
        let mut provenance = Vec::new();
        let mut used_batches = 0usize;
        let mut pool = FactorPool::new(4096);
        let at = Timestamp(0);
        let mut last_checkpoint: Option<MineCheckpoint> = checkpoint.cloned();
        let mut cost_total = 0.0f64;

        for source in self.sources.borrow_mut().iter_mut() {
            loop {
                if budget
                    .max_batches
                    .map(|m| used_batches >= m)
                    .unwrap_or(false)
                {
                    break;
                }
                let ctx = SourceCtx {
                    seed,
                    budget: budget.clone(),
                };
                let candidates = source.next_candidates(&ctx)?;
                if candidates.is_empty() {
                    break;
                }
                for c in candidates {
                    let mut checked = match check_candidate_expression_platform(c, &registry) {
                        Ok(candidate) => candidate,
                        Err(_) => continue,
                    };
                    // SAFETY: DEBT-UNSAFE — `self.evaluator` remains valid for
                    // the lifetime of this `MineEngine` per `MineEngine::new`.
                    #[allow(unsafe_code)]
                    let fitness = unsafe { (&*self.evaluator).fitness(checked.expression())? };
                    let complexity = Complexity {
                        node_count: checked.expression().structural().unique_nodes(),
                        free_param_count: 0,
                        unique_column_count: checked.expression().referenced_fields().len(),
                    };
                    checked.fitness = Some(MultiObjectiveFitness(vec![fitness]));
                    checked.complexity = Some(complexity.clone());
                    let admission = pool.try_admit(&checked);
                    checked.admission = Some(admission.clone());
                    let result = CandidateResult {
                        expression: checked.generated.expression.clone(),
                        source: checked.generated.provenance.clone(),
                        fitness: MultiObjectiveFitness(vec![fitness]),
                        complexity,
                        admission,
                        landing: None,
                    };
                    provenance.push(checked.generated.provenance.clone());
                    results.push(result);
                    budget.used_requests += 1;
                    budget.used_core_hours += 0.001;
                    cost_total += 0.001;
                }
                // Batch accounting (A-21.3): used_batches counts source
                // batches, not candidates; checkpoints every K=10 batches.
                used_batches += 1;
                budget.used_batches += 1;
                if used_batches.is_multiple_of(10) {
                    last_checkpoint = Some(MineCheckpoint {
                        task_id: task.task_id.clone(),
                        source_state: source.snapshot(),
                        at,
                    });
                }
            }
        }
        let budget_used = budget;
        Ok(MineOutput {
            task_id: task.task_id.clone(),
            results,
            provenance,
            checkpoint: last_checkpoint,
            budget_used,
            cost_recalc: Some(CostRecalc {
                factor: task.task_id.clone(),
                estimated_cost_core_hours: cost_total,
                allocated_budget: task.budget.core_hours.unwrap_or(0.0),
                ratio: if task.budget.core_hours.unwrap_or(0.0) > 0.0 {
                    cost_total / task.budget.core_hours.unwrap_or(0.0)
                } else {
                    0.0
                },
                at,
            }),
            at,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MineTask {
    pub task_id: String,
    pub target: MineTarget,
    pub window: ThreeWindowDecl,
    pub source: ExprSourceConfig,
    pub budget: ResourceBudget,
    pub fingerprint: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MineTarget {
    pub market: String,
    pub asset_class: String,
    pub frequency: Frequency,
    pub goal: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MineOutput {
    pub task_id: String,
    pub results: Vec<CandidateResult>,
    pub provenance: Vec<SourceProvenance>,
    pub checkpoint: Option<MineCheckpoint>,
    pub budget_used: ResourceBudget,
    pub cost_recalc: Option<CostRecalc>,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CandidateResult {
    pub expression: String,
    pub source: SourceProvenance,
    pub fitness: MultiObjectiveFitness,
    pub complexity: Complexity,
    pub admission: AdmissionResult,
    pub landing: Option<LandingDecl>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum MineError {
    TaskFingerprintMismatch,
    CutoffViolation,
    BudgetExceeded,
    LandingGateRejected,
    CheckpointInvalid,
    SourceUnavailable,
    DependencyFailed,
    WarehouseAdmissionRejected,
    WarehouseIntegrity,
    DistributedContractViolation,
    StaleCheckpoint,
    Internal,
}

// ---------------------------------------------------------------------------
// Expression sources
// ---------------------------------------------------------------------------

pub trait ExprSource {
    fn next_candidates(&mut self, ctx: &SourceCtx) -> Result<Vec<CandidateExpr>, MineError>;
    fn snapshot(&self) -> SourceState;
    fn resume(&mut self, state: &SourceState) -> Result<(), MineError>;
}

#[derive(Debug, Clone, PartialEq)]
pub struct CandidateExpr {
    pub expression: String,
    pub provenance: SourceProvenance,
    pub metadata: Vec<(String, String)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CheckedMineCandidate {
    generated: CandidateExpr,
    expression: CheckedExpr,
    fitness: Option<MultiObjectiveFitness>,
    complexity: Option<Complexity>,
    admission: Option<AdmissionResult>,
}

impl CheckedMineCandidate {
    pub fn generated(&self) -> &CandidateExpr {
        &self.generated
    }

    pub fn expression(&self) -> &CheckedExpr {
        &self.expression
    }

    pub fn fitness(&self) -> Option<&MultiObjectiveFitness> {
        self.fitness.as_ref()
    }

    pub fn complexity(&self) -> Option<&Complexity> {
        self.complexity.as_ref()
    }

    pub fn admission(&self) -> Option<&AdmissionResult> {
        self.admission.as_ref()
    }
}

pub fn check_candidate_expression(
    candidate: CandidateExpr,
    grammar: &ExprGrammar,
    operators: &OperatorRegistry,
) -> Result<CheckedMineCandidate, MineError> {
    let expression = alfars_expr::parse_checked_expression(&candidate.expression, operators)
        .map_err(|_| MineError::Internal)?;
    validate_checked_grammar(&expression, grammar)?;
    Ok(CheckedMineCandidate {
        generated: candidate,
        expression,
        fitness: None,
        complexity: None,
        admission: None,
    })
}

fn check_candidate_expression_platform(
    candidate: CandidateExpr,
    operators: &OperatorRegistry,
) -> Result<CheckedMineCandidate, MineError> {
    let expression = alfars_expr::parse_checked_expression(&candidate.expression, operators)
        .map_err(|_| MineError::Internal)?;
    Ok(CheckedMineCandidate {
        generated: candidate,
        expression,
        fitness: None,
        complexity: None,
        admission: None,
    })
}

fn validate_checked_grammar(
    expression: &CheckedExpr,
    grammar: &ExprGrammar,
) -> Result<(), MineError> {
    if expression
        .operator_construction_closure()
        .iter()
        .any(|entry| {
            !grammar
                .operators
                .iter()
                .any(|name| name == &entry.operator().0)
        })
    {
        return Err(MineError::Internal);
    }
    if expression.referenced_fields().iter().any(|field| {
        let (_, name) = alfars_expr::ast::split_field(field.as_str());
        !grammar.terminals.iter().any(|terminal| terminal == name)
    }) {
        return Err(MineError::Internal);
    }
    if grammar
        .max_depth
        .is_some_and(|limit| expression.structural().maximum_depth() > limit)
    {
        return Err(MineError::Internal);
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
pub struct MineAdmissionEvidence {
    pub candidate_id: FactorCandidateId,
    pub definition_id: FactorDefinitionId,
    pub evaluation_id: FactorEvaluationId,
    pub release_id: FactorReleaseId,
    pub source_declaration_fingerprint: String,
    pub lifecycle: FactorLifecycle,
    pub freshness: FactorFreshness,
    pub decision_event_id: DecisionEventId,
    pub warehouse_batch_id: WarehouseBatchId,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MineCandidateDeclaration {
    pub generated: CandidateExpr,
    pub canonical_name: String,
    pub sorted_tags: Vec<String>,
    pub output_frequency: Frequency,
    pub cs_pipeline: Option<CsPipelineDecl>,
    pub market_params: MarketParamsDecl,
    pub universe: UniverseSelectionDecl,
    pub direction: FactorDirection,
    pub dependencies: Vec<FactorReleaseDependency>,
    pub coverage: CoverageDecl,
    pub premise: PremiseDecl,
    pub evidence: GateEvidence,
    pub revision: u64,
    pub supersedes: Option<FactorReleaseId>,
    pub revision_reason: Option<RevisionReason>,
    pub source_declaration_fingerprint: String,
}

pub fn require_mine_admission(
    candidate: &MineCandidateDeclaration,
    evidence: &MineAdmissionEvidence,
    warehouse: &FactorWarehouseView,
) -> Result<(), MineError> {
    let (input, derived_candidate, source_fingerprint) = derive_mine_declaration(candidate)?;
    if candidate.source_declaration_fingerprint != source_fingerprint
        || evidence.source_declaration_fingerprint != source_fingerprint
        || evidence.candidate_id != derived_candidate.id
        || evidence.definition_id != input.definition().id
        || evidence.evaluation_id != input.release().evaluation_id
        || evidence.release_id != input.release().id
    {
        return Err(MineError::WarehouseIntegrity);
    }
    if evidence.lifecycle != FactorLifecycle::Registered
        || evidence.freshness != FactorFreshness::Valid
    {
        return Err(MineError::WarehouseAdmissionRejected);
    }
    let release = WarehouseForeignId::parse(evidence.release_id.as_str().to_string())
        .map_err(|_| MineError::WarehouseIntegrity)?;
    let mut alias_key = evidence.release_id.as_str().as_bytes().to_vec();
    alias_key.extend_from_slice(evidence.candidate_id.as_str().as_bytes());
    let alias = warehouse
        .lookup_family_index(
            &warehouse.head().family_id,
            FamilyQueryIndexKind::CandidateAliases,
            &alias_key,
        )
        .map_err(|_| MineError::WarehouseIntegrity)?
        .ok_or(MineError::WarehouseIntegrity)?;
    let FamilyQueryIndexValue::ImmutableRow {
        entity_kind,
        entity_id,
        ..
    } = FamilyQueryIndexValue::decode(&alias.value).map_err(|_| MineError::WarehouseIntegrity)?
    else {
        return Err(MineError::WarehouseIntegrity);
    };
    if entity_kind != WarehouseEntityKind::CandidateAlias
        || entity_id != evidence.candidate_id.as_str()
    {
        return Err(MineError::WarehouseIntegrity);
    }
    let row = warehouse
        .current_release_decision_row(&release)
        .map_err(|_| MineError::WarehouseIntegrity)?
        .ok_or(MineError::WarehouseAdmissionRejected)?;
    let event = FactorDecisionEvent::decode_canonical(&row.payload)
        .map_err(|_| MineError::WarehouseIntegrity)?;
    let publication =
        WarehouseBatchId::parse(row.publication_id).map_err(|_| MineError::WarehouseIntegrity)?;
    if event.id != evidence.decision_event_id
        || publication != evidence.warehouse_batch_id
        || event.release_id != evidence.release_id
        || event.to_lifecycle != FactorLifecycle::Registered
        || event.to_freshness != FactorFreshness::Valid
    {
        return Err(MineError::WarehouseIntegrity);
    }
    Ok(())
}

fn derive_mine_declaration(
    candidate: &MineCandidateDeclaration,
) -> Result<(CheckedFactorReleaseInput, FactorCandidate, String), MineError> {
    let operators = OperatorRegistry::platform();
    let expression = parse_checked_program(&candidate.generated.expression, &operators)
        .map_err(|_| MineError::WarehouseIntegrity)?;
    if expression.root_frequency() != candidate.output_frequency {
        return Err(MineError::WarehouseIntegrity);
    }
    let operator_refs = expression
        .operator_construction_closure()
        .iter()
        .map(|entry| entry.operator().clone())
        .collect();
    let raw_contract = FactorContract {
        id: alfars_expr::registry::FactorId::unassigned(),
        expression: expression.into_normalized(),
        output_freq: candidate.output_frequency,
        market_params: candidate.market_params.clone(),
        coverage: candidate.coverage.clone(),
        premise: candidate.premise.clone(),
        dependencies: Vec::new(),
        cs_pipeline: candidate.cs_pipeline.clone(),
        operator_refs,
    };
    let contract = CheckedFactorContract::check(raw_contract, &operators)
        .map_err(|_| MineError::WarehouseIntegrity)?;
    let input = CheckedFactorReleaseInput::derive(
        contract,
        candidate.universe.clone(),
        candidate.direction,
        candidate.dependencies.clone(),
        candidate.evidence.clone(),
        candidate.revision,
        candidate.supersedes.clone(),
        candidate.revision_reason,
        &operators,
    )
    .map_err(|_| MineError::WarehouseIntegrity)?;
    let presentation = FactorCandidate::derive(
        input.release().id.clone(),
        candidate.canonical_name.clone(),
        candidate.sorted_tags.clone(),
    )
    .map_err(|_| MineError::WarehouseIntegrity)?;
    if presentation.canonical_name != candidate.canonical_name
        || presentation.sorted_tags != candidate.sorted_tags
    {
        return Err(MineError::WarehouseIntegrity);
    }
    let fingerprint =
        mine_source_declaration_fingerprint(candidate, &input, &presentation, &operators)?;
    Ok((input, presentation, fingerprint))
}

fn mine_source_declaration_fingerprint(
    declaration: &MineCandidateDeclaration,
    input: &CheckedFactorReleaseInput,
    candidate: &FactorCandidate,
    operators: &OperatorRegistry,
) -> Result<String, MineError> {
    let mut metadata = declaration.generated.metadata.clone();
    metadata
        .sort_unstable_by(|left, right| left.0.cmp(&right.0).then_with(|| left.1.cmp(&right.1)));
    if metadata.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(MineError::WarehouseIntegrity);
    }
    let mut hash = Sha256::new();
    hash.update(b"alfars.mine-source-declaration\0");
    update_mine_bytes(&mut hash, declaration.generated.expression.as_bytes());
    hash.update([match declaration.generated.provenance.source {
        SourceKind::Gp => 1,
        SourceKind::ExternalModel => 2,
        SourceKind::Manual => 3,
    }]);
    update_mine_bytes(
        &mut hash,
        declaration.generated.provenance.request_id.as_bytes(),
    );
    update_mine_option(
        &mut hash,
        declaration.generated.provenance.model_version.as_deref(),
    );
    update_mine_option(
        &mut hash,
        declaration.generated.provenance.prompt_hash.as_deref(),
    );
    hash.update(declaration.generated.provenance.at.0.to_be_bytes());
    hash.update((metadata.len() as u64).to_be_bytes());
    for (key, value) in metadata {
        update_mine_bytes(&mut hash, key.as_bytes());
        update_mine_bytes(&mut hash, value.as_bytes());
    }
    update_mine_bytes(&mut hash, candidate.id.as_str().as_bytes());
    let input_bytes = input
        .encode_canonical(operators)
        .map_err(|_| MineError::WarehouseIntegrity)?;
    update_mine_bytes(&mut hash, &input_bytes);
    Ok(format!("{:x}", hash.finalize()))
}

fn update_mine_bytes(hash: &mut Sha256, bytes: &[u8]) {
    hash.update((bytes.len() as u64).to_be_bytes());
    hash.update(bytes);
}

fn update_mine_option(hash: &mut Sha256, value: Option<&str>) {
    match value {
        Some(value) => {
            hash.update([1]);
            update_mine_bytes(hash, value.as_bytes());
        }
        None => hash.update([0]),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ExprSourceConfig {
    Gp(GpSourceConfig),
    ExternalModel(ExternalModelSourceConfig),
    Manual,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExternalModelSourceConfig {
    pub provider: String,
    pub model: String,
    pub request_template: String,
    pub max_candidates: usize,
    pub timeout: Duration,
    pub temperature: f64,
    pub max_tokens: usize,
    /// OpenAI-compatible endpoint base, user-provided (cr-041 v6).
    pub base_url: String,
    /// `.env` credential variable name, user-provided (cr-041 v6; the key
    /// itself is only ever read from the environment, never from config).
    pub api_key_env: String,
    pub auth_id: Option<alfars_audit::ApprovalId>,
}

impl ExternalModelSourceConfig {
    pub fn new(
        provider: String,
        model: String,
        request_template: String,
        base_url: String,
        api_key_env: String,
    ) -> Self {
        Self {
            provider,
            model,
            request_template,
            max_candidates: 16,
            timeout: Duration::from_micros(60_000_000),
            temperature: 0.7,
            max_tokens: 1024,
            base_url,
            api_key_env,
            auth_id: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SourceKind {
    Gp,
    ExternalModel,
    Manual,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceProvenance {
    pub source: SourceKind,
    pub request_id: String,
    pub model_version: Option<String>,
    pub prompt_hash: Option<String>,
    pub at: Timestamp,
}

pub struct SourceCtx {
    pub seed: u64,
    pub budget: ResourceBudget,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SourceState {
    pub inner: SourceStateInner,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExprGrammar {
    pub operators: Vec<String>,
    pub terminals: Vec<String>,
    pub max_depth: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FactorContractId(pub u64);

// ---------------------------------------------------------------------------
// Windows, fitness, budgets
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct ThreeWindowDecl {
    pub train: alfars_core::temporal::DateRange,
    pub validation: alfars_core::temporal::DateRange,
    pub test: Option<alfars_core::temporal::DateRange>,
    pub cutoff: alfars_core::temporal::ResearchCutoff,
    pub fixed_anchor: Option<alfars_core::temporal::DateRange>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MineFingerprint {
    pub target: MineTarget,
    pub window: ThreeWindowDecl,
    pub source: ExprSourceConfig,
    pub operator_set: Vec<String>,
    pub fitness_decl: FitnessDecl,
    pub budget: ResourceBudget,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RollingMineRule {
    pub slide: Duration,
    pub succession_criteria: String,
    pub anchor: alfars_core::temporal::DateRange,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResourceBudget {
    pub core_hours: Option<f64>,
    pub max_requests: Option<usize>,
    pub max_batches: Option<usize>,
    pub used_core_hours: f64,
    pub used_requests: usize,
    pub used_batches: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MultiObjectiveFitness(pub Vec<f64>);

impl MultiObjectiveFitness {
    pub fn score(&self) -> f64 {
        self.0.iter().copied().fold(0.0, f64::max)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Complexity {
    pub node_count: usize,
    pub free_param_count: usize,
    pub unique_column_count: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CostRecalc {
    pub factor: String,
    pub estimated_cost_core_hours: f64,
    pub allocated_budget: f64,
    pub ratio: f64,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MineCheckpoint {
    pub task_id: String,
    pub source_state: SourceState,
    pub at: Timestamp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitnessMetric {
    Ic,
    IcIr,
    Sharpe,
    TotalReturn,
    Turnover,
    Complexity,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FitnessDecl {
    pub metrics: Vec<FitnessMetric>,
    pub penalties: Vec<PenaltyDecl>,
    pub weights: Vec<(String, f64)>,
    pub aligned_with: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PenaltyDecl {
    pub kind: PenaltyKind,
    pub weight: f64,
    pub threshold: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PenaltyKind {
    Turnover,
    Complexity,
    ConstraintViolation,
    EvaluationFailure,
}

#[deprecated(note = "diagnostic-only; production uses CheckedFitnessEvaluator")]
pub trait FitnessEvaluator {
    fn fitness(&self, expr: &Expr) -> f64;
    fn fitness_batch(&self, exprs: &[Expr]) -> Vec<f64>;
    fn fitness_evidence(&self, expr: &Expr) -> (f64, usize) {
        let value = self.fitness(expr);
        (value, usize::from(value.is_finite()))
    }
    fn fitness_evidence_batch(&self, exprs: &[Expr]) -> Vec<(f64, usize)> {
        exprs
            .iter()
            .map(|expr| self.fitness_evidence(expr))
            .collect()
    }
    fn numeric_similarity(&self, _left: &Expr, _right: &Expr) -> Option<f64> {
        None
    }
}

pub trait CheckedFitnessEvaluator {
    fn fitness(&self, expr: &CheckedExpr) -> Result<f64, MineError>;

    fn fitness_batch(&self, exprs: &[CheckedExpr]) -> Result<Vec<f64>, MineError> {
        exprs
            .iter()
            .map(|expression| self.fitness(expression))
            .collect()
    }

    fn fitness_evidence(&self, expr: &CheckedExpr) -> Result<(f64, usize), MineError> {
        let value = self.fitness(expr)?;
        Ok((value, usize::from(value.is_finite())))
    }

    fn fitness_evidence_batch(
        &self,
        exprs: &[CheckedExpr],
    ) -> Result<Vec<(f64, usize)>, MineError> {
        exprs
            .iter()
            .map(|expression| self.fitness_evidence(expression))
            .collect()
    }

    fn numeric_similarity(
        &self,
        _left: &CheckedExpr,
        _right: &CheckedExpr,
    ) -> Result<Option<f64>, MineError> {
        Ok(None)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SnapshotBinding {
    pub data_version: DataVersion,
    pub quality_marks: Vec<QualityMark>,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PerturbationDecl {
    pub perturbations: Vec<PerturbationSpec>,
    pub robustness_threshold: Option<f64>,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PerturbationSpec {
    pub field: alfars_data::FieldName,
    pub scale: f64,
    pub probability: f64,
}

// ---------------------------------------------------------------------------
// Grammar / landing / pool / metalearning
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct LandingDecl {
    pub target_contract: FactorContractId,
    pub double_engine_match: bool,
    pub source: SourceProvenance,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EquivalenceCheck {
    pub canonical_form: Option<String>,
    pub numerical_fingerprint: Option<f64>,
    pub duplicate_of: Option<String>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimplifyDecl {
    pub rule: String,
    pub domain_preserved: bool,
    pub nan_preserved: bool,
    pub boundary_preserved: bool,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProvenanceLog {
    pub task_id: String,
    pub entries: Vec<SourceProvenance>,
    pub at: Timestamp,
}

pub struct FactorPool {
    pub max_size: usize,
    pub entries: Vec<PoolEntry>,
    pub version: String,
    pub gate: PoolGateDecl,
}

impl FactorPool {
    pub fn new(max_size: usize) -> Self {
        Self {
            max_size,
            entries: Vec::new(),
            version: "v1".to_string(),
            gate: PoolGateDecl {
                max_out_rate: usize::MAX,
                review_capacity: usize::MAX,
                auto_prescreen: false,
                min_ic_threshold: None,
            },
        }
    }

    pub fn with_gate(max_size: usize, gate: PoolGateDecl) -> Self {
        Self {
            max_size,
            entries: Vec::new(),
            version: "v1".to_string(),
            gate,
        }
    }

    pub fn try_admit(&mut self, candidate: &CheckedMineCandidate) -> AdmissionResult {
        let Some(fitness) = candidate.fitness() else {
            return AdmissionResult::RejectedBelowMinimum;
        };
        if let Some(t) = self.gate.min_ic_threshold {
            let ic = fitness.score();
            if ic.is_finite() && ic < t {
                return AdmissionResult::RejectedBelowMinimum;
            }
        }
        for entry in &self.entries {
            if entry.expression == candidate.expression().canonical() {
                return AdmissionResult::RejectedDuplicate { similarity: 1.0 };
            }
        }
        AdmissionResult::Added
    }

    pub fn prune(&mut self) {
        if self.entries.len() <= self.max_size {
            return;
        }
        self.entries.sort_by(|a, b| b.ic.total_cmp(&a.ic));
        self.entries.truncate(self.max_size);
    }

    pub fn remove_decayed(&mut self, indices: &[usize]) {
        let mut sorted = indices.to_vec();
        sorted.sort_unstable();
        sorted.reverse();
        for i in sorted {
            if i < self.entries.len() {
                self.entries.remove(i);
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PoolEntry {
    pub expression: String,
    pub ic: f64,
    pub rank_ic: f64,
    pub added_at: Timestamp,
    pub last_check_at: Timestamp,
    pub survival_rounds: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub enum AdmissionResult {
    Added,
    RejectedDuplicate { similarity: f64 },
    Flagged { similarity: f64 },
    RejectedBelowMinimum,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PoolGateDecl {
    pub max_out_rate: usize,
    pub review_capacity: usize,
    pub auto_prescreen: bool,
    pub min_ic_threshold: Option<f64>,
}

pub struct MetaLearningAnalyzer {
    pub model: MetaLearningModel,
    pub high_perf_threshold: f64,
    pub min_data_points: u32,
}

impl Default for MetaLearningAnalyzer {
    fn default() -> Self {
        Self {
            model: MetaLearningModel {
                counts: HashMap::new(),
            },
            high_perf_threshold: 0.5,
            min_data_points: 3,
        }
    }
}

impl MetaLearningAnalyzer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn train(&mut self, candidates: &[CandidateLogEntry]) -> Result<(), MineError> {
        if (candidates.len() as u32) < self.min_data_points {
            return Err(MineError::Internal);
        }
        let registry = OperatorRegistry::platform();
        for c in candidates {
            if c.fitness < self.high_perf_threshold {
                continue;
            }
            if let Ok(tree) =
                alfars_expr::parser::parse_checked_expression(&c.expression, &registry)
            {
                for op in tree.operator_construction_closure() {
                    *self
                        .model
                        .counts
                        .entry(op.operator().0.clone())
                        .or_insert(0.0) += 1.0;
                }
            }
        }
        Ok(())
    }

    pub fn recommend(&self, _target_complexity: Option<f64>) -> MineRecommendations {
        let mut pairs: Vec<(String, f64)> = self
            .model
            .counts
            .iter()
            .map(|(k, v)| (k.clone(), *v))
            .collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        pairs.truncate(5);
        MineRecommendations {
            valid: !pairs.is_empty(),
            confidence: if pairs.is_empty() {
                "none".to_string()
            } else {
                "medium".to_string()
            },
            recommendations: pairs,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MetaLearningModel {
    pub counts: HashMap<String, f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CandidateLogEntry {
    pub provenance: SourceProvenance,
    pub expression: String,
    pub fitness: f64,
    pub admission: AdmissionResult,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MineRecommendations {
    pub recommendations: Vec<(String, f64)>,
    pub confidence: String,
    pub valid: bool,
}

impl MineRecommendations {
    /// Deterministic config mapping (V5-3 write-off; cr-l2-002 appendix A): no random
    /// source, stable ordering.
    pub fn to_config(&self) -> String {
        let mut s = String::from("recommendations=");
        for (k, v) in &self.recommendations {
            s.push_str(&format!("{k}:{v:.3};"));
        }
        s.push_str(&format!(
            "confidence={};valid={}",
            self.confidence, self.valid
        ));
        s
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

pub fn fingerprint_of(task: &MineTask) -> String {
    // A-21.1: deterministic key-ordered serialization -> SHA-256 hex.
    // v1 serialization = fixed key order over MineTask fields; the
    // MineFingerprint operator_set/fitness_decl join at lab assembly (seam).
    let payload = format!(
        "target={:?}|window={:?}|source={:?}|budget={:?}",
        task.target, task.window, task.source, task.budget
    );
    let mut hasher = Sha256::new();
    hasher.update(payload.as_bytes());
    let digest = hasher.finalize();
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn three_window_cutoff_check(window: &ThreeWindowDecl) -> Result<(), MineError> {
    // cr-053: day-granularity cutoff judgment has a single semantic home;
    // Instant cutoffs no longer bypass the three-window gate.
    for range in std::iter::once(&window.train)
        .chain(std::iter::once(&window.validation))
        .chain(window.test.iter())
    {
        let end = alfars_core::temporal::TradingDate::from_days(u64::from(range.end.0));
        if !window.cutoff.admits_research_date(end) {
            return Err(MineError::CutoffViolation);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
