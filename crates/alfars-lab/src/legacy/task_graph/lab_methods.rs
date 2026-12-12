//! Legacy `TaskGraph` execution state (`LegacyTaskGraphState` in
//! `LegacySessionSlots`), `Report`/`DiagReport`, and `LegacyLabTaskGraphExt`
//! extending core `AlfarsLab` with zero inherent core impls.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use alfars_audit::AuditEventKind;
use alfars_contracts::domain_ids::expr::FactorId;
use alfars_core::time::{Date, ResearchCtx, ResearchCutoff, Timestamp, TradingDate};
use alfars_data::legacy::research::LegacyResearchEnvExt;
use alfars_data::legacy::research::universe::{UniverseDefinition, UniverseError, UniverseLake};
use alfars_expr::OperatorRegistry;
use alfars_expr::legacy::registry::{
    CheckedFactorContract, CoverageDecl, DependencyGraph, FactorContract, FactorRegistry,
    FactorReservation, MarketParams, MarketParamsDecl, PremiseDecl,
};
use alfars_persistence::{Checkpoint, PersistenceError};

use crate::data::{FactorValueRecord, research_panel_query};
use crate::error::{LabError, LabPortfolioErrorKind};
use crate::legacy::execution_legacy::LegacyLabExecutionExt;
use crate::legacy::factor_warehouse::{
    self, FactorBatchReport, FactorCandidateSpec, LegacyLabWarehouseExt,
};
use crate::legacy::local_mine_legacy::mine_phase::MineInputCheckpoint;
use crate::legacy::opt_portfolio_legacy::{LegacyLabOptExt, OptRunRecord};
use crate::legacy::task_graph::records::{
    BacktestRunRecord, BookRecord, ExecutionReconcileReport, FactorBacktestRecord,
    FactorBacktestSpec, FactorTagStore, MatrixScreenRecord, PortfolioRecord, SyncReport,
};
use crate::legacy::task_graph::research::ResearchBatch;
use crate::legacy::task_graph::scheduler::{
    self, ErrorClass, RunReport, StoredGraph, TaskGraph, TaskId, TaskKind, TaskOutcome, TaskState,
};
use crate::legacy::task_graph::tushare_hooks::{
    UNIVERSES_KEY, install_default_tushare_hooks, load_universes_from_store, universe_err,
};
use crate::session::gates::{GateKind, GateRequest, GateVerdict, PreflightReport};
use crate::session::runtime::TelemetryKind;
use crate::session::{AlfarsLab, CachedParticipationMask, LegacySessionSlots};

/// Type-erased legacy task-graph & factor-registry state stored in `LegacySessionSlots`.
pub(crate) struct LegacyTaskGraphState {
    pub(crate) graphs: HashMap<TaskId, StoredGraph>,
    pub(crate) next_graph: u64,
    pub(crate) last_node_error: Option<String>,
    pub(crate) registry: FactorRegistry,
    pub(crate) tags: FactorTagStore,
    pub(crate) capital: Option<f64>,
    pub(crate) next_plan: u64,
    pub(crate) next_session: u64,
}

pub(crate) fn empty_factor_registry() -> FactorRegistry {
    FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform())
}

impl Default for LegacyTaskGraphState {
    fn default() -> Self {
        Self {
            graphs: HashMap::new(),
            next_graph: 1,
            last_node_error: None,
            registry: empty_factor_registry(),
            tags: FactorTagStore::default(),
            capital: None,
            next_plan: 1,
            next_session: 1,
        }
    }
}

fn validate_factor_registry_slot(
    slots: &LegacySessionSlots,
    factor_id: u64,
    expr_key: &str,
    market: &str,
) -> Result<(), String> {
    let Some(state) = slots.get::<LegacyTaskGraphState>() else {
        return Err("factor id is not reserved in this lab".to_string());
    };
    let Some(fid) = FactorId::from_persisted(factor_id) else {
        return Err("factor id must be non-zero".to_string());
    };
    let Some(contract) = state.registry.get(&fid) else {
        return Err("factor id is not reserved in this lab".to_string());
    };
    if expr_key != contract.expression.key().0 {
        return Err("expression does not match the reserved factor contract".to_string());
    }
    if contract.market_params.markets.len() != 1
        || contract.market_params.markets[0].market != market
    {
        return Err("market does not match the reserved factor contract".to_string());
    }
    if state.registry.stable_input_for_local(&fid).is_some() {
        return Err("factor matrix does not support stable-release/warehouse factors".to_string());
    }
    Ok(())
}

pub(crate) fn task_state(lab: &AlfarsLab) -> Option<&LegacyTaskGraphState> {
    lab.legacy_slots().get::<LegacyTaskGraphState>()
}

pub(crate) fn task_state_mut(lab: &mut AlfarsLab) -> &mut LegacyTaskGraphState {
    if lab.legacy_slots().get::<LegacyTaskGraphState>().is_none() {
        lab.legacy_slots_mut()
            .insert(LegacyTaskGraphState::default());
        lab.install_factor_registry_validator(Arc::new(validate_factor_registry_slot));
    }
    lab.legacy_slots_mut()
        .get_or_insert_with(LegacyTaskGraphState::default)
}

pub(crate) fn factor_registry_ref(lab: &AlfarsLab) -> Option<&FactorRegistry> {
    task_state(lab).map(|s| &s.registry)
}

pub(crate) fn factor_registry_mut(lab: &mut AlfarsLab) -> &mut FactorRegistry {
    &mut task_state_mut(lab).registry
}

#[allow(
    clippy::large_enum_variant,
    reason = "Report enum is projected at legacy task binding edges, never hot-moved"
)]
#[derive(Debug, Clone, PartialEq)]
pub enum Report {
    Reservation(FactorReservation),
    Diag(DiagReport),
    Strat(alfars_strat::legacy::factor_warehouse::StratRecord),
    Opt(OptRunRecord),
    Book(BookRecord),
    LegacyPortfolio(PortfolioRecord),
    Portfolio(alfars_portfolio::legacy::t4::PortfolioRunRecord),
    FactorRun(FactorValueRecord),
    Backtest(BacktestRunRecord),
    AccountBacktest(alfars_executor::legacy::account_matrix::AccountBacktestRecord),
    MatrixScreen(MatrixScreenRecord),
    FactorBacktest(FactorBacktestRecord),
    Reconcile(ExecutionReconcileReport),
    Sync(SyncReport),
    FactorBatch(FactorBatchReport),
    Mine(alfars_mine::MineRunRecord),
}

#[derive(Debug, Clone, PartialEq)]
pub struct DiagReport {
    pub factor_id: String,
    pub ic: Option<f64>,
    pub icir: Option<f64>,
    pub ic_positive_ratio: Option<f64>,
    pub ic_series: Vec<(u64, f64)>,
    pub decay: Option<String>,
    pub sample_size: usize,
    pub screen: Option<alfars_diag::legacy::screen::ScreenSection>,
    pub strict: Option<alfars_diag::legacy::factor_evidence::StrictFactorTestReport>,
}

pub(crate) fn checkpoint_key(id: &TaskId) -> Checkpoint {
    Checkpoint::new(format!("lab.graph.{}", id.as_str()))
}

pub(crate) fn persist_graph(
    lab: &AlfarsLab,
    id: &TaskId,
    graph: &StoredGraph,
) -> Result<(), LabError> {
    let json = serde_json::to_vec(graph)
        .map_err(|e| LabError::Internal(format!("task state serialize failed: {e}")))?;
    lab.checkpoint_store()
        .save(&checkpoint_key(id), &json)
        .map_err(|e| LabError::Internal(format!("task state persist failed: {e}")))
}

pub(crate) fn load_graph(lab: &mut AlfarsLab, id: &TaskId) -> Result<StoredGraph, LabError> {
    if let Some(g) = task_state(lab).and_then(|s| s.graphs.get(id)) {
        return Ok(g.clone());
    }
    let bytes = lab
        .checkpoint_store()
        .load(&checkpoint_key(id))
        .map_err(|_| LabError::TaskNotFound)?;
    let graph: StoredGraph = serde_json::from_slice(&bytes)
        .map_err(|e| LabError::Internal(format!("task state deserialize failed: {e}")))?;
    task_state_mut(lab).graphs.insert(id.clone(), graph.clone());
    Ok(graph)
}

pub(crate) fn configured_universe_lake(lab: &AlfarsLab) -> Result<UniverseLake, LabError> {
    let as_of = lab
        .research_ctx()
        .map(research_panel_query)
        .transpose()?
        .map(|(as_of, _)| as_of);
    match lab.data_env() {
        Some(env) => env
            .env
            .universe_lake_as_of(as_of)
            .map_err(|error| LabError::Internal(format!("configured universe lake: {error:?}"))),
        None => UniverseLake::from_config_root().map_err(universe_err),
    }
}

fn save_universes(
    lab: &AlfarsLab,
    defs: &BTreeMap<String, UniverseDefinition>,
) -> Result<(), LabError> {
    let json = serde_json::to_vec(defs)
        .map_err(|e| LabError::Internal(format!("universe definitions serialize: {e}")))?;
    lab.checkpoint_store()
        .save(&Checkpoint::new(UNIVERSES_KEY), &json)
        .map_err(|e| LabError::Internal(format!("universe definitions persist: {e}")))
}

pub(crate) fn reserve_factor_candidate(
    lab: &mut AlfarsLab,
    candidate: &FactorCandidateSpec,
) -> Result<FactorReservation, LabError> {
    if candidate.market != "CN" {
        return Err(LabError::Internal(
            "factor candidate market must be exactly CN".to_string(),
        ));
    }
    let operators = OperatorRegistry::platform();
    let expression = alfars_expr::parse_checked_program(&candidate.expression, &operators)
        .map_err(|error| {
            LabError::Internal(format!("factor candidate expression is invalid: {error:?}"))
        })?;
    let output_freq = expression.root_frequency();
    let market_params_version = match output_freq {
        alfars_core::time::Frequency::D1 => "cn-equity-daily",
        alfars_core::time::Frequency::Q1 => "cn-equity-q1-v1",
        other => {
            return Err(LabError::Internal(format!(
                "factor candidate expression frequency {other:?} is not executable \
                 (accepts 1d and 1q)"
            )));
        }
    };
    let definitions = lab.load_universes()?;
    let definition = definitions
        .get(&candidate.universe)
        .ok_or_else(|| LabError::Universe {
            detail: format!(
                "universe {:?} is not defined (lab.universe_define first)",
                candidate.universe
            ),
        })?;
    let lake = configured_universe_lake(lab)?;
    let resolved = lake.resolve_selection(definition).map_err(universe_err)?;
    let universe =
        alfars_expr::legacy::factor_warehouse::UniverseSelectionDecl::from_named_pit(&resolved)
            .map_err(|error| LabError::Internal(format!("factor universe invalid: {error:?}")))?;
    let operator_refs = expression.normalized().operators();
    let contract = FactorContract {
        id: FactorId::unassigned(),
        expression: expression.normalized().clone(),
        output_freq,
        market_params: MarketParamsDecl {
            markets: vec![MarketParams {
                market: candidate.market.clone(),
                params: Vec::new(),
                version: market_params_version.to_string(),
            }],
        },
        coverage: CoverageDecl {
            covered_range: None,
            min_coverage: 0.0,
            expected_missing_ratio: 0.0,
            changes_watch: false,
        },
        premise: PremiseDecl {
            premises: Vec::new(),
        },
        dependencies: Vec::new(),
        cs_pipeline: None,
        operator_refs,
    };
    let checked_contract = CheckedFactorContract::check(contract, &operators)
        .map_err(|error| LabError::Internal(format!("factor contract invalid: {error:?}")))?;
    let (revision, revision_reason) = match (&candidate.supersedes, &candidate.revision_reason) {
        (None, None) => (1, None),
        (Some(predecessor), Some(reason)) => {
            let prior = factor_registry_ref(lab)
                .and_then(|r| r.release(predecessor))
                .ok_or_else(|| {
                    LabError::Internal(
                        "factor predecessor is not reserved in this warehouse namespace"
                            .to_string(),
                    )
                })?;
            let reason = match reason.as_str() {
                "implementation_change" => alfars_expr::RevisionReason::ImplementationChange,
                "upstream_data_change" => alfars_expr::RevisionReason::UpstreamDataChange,
                "parameter_change" => alfars_expr::RevisionReason::ParameterChange,
                "market_reparameterized" => alfars_expr::RevisionReason::MarketReparameterized,
                _ => {
                    return Err(LabError::Internal(
                        "revision_reason must be implementation_change|upstream_data_change|parameter_change|market_reparameterized".to_string(),
                    ));
                }
            };
            (
                prior
                    .revision
                    .checked_add(1)
                    .ok_or_else(|| LabError::Internal("factor revision overflow".into()))?,
                Some(reason),
            )
        }
        _ => {
            return Err(LabError::Internal(
                "supersedes and revision_reason must be supplied together".to_string(),
            ));
        }
    };
    let checked_release = alfars_expr::legacy::factor_warehouse::CheckedFactorReleaseInput::derive(
        checked_contract,
        universe,
        candidate.direction,
        Vec::new(),
        candidate.evidence.clone(),
        revision,
        candidate.supersedes.clone(),
        revision_reason,
        &operators,
    )
    .map_err(|error| LabError::Internal(format!("factor release invalid: {error:?}")))?;
    let presentation = alfars_expr::legacy::factor_warehouse::FactorCandidate::derive(
        checked_release.release().id.clone(),
        candidate.name.clone(),
        candidate.tags.clone(),
    )
    .map_err(|error| LabError::Internal(format!("factor candidate invalid: {error:?}")))?;
    let reservation = alfars_expr::legacy::factor_warehouse::CheckedFactorReservationInput::new(
        checked_release,
        presentation,
        &operators,
    )
    .map_err(|error| LabError::Internal(format!("factor reserve invalid: {error:?}")))?;
    factor_registry_mut(lab)
        .reserve_checked(reservation)
        .map_err(|error| LabError::Internal(format!("factor reserve rejected: {error:?}")))
}

fn run_factor_reserve_task(
    lab: &mut AlfarsLab,
    inputs: &[String],
) -> Result<TaskOutcome, LabError> {
    if inputs.len() != 1 {
        return Err(LabError::Internal(
            "FactorReserve inputs must contain one FactorCandidate".to_string(),
        ));
    }
    let candidate: FactorCandidateSpec = serde_json::from_str(&inputs[0])
        .map_err(|error| LabError::Internal(format!("factor candidate invalid: {error}")))?;
    let reservation = reserve_factor_candidate(lab, &candidate)?;
    let payload = serde_json::to_string(&reservation).map_err(|error| {
        LabError::Internal(format!("factor reservation encode failed: {error}"))
    })?;
    Ok(TaskOutcome {
        artifacts: vec![format!("reservation:{payload}")],
        audit_ids: Vec::new(),
    })
}

fn reconcile_running_mine_nodes(
    lab: &mut AlfarsLab,
    task_id: &TaskId,
    graph: &mut StoredGraph,
) -> Result<(), LabError> {
    let checkpoints = lab.checkpoint_store();
    let mut running_mine = Vec::new();
    for (index, node) in graph.nodes.iter().enumerate() {
        if node.state != TaskState::Running {
            continue;
        }
        if node.spec.kind != TaskKind::MineRun {
            return Err(LabError::IdempotencyConflict {
                task_id: task_id.as_str().into(),
            });
        }
        if node.spec.inputs.len() != 1 {
            return Err(LabError::Internal(
                "persisted running MineRun has an invalid request roster".into(),
            ));
        }
        let request = alfars_mine::MineRunRequest::decode_canonical(node.spec.inputs[0].as_bytes())
            .map_err(|error| {
                LabError::Internal(format!(
                    "persisted running MineRun request is invalid: {error}"
                ))
            })?;
        let request_fingerprint = request.deterministic_fingerprint().map_err(|error| {
            LabError::Internal(format!(
                "persisted running MineRun identity failed: {error}"
            ))
        })?;
        let execution_instance_id = scheduler::mine_execution_instance_id(
            task_id,
            graph.submitted_at,
            &node.spec.id,
            &request_fingerprint,
        )?;
        let checkpoint_key = scheduler::mine_input_checkpoint_key(&execution_instance_id);
        match checkpoints.load(&checkpoint_key) {
            Ok(bytes) => {
                let checkpoint =
                    MineInputCheckpoint::decode_canonical(&bytes).map_err(|error| {
                        LabError::Internal(format!(
                            "persisted running MineRun checkpoint is invalid: {error}"
                        ))
                    })?;
                if checkpoint.execution_instance_id != execution_instance_id
                    || checkpoint.stored_graph_id != task_id.as_str()
                    || checkpoint.stored_node_task_id != node.spec.id.as_str()
                    || checkpoint.graph_submitted_at_micros != graph.submitted_at
                    || checkpoint.request_fingerprint != request_fingerprint
                {
                    return Err(LabError::Internal(
                        "persisted running MineRun checkpoint belongs to another execution".into(),
                    ));
                }
            }
            Err(PersistenceError::NotFound) => {}
            Err(error) => {
                return Err(LabError::Internal(format!(
                    "persisted running MineRun checkpoint read failed: {error:?}"
                )));
            }
        }
        running_mine.push(index);
    }
    for index in running_mine {
        graph.nodes[index].state = TaskState::Retrying;
        graph.nodes[index].finished_at = None;
        graph.nodes[index].error = None;
    }
    persist_graph(lab, task_id, graph)?;
    task_state_mut(lab)
        .graphs
        .insert(task_id.clone(), graph.clone());
    Ok(())
}

fn execute_node(
    lab: &mut AlfarsLab,
    task_id: &TaskId,
    graph: &mut StoredGraph,
    idx: usize,
) -> Result<(), LabError> {
    let persistence = lab.memory_persistence("task execution")?.clone();
    if graph.nodes[idx].spec.kind == TaskKind::FactorRun
        && graph.nodes[idx].spec.inputs.len() == 4
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(&graph.nodes[idx].spec.inputs[3])
        && v.as_object().is_some_and(|o| !o.contains_key("inputs"))
    {
        let direction = v["direction"].as_str().unwrap_or("long").to_string();
        let expression = alfars_expr::parse_checked_program(
            &graph.nodes[idx].spec.inputs[1],
            &OperatorRegistry::platform(),
        )
        .map_err(|e| {
            LabError::Internal(format!(
                "FactorRun data refs injection: expression parse failed: {e:?}"
            ))
        })?;
        let universe_ref = v
            .get("universe")
            .and_then(|u| u.as_str())
            .map(str::to_string);
        if universe_ref.is_some() && lab.tushare_hooks().is_none() {
            install_default_tushare_hooks(lab);
        }
        let mut refs = lab.factor_run_data_refs_for_fields(
            expression.referenced_fields(),
            expression.root_frequency(),
            universe_ref.as_deref(),
        )?;
        refs.direction = Some(direction);
        let current_id = graph.nodes[idx].spec.id.clone();
        let mut dependent_caps = Vec::new();
        for node in graph
            .nodes
            .iter()
            .filter(|node| node.spec.kind == TaskKind::FactorBacktestRun)
            .filter(|node| {
                node.spec.depends_on.contains(&current_id)
                    || graph
                        .edges
                        .iter()
                        .any(|(from, to)| *to == node.spec.id && *from == current_id)
            })
        {
            let input = node.spec.inputs.first().ok_or_else(|| {
                LabError::Internal(
                    "dependent FactorBacktestRun has no factor-backtest-spec.v1 input".into(),
                )
            })?;
            let spec = serde_json::from_str::<FactorBacktestSpec>(input).map_err(|error| {
                LabError::Internal(format!("dependent FactorBacktestRun spec invalid: {error}"))
            })?;
            dependent_caps.push(spec.max_task_allocation_bytes);
        }
        refs.max_task_allocation_bytes = dependent_caps.into_iter().min();
        graph.nodes[idx].spec.inputs[3] = serde_json::to_string(&refs).map_err(|error| {
            LabError::Internal(format!(
                "FactorRun data refs injection: envelope encode failed: {error}"
            ))
        })?;
    }
    if graph.nodes[idx].spec.kind == TaskKind::MineRun {
        if graph.nodes[idx].spec.inputs.len() != 1 {
            return Err(LabError::Internal(
                "MineRun requires exactly one canonical request input".into(),
            ));
        }
        let request = alfars_mine::MineRunRequest::decode_canonical(
            graph.nodes[idx].spec.inputs[0].as_bytes(),
        )
        .map_err(|error| LabError::Internal(format!("MineRun request invalid: {error}")))?;
        let fingerprint = request.deterministic_fingerprint().map_err(|error| {
            LabError::Internal(format!("MineRun request identity failed: {error}"))
        })?;
        if graph.nodes[idx].spec.id.as_str() != format!("mine-{fingerprint}")
            || graph.nodes[idx].spec.outputs != [fingerprint]
        {
            return Err(LabError::IdempotencyConflict {
                task_id: graph.nodes[idx].spec.id.as_str().into(),
            });
        }
    }
    let max_attempts = graph.nodes[idx].spec.retry.max_attempts;
    let dep_artifacts: Vec<String> = if matches!(
        graph.nodes[idx].spec.kind,
        TaskKind::DiagRun | TaskKind::FactorBacktestRun | TaskKind::MatrixScreenRun
    ) {
        let mut predecessors: Vec<TaskId> = graph.nodes[idx].spec.depends_on.clone();
        for (a, b) in &graph.edges {
            if *b == graph.nodes[idx].spec.id {
                predecessors.push(a.clone());
            }
        }
        let mut artifacts = Vec::new();
        for pred in predecessors {
            if let Some(pred_idx) = graph.node_index(&pred) {
                artifacts.extend(graph.nodes[pred_idx].artifacts.clone());
            }
        }
        artifacts
    } else {
        Vec::new()
    };
    let recovered_mine_attempts = graph.nodes[idx].spec.kind == TaskKind::MineRun
        && graph.nodes[idx].state == TaskState::Retrying
        && graph.nodes[idx].attempts > 0
        && graph.nodes[idx].error.is_none();
    let mut attempts = if recovered_mine_attempts {
        graph.nodes[idx].attempts
    } else {
        0
    };
    loop {
        attempts += 1;
        graph.nodes[idx].attempts = attempts;
        let node_started = lab.now();
        graph.nodes[idx].state = TaskState::Running;
        graph.nodes[idx].started_at = node_started.0;
        persist_graph(lab, task_id, graph)?;
        if graph.storage_schema != "lab-graph.v1" {
            return Err(LabError::Internal(format!(
                "unsupported task graph schema {:?}; resubmit the task",
                graph.storage_schema
            )));
        }
        let research_ctx = lab
            .epoch_snapshot()
            .map(|(cutoff, gen_num)| ResearchCtx::new(ResearchCutoff::Instant(cutoff), gen_num));
        let task_kind = graph.nodes[idx].spec.kind;
        let task_spec = graph.nodes[idx].spec.clone();
        let task_inputs = graph.nodes[idx].spec.inputs.clone();
        let task_outputs = graph.nodes[idx].spec.outputs.clone();
        let node_id = graph.nodes[idx].spec.id.clone();
        let outcome = match task_kind {
            TaskKind::FactorReserve => run_factor_reserve_task(lab, &task_inputs),
            TaskKind::FactorBatchRun => {
                crate::legacy::factor_warehouse::research::run_factor_batch_task(lab, &task_inputs)
            }
            TaskKind::BookRun if node_id.as_str().starts_with("opt-") => {
                crate::legacy::opt_portfolio_legacy::opt_run::run_opt_task(
                    lab,
                    &node_id,
                    &task_inputs,
                    &task_outputs,
                )
            }
            TaskKind::BacktestRun if node_id.as_str().starts_with("account-backtest-") => {
                crate::legacy::execution_legacy::account_backtest::run_account_backtest_task(
                    lab,
                    &node_id,
                    &task_inputs,
                    &task_outputs,
                )
            }
            TaskKind::PortfolioRun => (|| {
                let request = scheduler::portfolio_request_from_task(&task_spec)?;
                let prepared = lab.prepare_portfolio(request)?;
                let run = lab.complete_portfolio(prepared)?;
                Ok(TaskOutcome {
                    artifacts: vec![format!("portfolio-run:{}", run.id().as_str())],
                    audit_ids: Vec::new(),
                })
            })(),
            _ => {
                let _ = task_state_mut(lab);
                let (audit, clock, data_env, slots) = lab.legacy_execution_parts_mut();
                let state = slots.get_or_insert_with(LegacyTaskGraphState::default);
                scheduler::run_node(
                    &task_kind,
                    task_id,
                    &graph.nodes[idx].spec.id,
                    graph.submitted_at,
                    &task_inputs,
                    &dep_artifacts,
                    audit,
                    &mut state.registry,
                    clock,
                    research_ctx,
                    &mut state.tags,
                    data_env,
                    &persistence,
                )
            }
        };
        match outcome {
            Ok(out) => {
                for artifact in &out.artifacts {
                    if let Some(json) = artifact.strip_prefix("book:")
                        && let Ok(v) = serde_json::from_str::<serde_json::Value>(json)
                        && let Some(fp) = v["fingerprint"].as_str()
                    {
                        let _ = lab
                            .checkpoint_store()
                            .save(&Checkpoint::new(format!("lab.book.{fp}")), json.as_bytes());
                    } else if let Some(json) = artifact.strip_prefix("portfolio:")
                        && let Ok(rec) = serde_json::from_str::<PortfolioRecord>(json)
                    {
                        let _ = lab.checkpoint_store().save(
                            &Checkpoint::new(format!("lab.portfolio.{}", rec.book_fingerprint)),
                            json.as_bytes(),
                        );
                    }
                }
                graph.nodes[idx].state = TaskState::Succeeded;
                graph.nodes[idx].finished_at = Some(lab.now().0);
                graph.nodes[idx].artifacts = out.artifacts;
                graph.nodes[idx].audit_ids = out.audit_ids;
                graph.nodes[idx].error = None;
                persist_graph(lab, task_id, graph)?;
                return Ok(());
            }
            Err(e) => {
                graph.nodes[idx].error = Some(format!("{e:?}"));
                let class = scheduler::error_class(&e);
                if class == ErrorClass::Escalate {
                    let _ = lab.append_ritual(
                        &format!("task:{:?}:escalated", graph.nodes[idx].spec.kind),
                        &AuditEventKind::IncidentReview,
                    );
                }
                if class == ErrorClass::Retryable && attempts < max_attempts {
                    graph.nodes[idx].state = TaskState::Retrying;
                    persist_graph(lab, task_id, graph)?;
                    continue;
                }
                graph.nodes[idx].state = TaskState::Failed;
                graph.nodes[idx].finished_at = Some(lab.now().0);
                persist_graph(lab, task_id, graph)?;
                return Err(e);
            }
        }
    }
}

fn run_graph(lab: &mut AlfarsLab, task_id: &TaskId) -> Result<(), LabError> {
    let at = lab.now();
    let mut graph = load_graph(lab, task_id)?;
    task_state_mut(lab).last_node_error = None;
    let order = scheduler::topo_stored(&graph)?;
    for node_id in order {
        let idx = graph
            .node_index(&node_id)
            .ok_or_else(|| LabError::Internal("node missing from graph".into()))?;
        if let Err(err) = execute_node(lab, task_id, &mut graph, idx) {
            task_state_mut(lab).last_node_error = Some(format!("{err:?}"));
            break;
        }
    }
    task_state_mut(lab).graphs.insert(task_id.clone(), graph);
    let finished = lab.now();
    lab.push_telemetry(
        TelemetryKind::Latency,
        "submit",
        finished.0.saturating_sub(at.0) as f64,
        finished,
    );
    Ok(())
}

fn submit_with_task_id(
    lab: &mut AlfarsLab,
    graph: &TaskGraph,
    requested_id: Option<TaskId>,
    run: bool,
) -> Result<TaskId, LabError> {
    let mut graph = graph.clone();
    let strict_ids = graph
        .tasks
        .iter()
        .filter(|task| task.kind == TaskKind::FactorBacktestRun)
        .map(|task| task.id.clone())
        .collect::<Vec<_>>();
    if graph
        .tasks
        .iter()
        .any(|task| task.kind == TaskKind::MatrixScreenRun)
        && !strict_ids.is_empty()
    {
        if strict_ids.len() != 1 {
            return Err(LabError::Internal(
                "combined T1/T2 graph requires exactly one FactorBacktestRun".into(),
            ));
        }
        let strict_id = strict_ids[0].clone();
        for task in graph
            .tasks
            .iter_mut()
            .filter(|task| task.kind == TaskKind::MatrixScreenRun)
        {
            if !task.depends_on.contains(&strict_id) {
                task.depends_on.push(strict_id.clone());
            }
        }
    }
    scheduler::validate_graph(&graph)?;
    scheduler::validate_task_windows(&graph.tasks, lab.data_range())?;
    if let Some(id) = requested_id.as_ref() {
        match load_graph(lab, id) {
            Ok(stored) => {
                let mut expected = graph.clone();
                factor_warehouse::research::checkpoint_factor_batch_tasks(
                    &mut expected.tasks,
                    stored.submitted_at,
                )?;
                let specifications_match = stored.nodes.len() == expected.tasks.len()
                    && stored
                        .nodes
                        .iter()
                        .zip(&expected.tasks)
                        .all(|(node, task)| node.spec == *task);
                if stored.version != expected.version
                    || stored.edges != expected.edges
                    || !specifications_match
                {
                    return Err(LabError::IdempotencyConflict {
                        task_id: id.as_str().to_string(),
                    });
                }
                if run {
                    run_graph(lab, id)?;
                }
                return Ok(id.clone());
            }
            Err(LabError::TaskNotFound) => {}
            Err(error) => return Err(error),
        }
    }
    let at = lab.now();
    factor_warehouse::research::checkpoint_factor_batch_tasks(&mut graph.tasks, at.micros())?;
    let datasync_only = graph.tasks.iter().all(|t| t.kind == TaskKind::DataSync);
    let gate = lab.gate_with(
        &GateRequest {
            kind: GateKind::SubmitGate,
            inputs: Vec::new(),
        },
        datasync_only,
    );
    if let GateVerdict::Block { reason } = &gate.verdict {
        lab.append_ritual(
            &format!("gate:{:?}:blocked:{reason}", gate.request.kind),
            &AuditEventKind::ParamChange,
        )?;
        return Err(LabError::GateBlocked {
            reason: reason.clone(),
        });
    }
    lab.append_ritual(
        &format!("gate:{:?}:pass", gate.request.kind),
        &AuditEventKind::ParamChange,
    )?;
    let id = match requested_id {
        Some(id) => id,
        None => {
            let state = task_state_mut(lab);
            let id = TaskId::new(format!("graph-{}", state.next_graph));
            state.next_graph += 1;
            id
        }
    };
    let stored = StoredGraph::from_graph(&graph, at);
    persist_graph(lab, &id, &stored)?;
    task_state_mut(lab).graphs.insert(id.clone(), stored);
    if run {
        run_graph(lab, &id)?;
    }
    Ok(id)
}

fn decode_report_artifact(lab: &AlfarsLab, artifact: &str) -> Result<Option<Report>, LabError> {
    if let Some(json) = artifact.strip_prefix("reservation:") {
        return serde_json::from_str(json)
            .map(Report::Reservation)
            .map(Some)
            .map_err(|error| {
                LabError::Internal(format!("factor reservation artifact invalid: {error}"))
            });
    }
    if let Some(value) = artifact.strip_prefix("factorbatch:") {
        let batch_id = alfars_warehouse::WarehouseBatchId::parse(value).map_err(|error| {
            LabError::Internal(format!("factor batch artifact identity invalid: {error}"))
        })?;
        let store = lab
            .factor_warehouse_store()
            .ok_or_else(|| LabError::DependencyFailed {
                task: "FactorWarehouse".to_string(),
                reason: "not configured".to_string(),
            })?;
        let empty = empty_factor_registry();
        let registry = factor_registry_ref(lab).unwrap_or(&empty);
        return factor_warehouse::reconstruct_factor_batch_report(store, registry, &batch_id)
            .map(Report::FactorBatch)
            .map(Some);
    }
    if artifact.starts_with("factor:") {
        return Err(LabError::Internal(
            "legacy factor registration artifact is retired; use FactorReserve".to_string(),
        ));
    }
    if let Some(json) = artifact.strip_prefix("book:") {
        return serde_json::from_str(json)
            .map(Report::Book)
            .map(Some)
            .map_err(|e| LabError::Internal(format!("book artifact invalid: {e}")));
    }
    if let Some(json) = artifact.strip_prefix("portfolio:") {
        return serde_json::from_str(json)
            .map(Report::LegacyPortfolio)
            .map(Some)
            .map_err(|e| LabError::Internal(format!("portfolio artifact invalid: {e}")));
    }
    if let Some(value) = artifact.strip_prefix("portfolio-run:") {
        if value.len() != 64
            || !value
                .as_bytes()
                .iter()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
        {
            return Err(LabError::Portfolio {
                kind: LabPortfolioErrorKind::UnsupportedFormat,
                detail: "invalid PortfolioRunId artifact".into(),
            });
        }
        let id = alfars_portfolio::legacy::t4::PortfolioRunId::from_digest(value.to_string());
        return lab.get_portfolio(&id).map(Report::Portfolio).map(Some);
    }
    if let Some(value) = artifact.strip_prefix("opt:") {
        let id = alfars_contracts::domain_ids::opt::OptRunId::parse(value).map_err(|error| {
            LabError::Internal(format!("OptRun artifact identity invalid: {error}"))
        })?;
        return lab.get_opt(&id).map(Report::Opt).map(Some);
    }
    if artifact.starts_with("factorset:") {
        return Err(LabError::Internal(
            "legacy FactorSet artifact is retired; use FactorResearch.list".to_string(),
        ));
    }
    if let Some(json) = artifact.strip_prefix("strat:") {
        return serde_json::from_str(json)
            .map(Report::Strat)
            .map(Some)
            .map_err(|e| LabError::Internal(format!("strat artifact invalid: {e}")));
    }
    if artifact.starts_with("mine:") {
        return Err(LabError::Internal(
            "MineRun must be decoded with its sibling phase/source owners".into(),
        ));
    }
    if artifact.starts_with("mine-input:") || artifact.starts_with("mine-source:") {
        return Ok(None);
    }
    if let Some(json) = artifact.strip_prefix("factorvalue:") {
        return FactorValueRecord::decode(json, lab.data_env().map(|env| &env.env.registry))
            .map(Report::FactorRun)
            .map(Some)
            .map_err(|e| LabError::Internal(format!("factorvalue artifact invalid: {e:?}")));
    }
    if let Some(json) = artifact.strip_prefix("backtest:") {
        return serde_json::from_str(json)
            .map(Report::Backtest)
            .map(Some)
            .map_err(|e| LabError::Internal(format!("backtest artifact invalid: {e}")));
    }
    if let Some(value) = artifact.strip_prefix("account-backtest:") {
        let id = alfars_executor::legacy::account_matrix::AccountBacktestId::parse(value).map_err(
            |error| LabError::Internal(format!("account backtest artifact id invalid: {error}")),
        )?;
        return lab
            .get_account_backtest(&id)
            .map(Report::AccountBacktest)
            .map(Some);
    }
    if let Some(json) = artifact.strip_prefix("matrixscreen:") {
        return MatrixScreenRecord::decode(json, lab.data_env().map(|env| &env.env.registry))
            .map(Report::MatrixScreen)
            .map(Some)
            .map_err(|e| LabError::Internal(format!("matrixscreen artifact invalid: {e:?}")));
    }
    if let Some(json) = artifact.strip_prefix("factorbacktest:") {
        return FactorBacktestRecord::decode(json)
            .map(Report::FactorBacktest)
            .map(Some)
            .map_err(|e| LabError::Internal(format!("factorbacktest artifact invalid: {e:?}")));
    }
    if let Some(json) = artifact.strip_prefix("reconcile:") {
        return serde_json::from_str(json)
            .map(Report::Reconcile)
            .map(Some)
            .map_err(|e| LabError::Internal(format!("reconcile artifact invalid: {e}")));
    }
    if let Some(json) = artifact.strip_prefix("sync:") {
        return serde_json::from_str(json)
            .map(Report::Sync)
            .map(Some)
            .map_err(|e| LabError::Internal(format!("sync artifact invalid: {e}")));
    }
    if let Some(json) = artifact.strip_prefix("diag:") {
        let value: serde_json::Value = serde_json::from_str(json)
            .map_err(|e| LabError::Internal(format!("diag artifact invalid: {e}")))?;
        if value.get("report").is_some() && value.get("binding").is_some() {
            let output = alfars_diag::legacy::factor_evidence::StrictFactorTestOutput::decode(json)
                .map_err(|error| {
                    LabError::Internal(format!("strict diag output invalid: {error:?}"))
                })?;
            let strict = output.report;
            return Ok(Some(Report::Diag(DiagReport {
                factor_id: strict.factor_id.as_u64().to_string(),
                ic: None,
                icir: None,
                ic_positive_ratio: None,
                ic_series: Vec::new(),
                decay: None,
                sample_size: 0,
                screen: None,
                strict: Some(strict),
            })));
        }
        if value
            .get("format_version")
            .and_then(serde_json::Value::as_u64)
            == Some(1)
        {
            let strict = alfars_diag::legacy::factor_evidence::StrictFactorTestReport::decode(json)
                .map_err(|error| {
                    LabError::Internal(format!("strict diag artifact invalid: {error:?}"))
                })?;
            return Ok(Some(Report::Diag(DiagReport {
                factor_id: strict.factor_id.as_u64().to_string(),
                ic: None,
                icir: None,
                ic_positive_ratio: None,
                ic_series: Vec::new(),
                decay: None,
                sample_size: 0,
                screen: None,
                strict: Some(strict),
            })));
        }
        let screen = match value.get("screen") {
            Some(section) if !section.is_null() => Some(
                alfars_diag::legacy::screen::screen_section_from_wire(section).map_err(
                    |reason| LabError::Internal(format!("diag artifact screen invalid: {reason}")),
                )?,
            ),
            _ => None,
        };
        return Ok(Some(Report::Diag(DiagReport {
            factor_id: value["factor"].as_u64().unwrap_or(0).to_string(),
            ic: value["ic"].as_f64(),
            icir: value["icir"].as_f64(),
            ic_positive_ratio: value["ic_positive_ratio"].as_f64(),
            ic_series: value["ic_series"]
                .as_array()
                .map(|rows| {
                    rows.iter()
                        .filter_map(|row| {
                            let pair = row.as_array()?;
                            Some((pair.first()?.as_u64()?, pair.get(1)?.as_f64()?))
                        })
                        .collect()
                })
                .unwrap_or_default(),
            decay: value["decay"].as_str().map(str::to_string),
            sample_size: value["sample_size"].as_u64().unwrap_or(0) as usize,
            screen,
            strict: None,
        })));
    }
    Ok(None)
}

/// Extension trait exposing quarantined legacy `TaskGraph`, PIT universe lake,
/// and capital configuration verbs on core `AlfarsLab`.
pub trait LegacyLabTaskGraphExt {
    fn submit(&mut self, graph: &TaskGraph) -> Result<TaskId, LabError>;
    fn enqueue_idempotent(&mut self, graph: &TaskGraph, id: TaskId) -> Result<TaskId, LabError>;
    fn execute_enqueued(&mut self, id: &TaskId) -> Result<(), LabError>;
    fn cancel(&mut self, task_id: &TaskId) -> Result<(), LabError>;
    fn rerun(&mut self, task_id: &TaskId) -> Result<RunReport, LabError>;
    fn preflight(&self, batch: &ResearchBatch) -> PreflightReport;
    fn result(&self, task_id: &TaskId) -> Result<Report, LabError>;
    fn results(&self, graph_id: &TaskId) -> Result<Vec<(TaskId, Report)>, LabError>;
    fn set_capital(&mut self, capital: f64);
    fn load_universes(&self) -> Result<BTreeMap<String, UniverseDefinition>, LabError>;
    fn universe_define(
        &mut self,
        name: &str,
        base_alias: &str,
        excludes: Vec<String>,
        liquidity: Option<String>,
    ) -> Result<UniverseDefinition, LabError>;
    fn universe_members(&self, name: &str, day: Date) -> Result<Vec<String>, LabError>;
    fn resolve_outside_participation(
        &mut self,
        name: &str,
        dates: &[TradingDate],
        symbols: &[String],
        cutoff: Timestamp,
    ) -> Result<Vec<bool>, LabError>;
    fn reserve_factor_candidate(
        &mut self,
        candidate: &FactorCandidateSpec,
    ) -> Result<FactorReservation, LabError>;
    fn universe_err_map(e: UniverseError) -> LabError;
}

impl LegacyLabTaskGraphExt for AlfarsLab {
    fn submit(&mut self, graph: &TaskGraph) -> Result<TaskId, LabError> {
        self.ensure_open()?;
        submit_with_task_id(self, graph, None, true)
    }

    fn enqueue_idempotent(&mut self, graph: &TaskGraph, id: TaskId) -> Result<TaskId, LabError> {
        submit_with_task_id(self, graph, Some(id), false)
    }

    fn execute_enqueued(&mut self, id: &TaskId) -> Result<(), LabError> {
        run_graph(self, id)
    }

    fn cancel(&mut self, task_id: &TaskId) -> Result<(), LabError> {
        self.ensure_open()?;
        let at = self.now();
        let mut graph = load_graph(self, task_id)?;
        let mut touched = false;
        for node in graph.nodes.iter_mut() {
            if matches!(
                node.state,
                TaskState::Queued | TaskState::Blocked | TaskState::Retrying
            ) {
                node.state = TaskState::Cancelled;
                node.finished_at = Some(at.0);
                touched = true;
            }
        }
        persist_graph(self, task_id, &graph)?;
        task_state_mut(self).graphs.insert(task_id.clone(), graph);
        self.push_telemetry(
            TelemetryKind::Throughput,
            "cancel",
            if touched { 1.0 } else { 0.0 },
            at,
        );
        Ok(())
    }

    fn rerun(&mut self, task_id: &TaskId) -> Result<RunReport, LabError> {
        self.ensure_open()?;
        let at = self.now();
        let mut graph = load_graph(self, task_id)?;
        if graph.nodes.iter().any(|n| n.state == TaskState::Running) {
            reconcile_running_mine_nodes(self, task_id, &mut graph)?;
        }
        let started = at;
        let order = scheduler::topo_stored(&graph)?;
        let mut artifacts = Vec::new();
        let mut final_state = TaskState::Succeeded;
        for node_id in order {
            let idx = graph
                .node_index(&node_id)
                .ok_or_else(|| LabError::Internal("node missing from graph".into()))?;
            if graph.nodes[idx].state == TaskState::Succeeded {
                artifacts.extend(graph.nodes[idx].artifacts.clone());
                continue;
            }
            if execute_node(self, task_id, &mut graph, idx).is_err() {
                final_state = TaskState::Failed;
                break;
            }
            artifacts.extend(graph.nodes[idx].artifacts.clone());
        }
        task_state_mut(self).graphs.insert(task_id.clone(), graph);
        let finished = self.now();
        let latency = finished.0.saturating_sub(started.0) as f64;
        self.push_telemetry(TelemetryKind::Latency, "rerun", latency, finished);
        Ok(RunReport {
            task_id: task_id.clone(),
            state: final_state,
            started_at: started,
            finished_at: Some(finished),
            artifacts,
            audit_ids: Vec::new(),
        })
    }

    fn preflight(&self, batch: &ResearchBatch) -> PreflightReport {
        let inputs: Vec<String> = batch.tasks.iter().flat_map(|t| t.inputs.clone()).collect();
        let report = self.gate(&GateRequest {
            kind: GateKind::PreFlight,
            inputs,
        });
        PreflightReport {
            ok: matches!(report.verdict, GateVerdict::Pass),
            checks: report.checks,
            at: report.at,
        }
    }

    fn result(&self, task_id: &TaskId) -> Result<Report, LabError> {
        self.ensure_open()?;
        let bytes = self
            .checkpoint_store()
            .load(&checkpoint_key(task_id))
            .map_err(|_| LabError::TaskNotFound)?;
        let graph: StoredGraph = serde_json::from_slice(&bytes)
            .map_err(|e| LabError::Internal(format!("task state deserialize failed: {e}")))?;
        if let Some(node) = graph
            .nodes
            .iter()
            .find(|node| node.state == TaskState::Failed)
        {
            return Err(LabError::Internal(format!(
                "task '{}' failed: {}",
                node.spec.id.as_str(),
                node.error.as_deref().unwrap_or("unknown task failure")
            )));
        }
        for node in &graph.nodes {
            if node.spec.kind == TaskKind::MineRun {
                let registry = &self
                    .data_env()
                    .ok_or_else(|| {
                        LabError::Internal(
                            "MineRun replay requires the config-assembled Data registry".into(),
                        )
                    })?
                    .env
                    .registry;
                return scheduler::replay_mine_artifacts(&node.artifacts, &node.spec.id, registry)
                    .map(Report::Mine);
            }
            for artifact in &node.artifacts {
                if let Some(report) = decode_report_artifact(self, artifact)? {
                    return Ok(report);
                }
            }
        }
        Err(LabError::Internal(
            match task_state(self).and_then(|s| s.last_node_error.as_deref()) {
                Some(reason) => format!("task has no report artifact (node failed: {reason})"),
                None => "task has no report artifact".to_string(),
            },
        ))
    }

    fn results(&self, graph_id: &TaskId) -> Result<Vec<(TaskId, Report)>, LabError> {
        self.ensure_open()?;
        let bytes = self
            .checkpoint_store()
            .load(&checkpoint_key(graph_id))
            .map_err(|_| LabError::TaskNotFound)?;
        let graph: StoredGraph = serde_json::from_slice(&bytes)
            .map_err(|e| LabError::Internal(format!("task state deserialize failed: {e}")))?;
        let mut seen = HashSet::new();
        let mut reports = Vec::new();
        for node in &graph.nodes {
            if !seen.insert(node.spec.id.as_str().to_string()) {
                return Err(LabError::Internal(format!(
                    "duplicate task id '{}' in stored graph",
                    node.spec.id.as_str()
                )));
            }
            if node.state != TaskState::Succeeded {
                return Err(LabError::Internal(format!(
                    "task '{}' is not successfully complete ({:?}): {}",
                    node.spec.id.as_str(),
                    node.state,
                    node.error.as_deref().unwrap_or("no error detail")
                )));
            }
            if node.spec.kind == TaskKind::MineRun {
                let registry = &self
                    .data_env()
                    .ok_or_else(|| {
                        LabError::Internal(
                            "MineRun replay requires the config-assembled Data registry".into(),
                        )
                    })?
                    .env
                    .registry;
                let record =
                    scheduler::replay_mine_artifacts(&node.artifacts, &node.spec.id, registry)?;
                reports.push((node.spec.id.clone(), Report::Mine(record)));
                continue;
            }
            let mut node_report = None;
            for artifact in &node.artifacts {
                let Some(report) = decode_report_artifact(self, artifact)? else {
                    if artifact.starts_with("mine-input:") || artifact.starts_with("mine-source:") {
                        continue;
                    }
                    return Err(LabError::Internal(format!(
                        "task '{}' produced an unknown report artifact prefix",
                        node.spec.id.as_str()
                    )));
                };
                if node_report.replace(report).is_some() {
                    return Err(LabError::Internal(format!(
                        "task '{}' produced more than one recognized report artifact",
                        node.spec.id.as_str()
                    )));
                }
            }
            if let Some(report) = node_report {
                reports.push((node.spec.id.clone(), report));
            }
        }
        Ok(reports)
    }

    fn set_capital(&mut self, capital: f64) {
        task_state_mut(self).capital = Some(capital);
    }

    fn load_universes(&self) -> Result<BTreeMap<String, UniverseDefinition>, LabError> {
        load_universes_from_store(self.checkpoint_store())
    }

    fn universe_define(
        &mut self,
        name: &str,
        base_alias: &str,
        excludes: Vec<String>,
        liquidity: Option<String>,
    ) -> Result<UniverseDefinition, LabError> {
        self.ensure_open()?;
        if let Some(lq) = liquidity {
            return Err(LabError::Universe {
                detail: format!(
                    "liquidity filters are not implemented (DEBT-079: deferred to a \
                     production liquidity-filter batch — amount_20d is a time-series \
                     cross-section computation, not a membership table): {lq:?}"
                ),
            });
        }
        if name.trim().is_empty() {
            return Err(LabError::Universe {
                detail: "universe name must be non-empty".into(),
            });
        }
        for e in &excludes {
            if !alfars_data::legacy::research::universe::exclude_is_valid(e) {
                return Err(LabError::Universe {
                    detail: format!(
                        "unknown exclude {e:?}: closed vocabulary [\"st\", \"suspended\", \
                         \"bse\", \"listed_lt:<N>y\" (cr-065), \"prev_close_lt:<P>\" (cr-204)] \
                         (extension is a CR action)"
                    ),
                });
            }
        }
        let lake = configured_universe_lake(self)?;
        let base = lake.resolve_base(base_alias).map_err(universe_err)?;
        let axis_fingerprint = lake.axis_fingerprint().map_err(universe_err)?;
        let ingredients = lake.ingredient_fingerprints(&base).map_err(universe_err)?;
        let def = UniverseDefinition {
            name: name.to_string(),
            base_alias: base_alias.to_string(),
            base,
            excludes,
            axis_fingerprint,
            ingredients,
        };
        let _ = lake.resolve_selection(&def).map_err(universe_err)?;
        let mut defs = self.load_universes()?;
        match defs.get(name) {
            Some(existing) if *existing == def => {}
            Some(existing) => {
                return Err(LabError::Universe {
                    detail: format!(
                        "universe {name:?} already defined differently (base {}, \
                         excludes {:?}, axis {}); definitions are named anchors — \
                         use a new name or extend via CR",
                        existing.base, existing.excludes, existing.axis_fingerprint
                    ),
                });
            }
            None => {
                defs.insert(name.to_string(), def.clone());
                save_universes(self, &defs)?;
                self.set_participation_cache(None);
            }
        }
        if self.tushare_hooks().is_none() {
            install_default_tushare_hooks(self);
        }
        self.append_ritual(
            &format!("universe_define:{name}:{}", def.base),
            &AuditEventKind::ParamChange,
        )?;
        Ok(def)
    }

    fn universe_members(&self, name: &str, day: Date) -> Result<Vec<String>, LabError> {
        self.ensure_open()?;
        let defs = self.load_universes()?;
        let def = defs.get(name).ok_or_else(|| LabError::Universe {
            detail: format!(
                "universe {name:?} not defined (known: {:?})",
                defs.keys().collect::<Vec<_>>()
            ),
        })?;
        let ctx = self.research_ctx().ok_or_else(|| LabError::Lookahead {
            detail: "set_cutoff required before universe membership queries".into(),
        })?;
        let td = TradingDate::from_days(day.0 as u64);
        if !ctx.cutoff().admits_research_date(td) {
            let cutoff = self
                .epoch_cutoff()
                .map(|c| c.0.to_string())
                .unwrap_or_else(|| "?".into());
            return Err(LabError::Lookahead {
                detail: format!(
                    "membership day {} is beyond the research cutoff {cutoff} \
                     (fail-closed, no clamp)",
                    day.0
                ),
            });
        }
        let lake = configured_universe_lake(self)?;
        let selection = lake.resolve_selection(def).map_err(universe_err)?;
        let lake = if selection.resolved_base() == "free_cap_top(4000)"
            && !selection.sorted_excludes().is_empty()
            && selection
                .sorted_excludes()
                .iter()
                .all(|e| e.starts_with("listed_lt:"))
        {
            lake.with_listing_cutoff(research_panel_query(ctx)?.0, 512 * 1024 * 1024)
                .map_err(universe_err)?
        } else {
            lake
        };
        lake.members(&def.base, &def.excludes, day)
            .map_err(universe_err)
    }

    fn resolve_outside_participation(
        &mut self,
        name: &str,
        dates: &[TradingDate],
        symbols: &[String],
        cutoff: Timestamp,
    ) -> Result<Vec<bool>, LabError> {
        self.ensure_open()?;
        let defs = self.load_universes()?;
        let def = defs.get(name).ok_or_else(|| LabError::Universe {
            detail: format!(
                "universe {name:?} not defined (known: {:?})",
                defs.keys().collect::<Vec<_>>()
            ),
        })?;
        let n_dates = dates.len();
        let n_assets = symbols.len();
        if n_dates == 0 || n_assets == 0 {
            return Ok(Vec::new());
        }
        let cutoff_end_day =
            Date::from_days((cutoff.micros().saturating_sub(1) / 86_400_000_000) as u32);
        for d in dates {
            if *d > TradingDate::from(cutoff_end_day) {
                let d_str = Date::try_from(*d)
                    .ok()
                    .and_then(|c| chrono::NaiveDate::try_from(c).ok())
                    .map(|nd| nd.format("%Y-%m-%d").to_string())
                    .unwrap_or_else(|| format!("day-{}", d.days()));
                return Err(LabError::Lookahead {
                    detail: format!(
                        "backtest date {d_str} is beyond research cutoff (fail-closed, no clamp)",
                    ),
                });
            }
        }
        let lake = configured_universe_lake(self)?;
        let selection = lake.resolve_selection(def).map_err(universe_err)?;
        let decision_days: Vec<Date> = dates[..n_dates - 1]
            .iter()
            .map(|d| {
                Date::try_from(*d)
                    .map_err(|e| LabError::Internal(format!("invalid backtest decision date: {e}")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let decision_strs: Vec<String> = decision_days
            .iter()
            .map(|d| {
                chrono::NaiveDate::try_from(*d)
                    .map(|nd| nd.format("%Y-%m-%d").to_string())
                    .map_err(|e| LabError::Internal(format!("invalid backtest decision date: {e}")))
            })
            .collect::<Result<Vec<_>, _>>()?;

        if let Some(cached) = self.participation_cache().filter(|c| {
            c.universe_name == name
                && c.resolved_base == selection.resolved_base()
                && c.sorted_excludes == selection.sorted_excludes()
                && c.cutoff == Some(cutoff)
        }) && let (Some(c_days), Some(c_members)) = (
            cached.mask.get("days").and_then(|v| v.as_array()),
            cached.mask.get("members").and_then(|v| v.as_array()),
        ) && c_days.len() == c_members.len()
        {
            let day_to_row: HashMap<&str, usize> = c_days
                .iter()
                .enumerate()
                .filter_map(|(idx, v)| v.as_str().map(|s| (s, idx)))
                .collect();
            if decision_strs
                .iter()
                .all(|ds| day_to_row.contains_key(ds.as_str()))
            {
                let sym_to_axis: HashMap<&str, usize> = cached
                    .axis
                    .iter()
                    .enumerate()
                    .map(|(idx, s)| (s.as_str(), idx))
                    .collect();
                let col_map: Vec<Option<usize>> = symbols
                    .iter()
                    .map(|s| sym_to_axis.get(s.as_str()).copied())
                    .collect();
                let mut out = vec![true; n_dates * n_assets];
                for (t_dec, ds) in decision_strs.iter().enumerate() {
                    let c_row = day_to_row[ds.as_str()];
                    let bits = c_members[c_row].as_str().unwrap_or("").as_bytes();
                    let out_off = (t_dec + 1) * n_assets;
                    for (i, &axis_idx) in col_map.iter().enumerate() {
                        if let Some(a_idx) = axis_idx
                            && bits.get(a_idx).copied() == Some(b'1')
                        {
                            out[out_off + i] = false;
                        }
                    }
                }
                return Ok(out);
            }
        }

        let mask_rows = lake
            .participation_bounded(
                selection.resolved_base(),
                selection.sorted_excludes(),
                &decision_days,
                self.budget_max_threads(),
            )
            .map_err(universe_err)?;
        let mut out = vec![true; n_dates * n_assets];
        for (t_dec, (_, members)) in mask_rows.iter().enumerate() {
            let out_off = (t_dec + 1) * n_assets;
            for (i, sym) in symbols.iter().enumerate() {
                if members.contains(sym) {
                    out[out_off + i] = false;
                }
            }
        }

        if let Some(&last_decision_day) = decision_days.last() {
            let mut union = BTreeSet::new();
            for (_, members) in &mask_rows {
                union.extend(members.iter().cloned());
            }
            let axis: Vec<String> = union.into_iter().collect();
            let member_bits: Vec<String> = mask_rows
                .iter()
                .map(|(_, members)| {
                    axis.iter()
                        .map(|s| if members.contains(s) { '1' } else { '0' })
                        .collect()
                })
                .collect();
            let fingerprint = UniverseLake::participation_fingerprint(
                selection.resolved_base(),
                selection.sorted_excludes(),
                &mask_rows,
            );
            let est_bytes = (axis.iter().map(|s| s.len() + 24).sum::<usize>()
                + member_bits.iter().map(|s| s.len() + 24).sum::<usize>()
                + decision_strs.iter().map(|s| s.len() + 24).sum::<usize>()
                + fingerprint.len()) as u64;
            let mask = serde_json::json!({
                "fingerprint": fingerprint,
                "days": decision_strs,
                "axis": axis,
                "members": member_bits,
            });
            let selection_json = serde_json::json!({
                "resolved_base": selection.resolved_base(),
                "sorted_excludes": selection.sorted_excludes(),
                "semantics": "published-membership-minus-named-excludes",
            });
            self.set_participation_cache(Some(CachedParticipationMask {
                universe_name: name.to_string(),
                resolved_base: selection.resolved_base().to_string(),
                sorted_excludes: selection.sorted_excludes().to_vec(),
                window_start: decision_days[0],
                window_end: last_decision_day,
                cutoff: Some(cutoff),
                mask,
                selection: selection_json,
                axis,
                bytes: est_bytes,
            }));
        }
        Ok(out)
    }

    fn reserve_factor_candidate(
        &mut self,
        candidate: &FactorCandidateSpec,
    ) -> Result<FactorReservation, LabError> {
        reserve_factor_candidate(self, candidate)
    }

    fn universe_err_map(e: UniverseError) -> LabError {
        universe_err(e)
    }
}
