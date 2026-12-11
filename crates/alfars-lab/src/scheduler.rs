//! Task graph types and the synchronous scheduler core (lab-surface §1.1;
//! algo lab-orchestration A-01/A-03/A-04/A-05/A-07).

use std::collections::{HashMap, HashSet};

use sha2::{Digest, Sha256};

use alfars_audit::{AuditEngine, AuditEventKind, AuditPayload};
use alfars_contracts::domain_ids::expr::FactorDirection;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::{DataVersion, DatasetHandle, InstrumentId, SchemaVersion};
use alfars_core::time::{Clock, Frequency, ResearchCtx, TradingDate, VisibilityCtx};
use alfars_core::time::{Date, DateRange, Duration, ResearchCutoff, Timestamp};
use alfars_data::legacy::research::{
    LegacyResearchBoundCalendarExt, LegacyResearchEnvExt, ParticipationState,
    StablePanelVersion as DataStablePanelVersion, StateBenchmark, VersionedPanelInput,
};
use alfars_data::{
    AssembledDataEnv, ColumnSlice, DataError, FieldName, PanelInput, PanelPriceBasis, PanelSpec,
    PanelWire, Permission, PoolBase, PoolContract, SyncMode, SyncReceipt,
};
use alfars_diag::legacy::factor_evidence::{
    FactorEvidenceInput, FactorLabelSource, FactorPanelEvidence, LabelCaliber, PrefilterEvidence,
    SensitivityDeclaration, build_factor_label_evidence, strict_factor_test_bound,
};
use alfars_diag::legacy::screen::{
    FactorPanelInput, LayerSummary, LegSeries, LongShortSection, MarketPanelRef, ScreenFreezeEvent,
    ScreenMeasurementInput, ScreenProduct, ScreenResultInput, factor_test, screen_section_to_wire,
};
use alfars_executor::cost::CostConfig;
use alfars_executor::legacy::matching::MatchingDecl;
use alfars_executor::legacy::research::{
    BarComputeForm, LayerWeightSet, MarketInput, MatrixMarketInput, ResearchConfig, ResearchMode,
};
use alfars_executor::legacy::serial_matrix::{
    SerialMarketInputs, run_serial_matrix as run_strict_serial_matrix, summarize_additive_range,
};
use alfars_executor::{NavMode, T1CostDecl};
use alfars_expr::OperatorRegistry;
use alfars_expr::eval::{EvalEngine, ExprInput, PreparedEvalRequest};
use alfars_expr::legacy::qcut::{factor_qcut_labels_from_panel, signed_top_bottom_weights};
use alfars_expr::legacy::registry::{
    CheckedFactorContract, CoverageDecl, FactorContract, FactorRegistry, GateEvidence,
    MarketParams, MarketParamsDecl, PremiseDecl,
};
use alfars_expr::parse_checked_program;

use super::error::LabError;
use super::records::{
    BacktestReportRecord, BacktestRunRecord, ChronologicalEvaluationRecord,
    ChronologicalFoldRecord, CrossRunReuseRecord, EconomicResultRange, ExecutionReconcileReport,
    ExpectedFill, FactorAllocationBudget, FactorAllocationStage, FactorBacktestRecord,
    FactorBacktestResourcePlan, FactorBacktestSpec, FactorDateRange, FactorSet, FactorTagStore,
    FactorValueRecord, LayerScreenRecord, LegScreenRecord, LegacyStratRecord, LongShortRecord,
    MarketRoleBindings, MatrixScreenRecord, PortfolioRecord, RangeEvidence, StablePanelVersion,
    StoredPlanJson, WeightProvenanceWire, assemble_factor_weight_execution,
    to_executor_qcut_label_id, to_executor_qcut_provenance, to_executor_weight_view,
};
use alfars_contracts::alpha::signal::SignalMapping;
use alfars_portfolio::{PositionSemantics, RebalancePlan};
use alfars_strat::legacy::factor_warehouse::{LegacyStratContract, SynthesisMethod};

use alfars_mine::{
    MineExternalCompletionDecl, MineExternalSourceId, MineInputCheckpoint, MinePhase,
    MinePhaseInputRecord, MineRunRecord, MineRunRequest, MineRunSourceDecl, MineSourcePlanDecl,
    PanelFitnessEvaluator, PerturbationDecl, ProvenanceLog, gp_execution_decl, run_external_search,
    run_gp_search,
};

// ---------------------------------------------------------------------------
// Task identity and graph types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct TaskId(pub String);

impl TaskId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum TaskKind {
    DataSync,
    FactorRun,
    StratRun,
    BookRun,
    PortfolioRun,
    MineRun,
    DiagRun,
    RiskRun,
    ReportRun,
    Publish,
    Backup,
    FactorReserve,
    BacktestRun,
    ReconcileRun,
    MatrixScreenRun,
    FactorBacktestRun,
    FactorBatchRun,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum TaskState {
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
    Retrying,
    Blocked,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ErrorClass {
    Retryable,
    NonRetryable,
    Escalate,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RetryPolicy {
    pub error_class: ErrorClass,
    pub max_attempts: usize,
    pub backoff: Duration,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TaskSpec {
    pub id: TaskId,
    pub kind: TaskKind,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub retry: RetryPolicy,
    pub depends_on: Vec<TaskId>,
}

pub const PORTFOLIO_REQUEST_ENVELOPE_PREFIX: &str = "alfars-portfolio-request-v1:";
const PORTFOLIO_REQUEST_MAX_CANONICAL_BYTES: usize = 1_048_576;

fn portfolio_transport_format(found: impl Into<String>) -> LabError {
    LabError::Portfolio(
        alfars_portfolio::legacy::t4::T4PortfolioError::UnsupportedFormat {
            found: found.into(),
        },
    )
}

fn portfolio_transport_resource(detail: impl Into<String>) -> LabError {
    LabError::Portfolio(
        alfars_portfolio::legacy::t4::T4PortfolioError::ResourceLimit {
            detail: detail.into(),
        },
    )
}

fn base64url_value(byte: u8) -> Option<u8> {
    match byte {
        b'A'..=b'Z' => Some(byte - b'A'),
        b'a'..=b'z' => Some(byte - b'a' + 26),
        b'0'..=b'9' => Some(byte - b'0' + 52),
        b'-' => Some(62),
        b'_' => Some(63),
        _ => None,
    }
}

fn base64url_encoded_len(payload_bytes: usize) -> Option<usize> {
    let complete = payload_bytes.checked_div(3)?.checked_mul(4)?;
    complete.checked_add(match payload_bytes % 3 {
        0 => 0,
        1 => 2,
        2 => 3,
        _ => unreachable!("remainder modulo three"),
    })
}

fn encode_base64url_no_pad(bytes: &[u8]) -> Result<String, LabError> {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let encoded_len = base64url_encoded_len(bytes.len()).ok_or_else(|| {
        portfolio_transport_resource("Portfolio request base64url length overflows usize")
    })?;
    let mut encoded = Vec::new();
    encoded.try_reserve_exact(encoded_len).map_err(|_| {
        portfolio_transport_resource("unable to reserve Portfolio request base64url envelope")
    })?;
    let (chunks, remainder) = bytes.as_chunks::<3>();
    for chunk in chunks {
        encoded.push(ALPHABET[(chunk[0] >> 2) as usize]);
        encoded.push(ALPHABET[(((chunk[0] & 0x03) << 4) | (chunk[1] >> 4)) as usize]);
        encoded.push(ALPHABET[(((chunk[1] & 0x0f) << 2) | (chunk[2] >> 6)) as usize]);
        encoded.push(ALPHABET[(chunk[2] & 0x3f) as usize]);
    }
    match remainder {
        [] => {}
        [first] => {
            encoded.push(ALPHABET[(first >> 2) as usize]);
            encoded.push(ALPHABET[((first & 0x03) << 4) as usize]);
        }
        [first, second] => {
            encoded.push(ALPHABET[(first >> 2) as usize]);
            encoded.push(ALPHABET[(((first & 0x03) << 4) | (second >> 4)) as usize]);
            encoded.push(ALPHABET[((second & 0x0f) << 2) as usize]);
        }
        _ => unreachable!("chunks_exact remainder is shorter than three"),
    }
    debug_assert_eq!(encoded.len(), encoded_len);
    String::from_utf8(encoded).map_err(|_| {
        LabError::Internal("Portfolio base64url encoder emitted non-UTF-8 bytes".into())
    })
}

fn decode_base64url_no_pad(encoded: &str, maximum_bytes: usize) -> Result<Vec<u8>, LabError> {
    if encoded.is_empty() || encoded.as_bytes().contains(&b'=') {
        return Err(portfolio_transport_format(
            "malformed padded/empty alfars-portfolio-request-v1 envelope",
        ));
    }
    let complete = encoded.len() / 4;
    let remainder = encoded.len() % 4;
    if remainder == 1 {
        return Err(portfolio_transport_format(
            "malformed alfars-portfolio-request-v1 base64url length",
        ));
    }
    let decoded_len = complete
        .checked_mul(3)
        .and_then(|value| {
            value.checked_add(match remainder {
                0 => 0,
                2 => 1,
                3 => 2,
                _ => unreachable!("base64url remainder was validated"),
            })
        })
        .ok_or_else(|| {
            portfolio_transport_resource("Portfolio request decoded length overflows usize")
        })?;
    if decoded_len > maximum_bytes {
        return Err(portfolio_transport_resource(format!(
            "Portfolio request canonical bytes exceed the {maximum_bytes}-byte transport cap"
        )));
    }
    let mut decoded = Vec::new();
    decoded.try_reserve_exact(decoded_len).map_err(|_| {
        portfolio_transport_resource("unable to reserve decoded Portfolio request bytes")
    })?;

    let bytes = encoded.as_bytes();
    let complete_end = complete.checked_mul(4).ok_or_else(|| {
        portfolio_transport_resource("Portfolio request base64url index overflows usize")
    })?;
    for chunk in bytes[..complete_end].as_chunks::<4>().0 {
        let a = base64url_value(chunk[0]).ok_or_else(|| {
            portfolio_transport_format("invalid alfars-portfolio-request-v1 base64url alphabet")
        })?;
        let b = base64url_value(chunk[1]).ok_or_else(|| {
            portfolio_transport_format("invalid alfars-portfolio-request-v1 base64url alphabet")
        })?;
        let c = base64url_value(chunk[2]).ok_or_else(|| {
            portfolio_transport_format("invalid alfars-portfolio-request-v1 base64url alphabet")
        })?;
        let d = base64url_value(chunk[3]).ok_or_else(|| {
            portfolio_transport_format("invalid alfars-portfolio-request-v1 base64url alphabet")
        })?;
        decoded.push((a << 2) | (b >> 4));
        decoded.push((b << 4) | (c >> 2));
        decoded.push((c << 6) | d);
    }
    let tail = &bytes[complete_end..];
    if let [first, second, rest @ ..] = tail {
        let a = base64url_value(*first).ok_or_else(|| {
            portfolio_transport_format("invalid alfars-portfolio-request-v1 base64url alphabet")
        })?;
        let b = base64url_value(*second).ok_or_else(|| {
            portfolio_transport_format("invalid alfars-portfolio-request-v1 base64url alphabet")
        })?;
        if rest.is_empty() {
            if b & 0x0f != 0 {
                return Err(portfolio_transport_format(
                    "noncanonical alfars-portfolio-request-v1 base64url tail",
                ));
            }
            decoded.push((a << 2) | (b >> 4));
        } else if let [third] = rest {
            let c = base64url_value(*third).ok_or_else(|| {
                portfolio_transport_format("invalid alfars-portfolio-request-v1 base64url alphabet")
            })?;
            if c & 0x03 != 0 {
                return Err(portfolio_transport_format(
                    "noncanonical alfars-portfolio-request-v1 base64url tail",
                ));
            }
            decoded.push((a << 2) | (b >> 4));
            decoded.push((b << 4) | (c >> 2));
        }
    }
    debug_assert_eq!(decoded.len(), decoded_len);
    Ok(decoded)
}

pub fn encode_portfolio_request_envelope(
    request: &alfars_portfolio::legacy::t4::PortfolioRunRequest,
) -> Result<String, LabError> {
    request.validate().map_err(LabError::Portfolio)?;
    let maximum_bytes = request
        .max_artifact_bytes()
        .min(PORTFOLIO_REQUEST_MAX_CANONICAL_BYTES);
    let canonical_len = alfars_core::codec::wire::canonical_wire_len(request).map_err(|error| {
        LabError::Portfolio(alfars_portfolio::legacy::t4::T4PortfolioError::Internal {
            reason: format!("Portfolio request canonical length failed: {error}"),
        })
    })?;
    if canonical_len > maximum_bytes {
        return Err(portfolio_transport_resource(format!(
            "Portfolio request canonical bytes exceed the {maximum_bytes}-byte request cap"
        )));
    }
    let task_cap = request.max_task_allocation_bytes();
    if canonical_len > task_cap {
        return Err(portfolio_transport_resource(format!(
            "Portfolio request encoder requires {canonical_len} bytes, task cap is {task_cap}"
        )));
    }
    let canonical =
        alfars_core::codec::wire::canonical_wire_bounded(request, maximum_bytes.min(task_cap))
            .map_err(|error| {
                LabError::Portfolio(alfars_portfolio::legacy::t4::T4PortfolioError::Internal {
                    reason: format!("Portfolio request canonical encoding failed: {error}"),
                })
            })?;
    if canonical.len() != canonical_len {
        return Err(LabError::Internal(
            "Portfolio request canonical length changed during encoding".into(),
        ));
    }
    let payload = encode_base64url_no_pad(&canonical)?;
    let envelope_len = PORTFOLIO_REQUEST_ENVELOPE_PREFIX
        .len()
        .checked_add(payload.len())
        .ok_or_else(|| {
            portfolio_transport_resource("Portfolio request envelope length overflows usize")
        })?;
    let mut envelope = String::new();
    envelope.try_reserve_exact(envelope_len).map_err(|_| {
        portfolio_transport_resource("unable to reserve Portfolio request envelope")
    })?;
    envelope.push_str(PORTFOLIO_REQUEST_ENVELOPE_PREFIX);
    envelope.push_str(&payload);
    Ok(envelope)
}

pub fn decode_portfolio_request_envelope(
    envelope: &str,
) -> Result<alfars_portfolio::legacy::t4::PortfolioRunRequest, LabError> {
    let payload = envelope
        .strip_prefix(PORTFOLIO_REQUEST_ENVELOPE_PREFIX)
        .ok_or_else(|| portfolio_transport_format("unknown Portfolio request envelope format"))?;
    let maximum_encoded =
        base64url_encoded_len(PORTFOLIO_REQUEST_MAX_CANONICAL_BYTES).ok_or_else(|| {
            portfolio_transport_resource("Portfolio request encoded cap overflows usize")
        })?;
    if payload.len() > maximum_encoded {
        return Err(portfolio_transport_resource(
            "Portfolio request envelope exceeds the global transport cap",
        ));
    }
    let canonical = decode_base64url_no_pad(payload, PORTFOLIO_REQUEST_MAX_CANONICAL_BYTES)?;
    let request: alfars_portfolio::legacy::t4::PortfolioRunRequest =
        alfars_core::codec::wire::decode_canonical_wire(&canonical).map_err(|_| {
            portfolio_transport_format("noncanonical alfars-portfolio-request-v1 owner wire")
        })?;
    request.validate().map_err(LabError::Portfolio)?;
    let maximum_bytes = request
        .max_artifact_bytes()
        .min(PORTFOLIO_REQUEST_MAX_CANONICAL_BYTES);
    if canonical.len() > maximum_bytes {
        return Err(portfolio_transport_resource(format!(
            "Portfolio request canonical bytes exceed the decoded {maximum_bytes}-byte request cap"
        )));
    }
    Ok(request)
}

pub fn portfolio_request_from_task(
    spec: &TaskSpec,
) -> Result<alfars_portfolio::legacy::t4::PortfolioRunRequest, LabError> {
    if spec.kind != TaskKind::PortfolioRun || spec.inputs.len() != 1 {
        return Err(portfolio_transport_format(
            "PortfolioRun requires exactly one typed request envelope",
        ));
    }
    let request = decode_portfolio_request_envelope(&spec.inputs[0])?;
    let fingerprint = request
        .deterministic_fingerprint()
        .map_err(LabError::Portfolio)?;
    if spec.id.as_str() != format!("portfolio-{fingerprint}")
        || spec.outputs != [format!("portfolio-result:{fingerprint}")]
    {
        return Err(LabError::IdempotencyConflict {
            task_id: spec.id.as_str().to_string(),
        });
    }
    Ok(request)
}

#[derive(Debug, Clone, PartialEq)]
pub struct TaskGraph {
    pub tasks: Vec<TaskSpec>,
    pub edges: Vec<(TaskId, TaskId)>,
    pub version: String,
    pub concurrency_rules: Vec<ConcurrencyRule>,
}

/// Concurrency mutex declaration (algo A-07): exclusive tasks on the same
/// resource never run concurrently. The B4 synchronous scheduler satisfies
/// this structurally (sequential execution); the declaration is validated on
/// submit so a future async scheduler cannot silently overlap exclusive
/// tasks.
#[derive(Debug, Clone, PartialEq)]
pub struct ConcurrencyRule {
    pub task_id: TaskId,
    pub resource: String,
    pub exclusive: bool,
    pub priority: Option<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RunReport {
    pub task_id: TaskId,
    pub state: TaskState,
    pub started_at: Timestamp,
    pub finished_at: Option<Timestamp>,
    pub artifacts: Vec<String>,
    pub audit_ids: Vec<alfars_contracts::domain_ids::audit::ArchiveId>,
}

// ---------------------------------------------------------------------------
// Persisted task state (algo A-08: persistence is authoritative)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StoredNode {
    pub spec: TaskSpec,
    pub state: TaskState,
    pub started_at: u64,
    pub finished_at: Option<u64>,
    pub attempts: usize,
    pub artifacts: Vec<String>,
    pub audit_ids: Vec<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StoredGraph {
    pub storage_schema: String,
    pub version: String,
    pub nodes: Vec<StoredNode>,
    pub edges: Vec<(TaskId, TaskId)>,
    pub submitted_at: u64,
}

impl StoredGraph {
    pub fn retained_allocation_bytes(&self) -> Result<u64, LabError> {
        let overflow = || LabError::ResourceLimit {
            detail: "stored graph capacity accounting overflow".into(),
        };
        let mut bytes = 0_u64;
        let mut add = |count: usize, width: usize| -> Result<(), LabError> {
            let capacity = u64::try_from(count)
                .ok()
                .and_then(|count| count.checked_mul(u64::try_from(width).ok()?))
                .ok_or_else(overflow)?;
            bytes = bytes.checked_add(capacity).ok_or_else(overflow)?;
            Ok(())
        };
        add(1, std::mem::size_of::<Self>())?;
        add(self.storage_schema.capacity(), 1)?;
        add(self.version.capacity(), 1)?;
        add(self.nodes.capacity(), std::mem::size_of::<StoredNode>())?;
        add(
            self.edges.capacity(),
            std::mem::size_of::<(TaskId, TaskId)>(),
        )?;
        for (from, to) in &self.edges {
            add(from.0.capacity(), 1)?;
            add(to.0.capacity(), 1)?;
        }
        for node in &self.nodes {
            add(node.spec.id.0.capacity(), 1)?;
            for strings in [
                &node.spec.inputs,
                &node.spec.outputs,
                &node.artifacts,
                &node.audit_ids,
            ] {
                add(strings.capacity(), std::mem::size_of::<String>())?;
                for string in strings {
                    add(string.capacity(), 1)?;
                }
            }
            add(
                node.spec.depends_on.capacity(),
                std::mem::size_of::<TaskId>(),
            )?;
            for dependency in &node.spec.depends_on {
                add(dependency.0.capacity(), 1)?;
            }
            if let Some(error) = &node.error {
                add(error.capacity(), 1)?;
            }
        }
        Ok(bytes)
    }

    pub fn from_graph(graph: &TaskGraph, at: Timestamp) -> Self {
        let nodes = graph
            .tasks
            .iter()
            .map(|spec| StoredNode {
                spec: spec.clone(),
                state: TaskState::Queued,
                started_at: 0,
                finished_at: None,
                attempts: 0,
                artifacts: Vec::new(),
                audit_ids: Vec::new(),
                error: None,
            })
            .collect();
        Self {
            storage_schema: "lab-graph.v1".into(),
            version: graph.version.clone(),
            nodes,
            edges: graph.edges.clone(),
            submitted_at: at.0,
        }
    }

    pub fn node_index(&self, id: &TaskId) -> Option<usize> {
        self.nodes.iter().position(|n| n.spec.id == *id)
    }
}

// ---------------------------------------------------------------------------
// Validation and deterministic topological order (A-01/A-03)
// ---------------------------------------------------------------------------

/// A-01: non-empty graph, unique task ids, edge endpoints exist, acyclic.
pub fn validate_graph(graph: &TaskGraph) -> Result<(), LabError> {
    if graph.tasks.is_empty() {
        return Err(LabError::Internal("task graph must be non-empty".into()));
    }
    let mut ids = HashSet::new();
    for task in &graph.tasks {
        if !ids.insert(task.id.clone()) {
            return Err(LabError::Internal(format!(
                "duplicate task id '{}'",
                task.id.as_str()
            )));
        }
    }
    for (a, b) in &graph.edges {
        if !ids.contains(a) || !ids.contains(b) {
            return Err(LabError::Internal(
                "edge endpoint references unknown task".into(),
            ));
        }
        if a == b {
            return Err(LabError::Internal("self edge is rejected".into()));
        }
    }
    // A-07: an exclusive resource may be claimed by at most one rule.
    let mut exclusive_resources: HashMap<&str, &str> = HashMap::new();
    for rule in &graph.concurrency_rules {
        if rule.exclusive {
            if let Some(prev) = exclusive_resources.get(rule.resource.as_str()) {
                return Err(LabError::Internal(format!(
                    "exclusive resource '{}' claimed by both '{prev}' and '{}'",
                    rule.resource,
                    rule.task_id.as_str()
                )));
            }
            exclusive_resources.insert(rule.resource.as_str(), rule.task_id.as_str());
        }
    }
    let order = topo(graph)?;
    if order.len() != graph.tasks.len() {
        return Err(LabError::Internal("task graph contains a cycle".into()));
    }
    Ok(())
}

/// Deterministic Kahn order: predecessors from `depends_on` + `edges`
/// (edge `(a, b)` means `a` completes before `b`); ties keep declaration
/// order (A-03).
pub fn topo(graph: &TaskGraph) -> Result<Vec<TaskId>, LabError> {
    let mut preds: HashMap<TaskId, Vec<TaskId>> = HashMap::new();
    let mut indegree: HashMap<TaskId, usize> = HashMap::new();
    for task in &graph.tasks {
        indegree.insert(task.id.clone(), 0);
    }
    for task in &graph.tasks {
        for dep in &task.depends_on {
            preds.entry(dep.clone()).or_default().push(task.id.clone());
            let deg = indegree.get_mut(&task.id).ok_or_else(|| {
                LabError::Internal(format!(
                    "missing indegree entry for task '{}'",
                    task.id.as_str()
                ))
            })?;
            *deg += 1;
        }
    }
    for (a, b) in &graph.edges {
        preds.entry(a.clone()).or_default().push(b.clone());
        let deg = indegree.get_mut(b).ok_or_else(|| {
            LabError::Internal(format!(
                "edge target '{}' not present in task graph",
                b.as_str()
            ))
        })?;
        *deg += 1;
    }
    // Stable scan keeps declaration order for same-level nodes.
    let mut done: HashSet<TaskId> = HashSet::new();
    let mut order = Vec::new();
    while order.len() < graph.tasks.len() {
        let mut progressed = false;
        for task in &graph.tasks {
            if done.contains(&task.id) {
                continue;
            }
            let deg = indegree.get(&task.id).copied().ok_or_else(|| {
                LabError::Internal(format!(
                    "missing indegree entry for task '{}'",
                    task.id.as_str()
                ))
            })?;
            if deg == 0 {
                done.insert(task.id.clone());
                order.push(task.id.clone());
                if let Some(next) = preds.get(&task.id) {
                    for n in next {
                        let next_deg = indegree.get_mut(n).ok_or_else(|| {
                            LabError::Internal(format!(
                                "missing indegree entry for dependent task '{}'",
                                n.as_str()
                            ))
                        })?;
                        *next_deg = next_deg.checked_sub(1).ok_or_else(|| {
                            LabError::Internal(format!(
                                "indegree underflow for task '{}'",
                                n.as_str()
                            ))
                        })?;
                    }
                }
                progressed = true;
            }
        }
        if !progressed {
            break; // cycle
        }
    }
    Ok(order)
}

/// Same order applied to a persisted graph.
pub fn topo_stored(graph: &StoredGraph) -> Result<Vec<TaskId>, LabError> {
    let ids: Vec<TaskId> = graph.nodes.iter().map(|n| n.spec.id.clone()).collect();
    let mut preds: HashMap<TaskId, Vec<TaskId>> = HashMap::new();
    let mut indegree: HashMap<TaskId, usize> = HashMap::new();
    for id in &ids {
        indegree.insert(id.clone(), 0);
    }
    for node in &graph.nodes {
        for dep in &node.spec.depends_on {
            preds
                .entry(dep.clone())
                .or_default()
                .push(node.spec.id.clone());
            let deg = indegree.get_mut(&node.spec.id).ok_or_else(|| {
                LabError::Internal(format!(
                    "missing indegree entry for stored task '{}'",
                    node.spec.id.as_str()
                ))
            })?;
            *deg += 1;
        }
    }
    for (a, b) in &graph.edges {
        preds.entry(a.clone()).or_default().push(b.clone());
        let deg = indegree.get_mut(b).ok_or_else(|| {
            LabError::Internal(format!(
                "edge target '{}' not present in stored graph",
                b.as_str()
            ))
        })?;
        *deg += 1;
    }
    let mut done: HashSet<TaskId> = HashSet::new();
    let mut order = Vec::new();
    while order.len() < graph.nodes.len() {
        let mut progressed = false;
        for node in &graph.nodes {
            if done.contains(&node.spec.id) {
                continue;
            }
            let deg = indegree.get(&node.spec.id).copied().ok_or_else(|| {
                LabError::Internal(format!(
                    "missing indegree entry for stored task '{}'",
                    node.spec.id.as_str()
                ))
            })?;
            if deg == 0 {
                done.insert(node.spec.id.clone());
                order.push(node.spec.id.clone());
                if let Some(next) = preds.get(&node.spec.id) {
                    for n in next {
                        let next_deg = indegree.get_mut(n).ok_or_else(|| {
                            LabError::Internal(format!(
                                "missing indegree entry for dependent stored task '{}'",
                                n.as_str()
                            ))
                        })?;
                        *next_deg = next_deg.checked_sub(1).ok_or_else(|| {
                            LabError::Internal(format!(
                                "indegree underflow for stored task '{}'",
                                n.as_str()
                            ))
                        })?;
                    }
                }
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }
    Ok(order)
}

// ---------------------------------------------------------------------------
// Node dispatch (workstation wiring matrix)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct TaskOutcome {
    pub artifacts: Vec<String>,
    pub audit_ids: Vec<String>,
}

/// Node artifacts and audit identities returned by each real task station.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FactorEvidenceJson {
    pub definition_doc: String,
    pub inspection_report: String,
    pub code_id: String,
    pub dependency_data: Vec<u64>,
    pub version: String,
    pub author: String,
}

/// Data refs JSON (cr-044): the data-contract channel for FactorRun / BacktestRun. The version is
/// declared in `data_version`; an individual input may carry its own `version` to express a mismatch (I-26).
/// cr-057beta §E/spec §3.8: the envelope is omittable for PURE pool-ref inputs (the version
/// single-sources from the Pool slice); any inline input without the envelope is an explicit Err.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DataVersionRef {
    pub dataset: u64,
    pub schema_major: u32,
    pub schema_minor: u32,
    pub fingerprint: String,
    pub created_at: u64,
    pub supersedes: Option<Box<DataVersionRef>>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ColumnValueRef {
    pub name: String,
    pub values: Vec<f64>,
    // cr-057alpha §A-bis: field-level missing — row-aligned within this
    // column, mirroring `ColumnSlice.missing`'s per-column shape.
    pub missing: Vec<Option<String>>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ColumnRef {
    pub dataset: u64,
    pub window_start: u32,
    pub window_end: u32,
    pub rows: Vec<u64>,
    pub columns: Vec<ColumnValueRef>,
    pub version: Option<DataVersionRef>,
}

/// cr-057beta §E: the PoolRef input form (additive extension) — the station
/// slices the Pool by dataset name + bounded window + canonical columns
/// instead of consuming inline values. `window` is a mandatory bounded
/// YYYY-MM-DD pair (an unbounded trigger is not constructible, §I OOM
/// discipline); the declared per-input `data_version` is omitted — the
/// version binds to the slice-returned version (single source: Pool +
/// Archive version chain, spec §3.8 station note).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PoolRef {
    pub dataset: String,
    /// cr-064: the instrument this ref reads (table datasets carry many
    /// instruments per row store; the per-symbol dataset identity is
    /// retired). Symbol code form ("000001.SZ"), resolved to the stable
    /// instrument id at slice time.
    pub instrument: String,
    pub window: (String, String),
    pub columns: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorPoolInput {
    pub pool: PoolRef,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorDataRefs {
    #[serde(default)]
    pub direction: Option<String>,
    /// cr-066: the per-run named-universe reference. When present, the
    /// run's research universe is FULLY specified by that PIT universe —
    /// the session set_universe filter is overridden (never intersected);
    /// the panel axis is the universe's window member union and the
    /// per-day participation mask rides the request.
    #[serde(default)]
    pub universe: Option<String>,
    /// cr-066: the materialized participation mask (union axis + per-day
    /// bit rows + fingerprint), injected alongside the refs so a rerun of
    /// an already-injected graph is self-contained. Required whenever
    /// `universe` is present (fail-closed on absence).
    #[serde(default)]
    pub mask: Option<FactorUniverseMask>,
    /// Data-resolved named selection. FactorRun recomputes its real mask from
    /// the lake before a stable release/evaluation id may be stamped.
    #[serde(default)]
    pub selection: Option<FactorUniverseSelection>,
    /// The dependent strict backtest's `max_task_allocation_bytes`, injected
    /// by the Lab at FactorRun submission when a FactorBacktestRun node
    /// depends on this run. `None` (standalone FactorRun) keeps the previous
    /// uncapped behaviour; chunking still bounds the transient either way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_task_allocation_bytes: Option<u64>,
    pub inputs: Vec<FactorPoolInput>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorUniverseSelection {
    pub resolved_base: String,
    pub sorted_excludes: Vec<String>,
    pub semantics: String,
}

/// cr-066: the envelope-carried participation mask. `days` is the window's
/// trading-day axis ("YYYY-MM-DD", ascending — the same calendar authority
/// the panel assembly uses), `axis` the union member symbols in axis
/// order, `members` one '0'/'1' bitstring per day over the axis.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorUniverseMask {
    pub fingerprint: String,
    pub days: Vec<String>,
    pub axis: Vec<String>,
    pub members: Vec<String>,
}

/// cr-057beta §E: a data-refs input is either the legacy inline `ColumnRef`
/// form (untouched) or the `PoolRef` form. Untagged: the inline JSON shape
/// is byte-identical (the dataset handle u64 vs the dataset name String
/// disambiguates the variants; a malformed input is an explicit parse Err).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
pub enum DataRefInput {
    Inline(ColumnRef),
    Pool(PoolRef),
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DataRefs {
    /// The declared version envelope. Mandatory for inline inputs (their
    /// fallback version, I-26); omitted for pure pool-ref inputs — the
    /// version single-sources from the Pool slice (spec §3.8 station note).
    #[serde(default)]
    pub data_version: Option<DataVersionRef>,
    /// cr-058 v9: factor direction instance metadata (binding-injected;
    /// "long" default = pre-v9 semantics, no neg normalization).
    #[serde(default)]
    pub direction: Option<String>,
    /// cr-058 v6: dataset provenance override — pool-ref inputs carry the
    /// dataset name themselves; inline runs may declare it here so the
    /// factor record still carries provenance (empty = no provenance).
    #[serde(default)]
    pub dataset: Option<String>,
    pub inputs: Vec<DataRefInput>,
}

fn version_to_data_version(v: &DataVersionRef) -> DataVersion {
    DataVersion {
        dataset: DatasetHandle::new(v.dataset),
        schema: SchemaVersion {
            major: v.schema_major,
            minor: v.schema_minor,
        },
        fingerprint: v.fingerprint.clone(),
        created_at: Timestamp::from_micros(v.created_at),
        supersedes: v
            .supersedes
            .as_ref()
            .map(|s| Box::new(version_to_data_version(s))),
    }
}

fn missing_from_string(s: &str) -> MissingReason {
    match s {
        "NotTradable" => MissingReason::NotTradable,
        "Zero" => MissingReason::Zero,
        _ => MissingReason::Missing,
    }
}

fn column_to_slice(c: &ColumnRef, version: &DataVersion) -> Result<ColumnSlice, LabError> {
    if c.rows.is_empty() {
        return Err(LabError::Internal(
            "data refs input must have non-empty rows".into(),
        ));
    }
    let window = DateRange::new(
        Date::from_days(c.window_start),
        Date::from_days(c.window_end),
    )
    .ok_or_else(|| LabError::Internal("invalid data refs window".into()))?;
    let rows = c.rows.iter().map(|d| TradingDate::from_days(*d)).collect();
    let columns = c
        .columns
        .iter()
        .map(|col| (FieldName::new(col.name.clone()), col.values.clone()))
        .collect();
    let missing = c
        .columns
        .iter()
        .map(|col| {
            (
                FieldName::new(col.name.clone()),
                col.missing
                    .iter()
                    .map(|m| m.as_deref().map(missing_from_string))
                    .collect(),
            )
        })
        .collect();
    Ok(ColumnSlice {
        dataset: DatasetHandle::new(c.dataset),
        window,
        rows,
        columns,
        missing,
        marks: vec![],
        version: version.clone(),
    })
}

/// T1 (cr-039): FactorRegister station wiring — the expression enters the syntax gate via parse_program,
/// FactorContract is assembled (FactorId is assigned by register; the placeholder id 0 is never exposed),
/// and the six-evidence gate runs in FactorRegistry::register; artifact = "factor:<id>".
pub fn run_factor_register(
    inputs: &[String],
    registry: &mut FactorRegistry,
    tags: &mut FactorTagStore,
) -> Result<String, LabError> {
    if inputs.is_empty() {
        return Err(LabError::Internal(
            "FactorRegister inputs must be [<expression>, <evidence json>, <market>, <tags json>?] or [\"screen\", <tags json>]".into(),
        ));
    }
    // Screen query (cr-042): ScreenConfig -> FactorSet; Screen queries belong
    // to FactorRegister (lab-surface vocabulary ruling).
    if inputs[0] == "screen" {
        if inputs.len() < 2 {
            return Err(LabError::Internal(
                "screen query inputs must be [\"screen\", <tags json>]".into(),
            ));
        }
        let required: Vec<String> = serde_json::from_str(&inputs[1])
            .map_err(|e| LabError::Internal(format!("screen tags json invalid: {e}")))?;
        let set = FactorSet::screen(registry, tags, &required, 0);
        let artifact = serde_json::to_string(&set)
            .map_err(|e| LabError::Internal(format!("factorset json invalid: {e}")))?;
        return Ok(format!("factorset:{artifact}"));
    }
    if inputs.len() < 3 {
        return Err(LabError::Internal(
            "FactorRegister inputs must be [<expression>, <evidence json>, <market>]".into(),
        ));
    }
    let operators = OperatorRegistry::platform();
    let expr = parse_checked_program(&inputs[0], &operators)
        .map_err(|e| LabError::Internal(format!("expression parse failed: {e:?}")))?;
    let ev: FactorEvidenceJson = serde_json::from_str(&inputs[1])
        .map_err(|e| LabError::Internal(format!("evidence json invalid: {e}")))?;
    let market = inputs[2].clone();
    let output_freq = expr.root_frequency();
    let operator_refs = expr
        .operator_construction_closure()
        .iter()
        .map(|entry| entry.operator().clone())
        .collect();
    let contract = FactorContract {
        id: alfars_contracts::domain_ids::expr::FactorId::unassigned(), // register immediately overrides the assignment (cr-044 opaque)
        expression: expr.into_normalized(),
        output_freq,
        market_params: MarketParamsDecl {
            markets: vec![MarketParams {
                market,
                params: vec![],
                version: "v1".into(),
            }],
        },
        coverage: CoverageDecl {
            covered_range: None,
            min_coverage: 0.0,
            expected_missing_ratio: 0.0,
            changes_watch: false,
        },
        premise: PremiseDecl { premises: vec![] },
        dependencies: vec![],
        cs_pipeline: None,
        operator_refs,
    };
    let evidence = GateEvidence {
        definition_doc: ev.definition_doc,
        inspection_report: ev.inspection_report,
        code_id: ev.code_id,
        dependency_data: ev.dependency_data.into_iter().map(DatasetHandle).collect(),
        version: ev.version,
        author: ev.author,
    };
    let checked_contract = CheckedFactorContract::check(contract, &operators)
        .map_err(|e| LabError::Internal(format!("contract check rejected: {e:?}")))?;
    let id = registry
        .register_checked(checked_contract, &evidence)
        .map_err(|e| LabError::Internal(format!("register rejected: {e:?}")))?;
    if inputs.len() >= 4 {
        let factor_tags: Vec<String> = serde_json::from_str(&inputs[3])
            .map_err(|e| LabError::Internal(format!("tags json invalid: {e}")))?;
        tags.insert(id.as_u64(), factor_tags);
    }
    Ok(format!("factor:{}", id.as_u64()))
}

/// cr-042 T4: BookRun station — real signals + declarations -> Book (covariance passed in explicitly;
/// RiskService is the production covariance source, and the station accepts an explicit cov shape to stay testable).
pub fn run_book(inputs: &[String]) -> Result<String, LabError> {
    if inputs.len() < 8 {
        return Err(LabError::Internal(
            "BookRun inputs must be [<signals>, <objective>, <ladder>, <solver>, <constraints>, <cov>, <signal_version>, <mapping>]".into(),
        ));
    }
    let sig: serde_json::Value = serde_json::from_str(&inputs[0])
        .map_err(|e| LabError::Internal(format!("signals json invalid: {e}")))?;
    let rows: Vec<alfars_core::time::TradingDate> = sig["rows"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_u64())
                .map(alfars_core::time::TradingDate::from_days)
                .collect()
        })
        .unwrap_or_default();
    let instruments: Vec<alfars_core::ids::InstrumentId> = sig["instruments"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_u64())
                .map(alfars_core::ids::InstrumentId::new)
                .collect()
        })
        .unwrap_or_default();
    let values: Vec<f64> = sig["values"]
        .as_array()
        .map(|a| a.iter().filter_map(|v| v.as_f64()).collect())
        .unwrap_or_default();
    let missing = vec![None; values.len()];
    let signal_values =
        alfars_contracts::alpha::signal::SignalValues::new(rows, instruments, values, missing)
            .map_err(|e| LabError::Internal(format!("signal values invalid: {e}")))?;
    let objective: alfars_book::legacy::optimizer::ObjectiveFunction =
        serde_json::from_str(&inputs[1])
            .map_err(|e| LabError::Internal(format!("objective json invalid: {e}")))?;
    let ladder: alfars_book::legacy::optimizer::RelaxLadder = serde_json::from_str(&inputs[2])
        .map_err(|e| LabError::Internal(format!("ladder json invalid: {e}")))?;
    let solver: alfars_book::legacy::optimizer::SolverDecl = serde_json::from_str(&inputs[3])
        .map_err(|e| LabError::Internal(format!("solver json invalid: {e}")))?;
    let constraints: alfars_book::legacy::optimizer::OptimizerConstraints =
        serde_json::from_str(&inputs[4])
            .map_err(|e| LabError::Internal(format!("constraints json invalid: {e}")))?;
    let covv: serde_json::Value = serde_json::from_str(&inputs[5])
        .map_err(|e| LabError::Internal(format!("cov json invalid: {e}")))?;
    let model = alfars_risk::RiskModelId::new(covv["model"].as_u64().unwrap_or(0));
    let at = alfars_core::time::Timestamp::from_micros(covv["at"].as_u64().unwrap_or(0));
    let flat: Vec<f64> = covv["matrix"]
        .as_array()
        .map(|a| a.iter().filter_map(|v| v.as_f64()).collect())
        .unwrap_or_default();
    let dim = (flat.len() as f64).sqrt() as usize;
    let cov = alfars_risk::CovarianceView {
        model,
        at,
        covariance: alfars_risk::CovarianceMatrix::try_new(dim, flat)
            .map_err(|e| LabError::Internal(format!("cov matrix shape invalid: {e}")))?,
        version: covv["version"].as_str().unwrap_or("v1").to_string(),
        asset_keys: Vec::new(),
        declaration: alfars_risk::LedoitWolfDeclaration {
            lookback_sessions: 2,
            minimum_observations: 2,
        },
        input_fingerprint: String::new(),
        shrinkage: 0.0,
        producer_code_hash: String::new(),
    };
    let signal_version = inputs[6].to_string();
    let mapping: SignalMapping = serde_json::from_str(&inputs[7])
        .map_err(|e| LabError::Internal(format!("mapping json invalid: {e}")))?;

    let mut opt = alfars_book::legacy::optimizer::Optimizer::new();
    opt.declare_objective(&objective)
        .map_err(|e| LabError::Internal(format!("objective declaration rejected: {e:?}")))?;
    opt.declare_relax_ladder(&ladder)
        .map_err(|e| LabError::Internal(format!("ladder declaration rejected: {e:?}")))?;
    opt.declare_solver(&solver)
        .map_err(|e| LabError::Internal(format!("solver declaration rejected: {e:?}")))?;
    let signal = StaticSignal {
        values: signal_values,
        version: signal_version,
    };
    let (book, weights) = opt
        .optimize(&signal, &mapping, &constraints, &cov)
        .map_err(|e| LabError::Internal(format!("optimize failed: {e:?}")))?;
    // Book carries metadata only: the weight matrix is
    // persisted as an artifact, and Book references weights_artifact (not part of the fingerprint).
    let weights_json = serde_json::to_string(&weights)
        .map_err(|e| LabError::Internal(format!("weights json invalid: {e}")))?;
    let weights_artifact = alfars_mine::source::simple_hash(&weights_json).to_string();
    let artifact = serde_json::json!({
        "format_version": "v1",
        "fingerprint": book.fingerprint(),
        "rebalance_dates": book.rebalance_dates().iter().map(|d| d.0).collect::<Vec<_>>(),
        "assets": book.assets().iter().map(|a| a.0).collect::<Vec<_>>(),
        "source": format!("{:?}", book.source()),
        "weights_artifact": weights_artifact,
        "weights": weights,
    })
    .to_string();
    Ok(format!("book:{artifact}"))
}

/// cr-042 T4: Portfolio assembly (single-book identity).
pub fn run_portfolio(inputs: &[String]) -> Result<String, LabError> {
    if inputs.is_empty() {
        return Err(LabError::Internal(
            "Portfolio inputs must be [<book artifact json>]".into(),
        ));
    }
    let v: serde_json::Value = serde_json::from_str(&inputs[0])
        .map_err(|e| LabError::Internal(format!("book artifact json invalid: {e}")))?;
    let fingerprint = v["fingerprint"].as_str().unwrap_or("").to_string();
    let snapshot_hash = alfars_mine::source::simple_hash(&fingerprint).to_string();
    let record = PortfolioRecord {
        book_fingerprint: fingerprint,
        snapshot_hash,
        format_version: "v1".into(),
        at: 0,
    };
    let artifact = serde_json::to_string(&record)
        .map_err(|e| LabError::Internal(format!("portfolio json invalid: {e}")))?;
    Ok(format!("portfolio:{artifact}"))
}

/// Static signal carrier for the BookRun station (cr-042).
struct StaticSignal {
    values: alfars_contracts::alpha::signal::SignalValues,
    version: String,
}

impl alfars_contracts::alpha::signal::Signal for StaticSignal {
    fn evaluate(
        &self,
        _ctx: &alfars_contracts::alpha::signal::SignalCtx,
    ) -> Result<
        alfars_contracts::alpha::signal::SignalValues,
        alfars_contracts::alpha::signal::SignalError,
    > {
        Ok(self.values.clone())
    }
    fn info_set(&self) -> alfars_contracts::alpha::signal::InfoSet {
        alfars_contracts::alpha::signal::InfoSet::All
    }
    fn health(&self) -> alfars_contracts::alpha::signal::SignalHealth {
        alfars_contracts::alpha::signal::SignalHealth::new(
            Some(alfars_core::time::Timestamp::from_micros(0)),
            0.0,
        )
    }
    fn version(&self) -> String {
        self.version.clone()
    }
}

/// T3 (cr-042): StratRun station — strategy declaration assembly (SynthesizeConfig -> Strat):
/// factor set + SynthesisMethod + SignalMapping are declarative, producing StratRecord
/// (fingerprint-freeze semantics live in StratContract); fitting/signal synthesis arrive with T4/T5.
pub fn run_strat(inputs: &[String], registry: &FactorRegistry) -> Result<String, LabError> {
    if inputs.len() < 3 {
        return Err(LabError::Internal(
            "StratRun inputs must be [<release ids json>, <method json>, <mapping json>]".into(),
        ));
    }
    let release_ids: Vec<alfars_contracts::domain_ids::expr::FactorReleaseId> =
        serde_json::from_str(&inputs[0])
            .map_err(|e| LabError::Internal(format!("release ids json invalid: {e}")))?;
    if release_ids.is_empty() {
        return Err(LabError::Internal(
            "StratRun requires at least one release id".into(),
        ));
    }
    let mut unique = release_ids.clone();
    unique.sort();
    unique.dedup();
    if unique.len() != release_ids.len() {
        return Err(LabError::Internal(
            "StratRun release ids must be unique".into(),
        ));
    }
    let mut common_scope: Option<alfars_expr::legacy::factor_warehouse::FactorUseScope> = None;
    let mut handles = Vec::new();
    handles
        .try_reserve_exact(release_ids.len())
        .map_err(|_| LabError::ResourceLimit {
            detail: "strategy factor-handle allocation failed".to_string(),
        })?;
    for release_id in &release_ids {
        let scope = registry.use_scope(release_id).ok_or_else(|| {
            LabError::Internal(format!(
                "unknown factor release id: {}",
                release_id.as_str()
            ))
        })?;
        if let Some(common) = &common_scope {
            if common.market_params != scope.market_params
                || common.universe != scope.universe
                || common.output_frequency != scope.output_frequency
            {
                return Err(LabError::Internal(
                    "strategy factor releases must share one market, universe, and frequency"
                        .to_string(),
                ));
            }
        } else {
            common_scope = Some(scope.clone());
        }
        handles.push(
            registry
                .resolve_active_for(release_id, &scope)
                .map_err(|error| {
                    LabError::Internal(format!(
                        "factor release is not active for strategy use: {error:?}"
                    ))
                })?,
        );
    }
    let method: SynthesisMethod = serde_json::from_str(&inputs[1])
        .map_err(|e| LabError::Internal(format!("method json invalid: {e}")))?;
    let mapping: SignalMapping = serde_json::from_str(&inputs[2])
        .map_err(|e| LabError::Internal(format!("mapping json invalid: {e}")))?;
    let sampling = super::records::default_sampling();
    let missing = super::records::default_missing();
    let contract = LegacyStratContract::new(
        method.clone(),
        mapping.clone(),
        sampling,
        missing.clone(),
        "strat-run",
    );
    let record = LegacyStratRecord {
        fingerprint: contract.fingerprint(),
        release_ids,
        method,
        mapping,
        sampling,
        missing,
        at: 0,
    };
    let artifact = serde_json::to_string(&record)
        .map_err(|e| LabError::Internal(format!("strat json invalid: {e}")))?;
    drop(handles);
    Ok(format!("strat:{artifact}"))
}

/// cr-068 (I-19~I-22): DiagRun station — the envelope is `[<factor_id>]`
/// and the measurement inputs resolve from the task-graph dependency chain:
/// the FactorRun artifact (required) plus the MatrixScreenRun artifact
/// (optional). The pre-cr-068 flat-array envelope ([fid, values, returns])
/// is retired (spec diag-surface §4: it produced a prefix-expansion pseudo
/// IC, forbidden by I-19) and is rejected with an explicit error naming the
/// new form. Artifact = "diag:<json>".
pub fn run_diag(
    inputs: &[String],
    dep_artifacts: &[String],
    registry: &FactorRegistry,
    clock: &dyn Clock,
    data_env: Option<&mut LabDataEnv>,
    research_ctx: Option<ResearchCtx>,
) -> Result<String, LabError> {
    if inputs.is_empty() || inputs.len() > 2 {
        return Err(LabError::Internal(
            "DiagRun flat-array envelope retired (cr-068, spec diag-surface §4): inputs must be [<factor_id>, optional <inference_lag>] with FactorRun and strict FactorBacktestRun dependencies".into(),
        ));
    }
    let fid: u64 = inputs[0]
        .parse()
        .map_err(|_| LabError::Internal("factor id must be an integer".into()))?;
    let fid = registry
        .resolve_u64(fid)
        .ok_or_else(|| LabError::Internal("factor id not registered".into()))?;
    let env = data_env.ok_or_else(|| {
        LabError::Internal(
            "DiagRun requires a config-assembled data environment (cr-068 panel inputs)".into(),
        )
    })?;
    let factor_json = dep_artifacts
        .iter()
        .find_map(|artifact| artifact.strip_prefix("factorvalue:"))
        .ok_or_else(|| {
            LabError::Internal(
                "DiagRun requires a FactorRun dependency artifact (factorvalue:); declare the FactorRun node in depends_on".into(),
            )
        })?;
    let factor_record =
        FactorValueRecord::decode(factor_json, Some(&env.env.registry)).map_err(|error| {
            LabError::Internal(format!("DiagRun factor artifact invalid: {error:?}"))
        })?;
    let backtest_json = dep_artifacts
        .iter()
        .filter_map(|artifact| artifact.strip_prefix("factorbacktest:"))
        .collect::<Vec<_>>();
    if backtest_json.len() > 1 {
        return Err(LabError::Internal(
            "DiagRun accepts exactly one strict FactorBacktest dependency".into(),
        ));
    }
    let screen_record = dep_artifacts
        .iter()
        .find_map(|artifact| artifact.strip_prefix("matrixscreen:"))
        .map(|json| MatrixScreenRecord::decode(json, Some(&env.env.registry)))
        .transpose()
        .map_err(|error| {
            LabError::Internal(format!("DiagRun screen artifact invalid: {error:?}"))
        })?;
    if let Some(backtest_json) = backtest_json.first() {
        let research_ctx = research_ctx.ok_or_else(|| {
            LabError::Internal("strict DiagRun requires AlfarsLab.set_cutoff()".into())
        })?;
        let backtest = FactorBacktestRecord::decode(backtest_json).map_err(|error| {
            LabError::Internal(format!("DiagRun factor backtest invalid: {error:?}"))
        })?;
        if factor_record.id() != fid.as_u64()
            || backtest.factor_id != fid.as_u64().to_string()
            || backtest.factor_instance != factor_record.deterministic_fingerprint()
        {
            return Err(LabError::Internal(
                "DiagRun factor/backtest/call identity mismatch".into(),
            ));
        }
        let label_budget = backtest
            .resource_plan
            .allocations
            .iter()
            .find(|allocation| allocation.stage == FactorAllocationStage::PositionReturnPanel)
            .map(|allocation| allocation.allocation_budget_bytes)
            .ok_or_else(|| LabError::Internal("DiagRun label allocation is absent".into()))?;
        let label_source =
            assemble_factor_label_source(env, &factor_record, label_budget, research_ctx)?;
        let label = build_factor_label_evidence(
            &label_source,
            LabelCaliber::SameDateCloseOverExRightPrevClose,
        )
        .map_err(|error| diag_resource_error("DiagRun label evidence", error))?;
        let factor_evidence = FactorPanelEvidence {
            schema_version: "factor-panel-evidence.v1".into(),
            factor_id: fid.clone(),
            factor_key: backtest.factor_key.clone(),
            factor_instance: backtest.factor_instance.clone(),
            expression: factor_record.expression().into(),
            direction: backtest.direction,
            market: factor_record.market().into(),
            universe: backtest.universe.clone(),
            cutoff_fingerprint: backtest.cutoff_fingerprint.clone(),
            generation: backtest.generation,
            code_git_hash: backtest.code_git_hash.clone(),
            panel: factor_record.panel_wire().clone(),
            input_version: factor_record.stable_input_version().clone(),
            mask_fingerprint: factor_record.mask_fingerprint(),
            deterministic_fingerprint: factor_record.deterministic_fingerprint().into(),
        };
        let strict_input = FactorEvidenceInput {
            factor: factor_evidence,
            label,
            backtest: &backtest,
            prefilter: screen_record
                .as_ref()
                .map(|record| record as &dyn PrefilterEvidence),
            inference_lag: inputs
                .get(1)
                .map(|value| value.parse::<usize>())
                .transpose()
                .map_err(|_| LabError::Internal("DiagRun inference lag must be usize".into()))?
                .unwrap_or(1),
            sensitivity: SensitivityDeclaration::NoDeclaredHyperparameters,
        };
        let output = strict_factor_test_bound(&fid, &strict_input)
            .map_err(|error| diag_resource_error("strict factor test failed", error))?;
        let artifact = output.encode().map_err(|error| {
            LabError::Internal(format!("strict factor output encode failed: {error:?}"))
        })?;
        return Ok(format!("diag:{artifact}"));
    }
    let wire = factor_record.panel_wire();
    let market = match &screen_record {
        Some(record) => market_ref_from_screen(record)?,
        None => assemble_market_ref(env, factor_record.market(), wire, research_ctx)?,
    };
    let panel = FactorPanelInput {
        dates: wire.dates.clone(),
        instruments: wire.instruments.clone(),
        values: wire.values.clone(),
        missing: wire.missing.clone(),
        mask_fingerprint: factor_record.mask_fingerprint(),
        market,
    };
    let input = match &screen_record {
        Some(record) => ScreenMeasurementInput::ScreenResult(ScreenResultInput {
            panel,
            screen: screen_product_of(record),
        }),
        None => ScreenMeasurementInput::FactorPanel(panel),
    };
    let cutoff = research_ctx
        .map(|ctx| ctx.cutoff())
        .unwrap_or(ResearchCutoff::Instant(clock.now()));
    let report = factor_test(cutoff, &fid, &input);
    let artifact = serde_json::json!({
        "factor": fid,
        "ic": report.ic,
        "icir": report.icir,
        "ic_positive_ratio": report.ic_positive_ratio,
        "ic_series": report
            .ic_series
            .iter()
            .map(|(d, v)| (d.days(), *v))
            .collect::<Vec<_>>(),
        "decay": report.decay.map(|d| format!("{d:?}")),
        "sample_size": report.sample_size,
        // cr-068: full screen section wire (layers/legs/projections/
        // benchmark/excess/monotonicity/freeze_events) — the lab result
        // projection re-materializes it field-faithfully (I-20).
        "screen": report.screen.as_ref().map(screen_section_to_wire),
    })
    .to_string();
    Ok(format!("diag:{artifact}"))
}

/// cr-068: the screen's own canonical market panel (same binding + mask the
/// T1 kernel consumed) — the vwap channel extraction. Channel order
/// close/vwap/amount is fixed by the MatrixScreen assembly and validated at
/// record decode.
fn market_ref_from_screen(record: &MatrixScreenRecord) -> Result<MarketPanelRef, LabError> {
    let wire = &record.market_panel;
    let cells = wire.dates.len() * wire.instruments.len();
    if wire.channel_count != 3 || wire.values.len() != 3 * cells {
        return Err(LabError::Internal(
            "matrix screen market panel must carry close/vwap/amount channels".into(),
        ));
    }
    Ok(MarketPanelRef {
        dates: wire.dates.clone(),
        instruments: wire.instruments.clone(),
        vwap: wire.values[cells..2 * cells].to_vec(),
    })
}

/// cr-068: a DiagRun without a screen artifact still needs the T+1 return
/// panel — resolved through the same `[[data.market_inputs]]` binding the
/// MatrixScreen assembly uses (same panel spec family, vwap channel only),
/// with the window extended to the next trading day so the last factor
/// day's forward return is derivable. Fail-closed: no binding / no cutoff =
/// named error. The membership mask is NOT overlaid here — the IC family's
/// mask authority is the factor panel's own missing plane (I-19).
fn assemble_market_ref(
    env: &mut LabDataEnv,
    market: &str,
    factor_wire: &PanelWire,
    research_ctx: Option<ResearchCtx>,
) -> Result<MarketPanelRef, LabError> {
    let research_ctx = research_ctx.ok_or_else(|| {
        LabError::Internal("DiagRun market panel assembly requires AlfarsLab.set_cutoff()".into())
    })?;
    let calendar = env.env.bound_calendar().map_err(|error| {
        LabError::Internal(format!(
            "DiagRun requires the config-assembled BoundCalendar: {error:?}"
        ))
    })?;
    let dates = &factor_wire.dates;
    let instruments = &factor_wire.instruments;
    let first = dates
        .first()
        .ok_or_else(|| LabError::Internal("DiagRun factor panel has an empty date axis".into()))?;
    let last = dates
        .last()
        .ok_or_else(|| LabError::Internal("DiagRun factor panel has an empty date axis".into()))?;
    // T+1 tail: extend the window to the next trading day after the factor
    // window end (an absent tail day simply leaves the last day's forward
    // return underivable — the day is omitted, never fabricated).
    let probe = DateRange::new(
        Date::from_days(last.days() as u32 + 1),
        Date::from_days(last.days() as u32 + 16),
    )
    .ok_or_else(|| LabError::Internal("DiagRun tail probe window invalid".into()))?;
    let tail = calendar.semantics().trading_days_in(probe);
    let end = tail.first().copied().unwrap_or(*last);
    let window = DateRange::new(
        Date::from_days(first.days() as u32),
        Date::from_days(end.days() as u32),
    )
    .ok_or_else(|| LabError::Internal("DiagRun market window invalid".into()))?;
    // vwap-only panel (the IC return source) + adj_factor for the backward
    // adjustment — the same price basis as the screen's market assembly.
    let input_fields = vec![FieldName::new("vwap"), FieldName::new("adj_factor")];
    let output_fields = vec![FieldName::new("vwap")];
    let market_binding = env
        .env
        .market_input(market, Frequency::D1)
        .map_err(|error| {
            LabError::Internal(format!("DiagRun market binding missing: {error:?}"))
        })?;
    let mut panel_inputs = Vec::with_capacity(instruments.len());
    for instrument in instruments {
        let dataset = env
            .env
            .registry
            .resolve(market_binding.dataset())
            .map_err(|error| {
                LabError::Internal(format!(
                    "DiagRun market dataset {:?} is not registered: {error:?}",
                    market_binding.dataset()
                ))
            })?;
        panel_inputs.push(PanelInput::new(dataset, *instrument, input_fields.clone()));
    }
    let (as_of, ctx) = research_panel_query(research_ctx)?;
    let panel_spec = PanelSpec::try_new(
        &env.env.registry,
        &env.env.symbol_ids,
        market.to_string(),
        panel_inputs,
        output_fields,
        window,
        as_of,
        Frequency::D1,
        None,
        alfars_data::Usage::Research,
        alfars_data::PanelPriceBasis::BackwardAdjusted {
            anchor: alfars_data::AdjustmentAnchor::FirstValid,
        },
    )
    .map_err(|error| LabError::Internal(format!("DiagRun market panel spec invalid: {error:?}")))?;
    let panel = env
        .pool
        .panel(&ctx, &calendar, &panel_spec)
        .map_err(|error| {
            LabError::Internal(format!("DiagRun market panel assembly failed: {error:?}"))
        })?;
    if panel.instruments() != instruments.as_slice()
        || panel.dates().len() < dates.len()
        || panel.dates()[..dates.len()] != dates[..]
    {
        return Err(LabError::Internal(
            "DiagRun market panel axes must cover the factor axes as an exact prefix".into(),
        ));
    }
    let vwap_values = panel
        .field_values(&FieldName::new("vwap"))
        .map_err(|error| LabError::Internal(format!("DiagRun vwap channel missing: {error:?}")))?;
    let vwap_missing = panel
        .field_missing(&FieldName::new("vwap"))
        .map_err(|error| LabError::Internal(format!("DiagRun vwap channel missing: {error:?}")))?;
    let vwap = vwap_values
        .iter()
        .zip(vwap_missing.iter())
        .map(|(value, reason)| if reason.is_none() { Some(*value) } else { None })
        .collect();
    Ok(MarketPanelRef {
        dates: panel.dates().to_vec(),
        instruments: panel.instruments().to_vec(),
        vwap,
    })
}

pub(super) fn assemble_factor_label_source(
    env: &mut LabDataEnv,
    factor: &FactorValueRecord,
    budget: u64,
    research_ctx: ResearchCtx,
) -> Result<FactorLabelSource, LabError> {
    let calendar = env.env.bound_calendar().map_err(|error| {
        LabError::Internal(format!("DiagRun label calendar unavailable: {error:?}"))
    })?;
    let factor_dates = factor.dates();
    let first = factor_dates
        .first()
        .ok_or_else(|| LabError::Internal("DiagRun factor date axis is empty".into()))?;
    let last = factor_dates
        .last()
        .ok_or_else(|| LabError::Internal("DiagRun factor date axis is empty".into()))?;
    let (as_of, ctx) = research_panel_query(research_ctx)?;
    let window = DateRange::new(
        Date::from_days(first.days() as u32),
        Date::from_days(last.days() as u32),
    )
    .ok_or_else(|| LabError::Internal("DiagRun label window invalid".into()))?;
    let binding = env
        .env
        .market_input(factor.market(), Frequency::D1)
        .map_err(|error| LabError::Internal(format!("DiagRun label binding: {error:?}")))?;
    let dataset = env
        .env
        .registry
        .resolve(binding.dataset())
        .map_err(|error| LabError::Internal(format!("DiagRun label dataset: {error:?}")))?;
    let fields = vec![FieldName::new("close"), FieldName::new("prev_close")];
    let inputs = factor
        .instruments()
        .iter()
        .map(|instrument| PanelInput::new(dataset, *instrument, fields.clone()))
        .collect::<Vec<_>>();
    let spec = PanelSpec::try_new(
        &env.env.registry,
        &env.env.symbol_ids,
        factor.market().into(),
        inputs,
        fields,
        window,
        as_of,
        Frequency::D1,
        None,
        alfars_data::Usage::Research,
        PanelPriceBasis::Raw,
    )
    .map_err(|error| LabError::Internal(format!("DiagRun label spec: {error:?}")))?;
    let panel = env
        .factor_panel(&ctx, &calendar, &spec, Some(budget))
        .map_err(|error| data_resource_error("DiagRun label panel", error))?;
    if panel.instruments() != factor.instruments() || panel.dates() != factor_dates {
        return Err(LabError::Internal(
            "DiagRun position-return panel axes do not exactly match FactorRun".into(),
        ));
    }
    let wire = panel.core().to_wire();
    let mut factor_participation = Vec::new();
    factor_participation
        .try_reserve_exact(factor.panel_wire().missing.len())
        .map_err(|_| LabError::ResourceLimit {
            detail: "DiagRun factor-participation reservation failed".into(),
        })?;
    factor_participation.extend(
        factor
            .panel_wire()
            .missing
            .iter()
            .map(|reason| !matches!(reason, Some(MissingReason::NotInUniverse))),
    );
    let version = DataStablePanelVersion::from_runtime(
        panel.version(),
        panel.dates(),
        panel.instruments(),
        &env.env.registry,
        "1d",
        factor.mask_fingerprint(),
        Some("factor-label-raw-close-prev-close.v2".into()),
    )
    .map_err(|error| LabError::Internal(format!("DiagRun label version: {error:?}")))?;
    // The wire and stable version own everything needed below. Release the
    // two native source planes before hashing and building label evidence.
    drop(panel);
    FactorLabelSource::new(
        factor.market().into(),
        factor_dates.to_vec(),
        factor.instruments().to_vec(),
        factor_participation,
        factor.mask_fingerprint(),
        wire,
        version,
    )
    .map_err(|error| LabError::Internal(format!("DiagRun label source: {error:?}")))
}

/// cr-068: lab record -> diag screen product conversion (field-faithful;
/// the executor report is rebuilt field by field from the record
/// projection).
fn screen_product_of(record: &MatrixScreenRecord) -> ScreenProduct {
    let report_of = |r: &BacktestReportRecord| alfars_executor::BacktestReport {
        dates: r.dates.iter().map(|d| TradingDate::from_days(*d)).collect(),
        annualized_return: r.annualized_return,
        sharpe_ratio: r.sharpe_ratio,
        max_drawdown: r.max_drawdown,
        turnover: r.turnover,
        weight_turnover: r.weight_turnover,
        win_rate: r.win_rate,
        calmar_ratio: r.calmar_ratio,
        periods_per_year: r.periods_per_year,
    };
    let leg_of = |leg: &LegScreenRecord| LegSeries {
        nav: leg.nav.clone(),
        returns: leg.returns.clone(),
        report: report_of(&leg.report),
    };
    ScreenProduct {
        layers: record
            .layers
            .iter()
            .map(|layer| LayerSummary {
                bin: layer.bin,
                nav: layer.nav.clone(),
                returns: layer.returns.clone(),
                report: report_of(&layer.report),
            })
            .collect(),
        long_short: LongShortSection {
            nav: record.long_short.nav.clone(),
            returns: record.long_short.returns.clone(),
            report: report_of(&record.long_short.report),
            spread: record.long_short.spread,
            long_leg: leg_of(&record.long_short.long_leg),
            short_leg: leg_of(&record.long_short.short_leg),
            direction: record.long_short.direction.clone(),
        },
        freeze_events: record
            .diagnostics
            .as_ref()
            .map(|diagnostics| {
                diagnostics
                    .freeze_events
                    .iter()
                    .map(|event| ScreenFreezeEvent {
                        matrix: event.matrix.clone(),
                        instrument: event.instrument,
                        start: event.start,
                        end: event.end,
                        days: event.days,
                    })
                    .collect()
            })
            .unwrap_or_default(),
    }
}

fn mine_hash<T: serde::Serialize>(domain: &[u8], value: &T) -> Result<String, LabError> {
    let bytes = serde_json::to_vec(value)
        .map_err(|error| LabError::Internal(format!("Mine identity encoding failed: {error}")))?;
    let mut hash = Sha256::new();
    hash.update(domain);
    hash.update((bytes.len() as u64).to_be_bytes());
    hash.update(bytes);
    Ok(format!("{:x}", hash.finalize()))
}

pub fn mine_execution_instance_id(
    graph_id: &TaskId,
    graph_submitted_at: u64,
    node_id: &TaskId,
    request_fingerprint: &str,
) -> Result<String, LabError> {
    mine_hash(
        b"alfars.mine-execution-instance\0",
        &(
            graph_id.as_str(),
            graph_submitted_at,
            node_id.as_str(),
            request_fingerprint,
        ),
    )
}

pub fn mine_input_checkpoint_key(execution_instance_id: &str) -> alfars_persistence::Checkpoint {
    alfars_persistence::Checkpoint::new(format!("lab.mine.input.{execution_instance_id}"))
}

pub(super) fn mine_phase_evaluator(
    phase: &MinePhaseInputRecord,
    registry: &alfars_data::DatasetRegistry,
) -> Result<PanelFitnessEvaluator, LabError> {
    let (panel, returns, version) = mine_phase_evaluator_inputs(phase, registry)?;
    Ok(PanelFitnessEvaluator::new(panel, returns, "CN", version))
}

#[cfg(test)]
pub(super) fn named_mine_phase_evaluator_bound(
    phase: &MinePhaseInputRecord,
    registry: &alfars_data::DatasetRegistry,
    participation: alfars_expr::eval::Participation,
    max_cache_bytes: u64,
) -> Result<PanelFitnessEvaluator, LabError> {
    let (panel, returns, version) = mine_phase_evaluator_inputs(phase, registry)?;
    PanelFitnessEvaluator::new_with_participation(
        panel,
        returns,
        "CN",
        version,
        participation,
        max_cache_bytes,
    )
    .map_err(|error| LabError::Internal(format!("named Mine evaluator: {error:?}")))
}

fn mine_phase_evaluator_inputs(
    phase: &MinePhaseInputRecord,
    registry: &alfars_data::DatasetRegistry,
) -> Result<
    (
        alfars_data::Panel,
        Vec<ColumnSlice>,
        alfars_core::ids::DataVersion,
    ),
    LabError,
> {
    phase
        .validate()
        .map_err(|error| LabError::Internal(format!("Mine phase owner invalid: {error}")))?;
    let panel = phase
        .candidate_input_version
        .try_into_panel(&phase.candidate_panel, registry)
        .map_err(|error| {
            LabError::Internal(format!("Mine candidate panel replay failed: {error:?}"))
        })?;
    let dates = phase.label_evidence.panel.dates.clone();
    let instruments = phase.label_evidence.panel.instruments.clone();
    let first = dates
        .first()
        .ok_or_else(|| LabError::Internal("Mine label date axis is empty".into()))?;
    let last = dates
        .last()
        .ok_or_else(|| LabError::Internal("Mine label date axis is empty".into()))?;
    let first_date = Date::try_from(*first)
        .map_err(|e| LabError::Internal(format!("Mine label start date invalid: {e}")))?;
    let last_date = Date::try_from(*last)
        .map_err(|e| LabError::Internal(format!("Mine label end date invalid: {e}")))?;
    let window = DateRange::new(first_date, last_date)
        .ok_or_else(|| LabError::Internal("Mine label window is invalid".into()))?;
    let mut returns = Vec::new();
    returns
        .try_reserve_exact(instruments.len())
        .map_err(|_| LabError::ResourceLimit {
            detail: "Mine return-column roster allocation failed".into(),
        })?;
    for (instrument_offset, instrument) in instruments.iter().enumerate() {
        let lineage = panel
            .version()
            .inputs()
            .iter()
            .find(|input| input.instrument() == *instrument)
            .ok_or_else(|| {
                LabError::Internal("Mine candidate input lineage is incomplete".into())
            })?;
        let mut values = Vec::new();
        let mut missing = Vec::new();
        values
            .try_reserve_exact(dates.len())
            .map_err(|_| LabError::ResourceLimit {
                detail: "Mine label value allocation failed".into(),
            })?;
        missing
            .try_reserve_exact(dates.len())
            .map_err(|_| LabError::ResourceLimit {
                detail: "Mine label missing-plane allocation failed".into(),
            })?;
        for date_offset in 0..dates.len() {
            let cell = date_offset * instruments.len() + instrument_offset;
            match phase.label_evidence.panel.values[cell] {
                Some(value) if value.is_finite() => {
                    values.push(value);
                    missing.push(None);
                }
                _ => {
                    values.push(f64::NAN);
                    missing.push(Some(MissingReason::Missing));
                }
            }
        }
        returns.push(ColumnSlice {
            dataset: lineage.version().dataset,
            window,
            rows: dates.clone(),
            columns: vec![(FieldName::new("return"), values)],
            missing: vec![(FieldName::new("return"), missing)],
            marks: Vec::new(),
            version: lineage.version().clone(),
        });
    }
    let data_version = panel
        .version()
        .inputs()
        .first()
        .ok_or_else(|| LabError::Internal("Mine candidate panel has no lineage".into()))?
        .version()
        .clone();
    Ok((panel, returns, data_version))
}

/// Resolve the closed Expr/Data vocabulary before any panel capture,
/// credential access, checkpoint write, or external request.
pub(super) fn preflight_mine_operator_request(request: &MineRunRequest) -> Result<(), LabError> {
    let operators = OperatorRegistry::platform();
    if let Some(unknown) = request
        .operators
        .iter()
        .find(|operator| operators.resolve(operator).is_none())
    {
        return Err(LabError::DependencyFailed {
            task: "MineRun".into(),
            reason: format!("unknown Expr operator {unknown:?}"),
        });
    }
    Ok(())
}

pub(super) fn preflight_mine_data_request(
    request: &MineRunRequest,
    env: Option<&LabDataEnv>,
) -> Result<(), LabError> {
    let env = env.ok_or_else(|| {
        LabError::Internal("MineRun requires a config-assembled data environment".into())
    })?;
    if let Some(unknown) = request
        .universe
        .iter()
        .find(|instrument| !env.env.symbol_ids.contains_key(instrument))
    {
        return Err(LabError::Universe {
            detail: format!("MineRun instrument id {unknown} is not registered"),
        });
    }
    preflight_mine_data_fields(request, env)
}

pub(super) fn preflight_mine_data_fields(
    request: &MineRunRequest,
    env: &LabDataEnv,
) -> Result<(), LabError> {
    let binding =
        env.env
            .market_input("CN", Frequency::D1)
            .map_err(|error| LabError::DependencyFailed {
                task: "MineRun".into(),
                reason: format!("CN-D1 market binding is unavailable: {error:?}"),
            })?;
    let dataset = env
        .env
        .registry
        .resolve(binding.dataset())
        .map_err(|error| LabError::DependencyFailed {
            task: "MineRun".into(),
            reason: format!("CN-D1 dataset is unavailable: {error:?}"),
        })?;
    let metadata =
        env.env
            .registry
            .panel_metadata(&dataset)
            .map_err(|error| LabError::DependencyFailed {
                task: "MineRun".into(),
                reason: format!("CN-D1 dataset contract is unavailable: {error:?}"),
            })?;
    if metadata.market != "CN" || metadata.frequency != Frequency::D1 {
        return Err(LabError::DependencyFailed {
            task: "MineRun".into(),
            reason: "MineRun market dataset is not the configured CN-D1 owner".into(),
        });
    }
    for field in request
        .fields
        .iter()
        .map(String::as_str)
        .chain(["close", "prev_close"])
    {
        if !metadata
            .contract
            .fields
            .iter()
            .any(|declared| declared.name.as_str() == field)
        {
            return Err(LabError::DependencyFailed {
                task: "MineRun".into(),
                reason: format!("unknown CN-D1 field {field:?}"),
            });
        }
    }
    Ok(())
}

pub(super) fn assemble_mine_phase(
    request: &MineRunRequest,
    phase: MinePhase,
    request_fingerprint: &str,
    env: &mut LabDataEnv,
    research_ctx: ResearchCtx,
) -> Result<MinePhaseInputRecord, LabError> {
    let window = match phase {
        MinePhase::Train => request.train,
        MinePhase::Validation => request.validation,
    };
    let calendar = env
        .env
        .bound_calendar()
        .map_err(|error| LabError::Internal(format!("MineRun calendar unavailable: {error:?}")))?;
    let binding = env
        .env
        .market_input("CN", Frequency::D1)
        .map_err(|error| LabError::Internal(format!("MineRun D1 route missing: {error:?}")))?;
    let dataset = env
        .env
        .registry
        .resolve(binding.dataset())
        .map_err(|error| {
            LabError::Internal(format!("MineRun market dataset missing: {error:?}"))
        })?;
    let mut instruments = request
        .universe
        .iter()
        .copied()
        .map(InstrumentId::new)
        .collect::<Vec<_>>();
    instruments.sort();
    instruments.dedup();
    if instruments.len() != request.universe.len()
        || instruments
            .iter()
            .any(|instrument| !env.env.symbol_ids.contains_key(&instrument.as_u64()))
    {
        return Err(LabError::Universe {
            detail: "MineRun universe must contain unique registered instrument ids".into(),
        });
    }
    let explicit = PoolContract {
        base: PoolBase::Explicit(instruments.clone()),
        include_delisted: false,
        permission_floor: Permission::Full,
        mask_fingerprint: None,
    };
    let (as_of, visibility) = research_panel_query(research_ctx)?;
    let mut candidate_fields = request
        .fields
        .iter()
        .map(FieldName::new)
        .collect::<Vec<_>>();
    candidate_fields.sort_by(|left, right| left.as_str().cmp(right.as_str()));
    let candidate_inputs = instruments
        .iter()
        .map(|instrument| PanelInput::new(dataset, *instrument, candidate_fields.clone()))
        .collect::<Vec<_>>();
    let candidate_spec = PanelSpec::try_new(
        &env.env.registry,
        &env.env.symbol_ids,
        "CN".into(),
        candidate_inputs,
        candidate_fields,
        window,
        as_of,
        Frequency::D1,
        Some(explicit.clone()),
        alfars_data::Usage::Research,
        PanelPriceBasis::Raw,
    )
    .map_err(|error| LabError::Internal(format!("Mine candidate panel spec: {error:?}")))?;
    // The aggregate Mine plan already accounts for simultaneous panel, wire,
    // label, retained-owner, and scoring carriers. Each Data owner therefore
    // receives the task cap as its individual hard ceiling rather than an
    // arbitrary one-third split that can reject an otherwise valid plan.
    let panel_budget = request.max_task_allocation_bytes;
    let candidate = env
        .pool
        .panel_bounded(&visibility, &calendar, &candidate_spec, panel_budget)
        .map_err(|error| data_resource_error("Mine candidate panel", error))?;

    let label_fields = vec![FieldName::new("close"), FieldName::new("prev_close")];
    let label_inputs = instruments
        .iter()
        .map(|instrument| PanelInput::new(dataset, *instrument, label_fields.clone()))
        .collect::<Vec<_>>();
    let label_spec = PanelSpec::try_new(
        &env.env.registry,
        &env.env.symbol_ids,
        "CN".into(),
        label_inputs,
        label_fields,
        window,
        as_of,
        Frequency::D1,
        Some(explicit),
        alfars_data::Usage::Research,
        PanelPriceBasis::Raw,
    )
    .map_err(|error| LabError::Internal(format!("Mine label panel spec: {error:?}")))?;
    let label = env
        .pool
        .panel_bounded(&visibility, &calendar, &label_spec, panel_budget)
        .map_err(|error| data_resource_error("Mine label panel", error))?;
    assemble_mine_phase_panels(
        request,
        phase,
        request_fingerprint,
        &env.env.registry,
        research_ctx,
        candidate,
        label,
    )
}

/// Shared legacy and fresh-process capture assembly. The label kernel and
/// candidate participation semantics remain identical for both input owners.
pub(super) fn assemble_mine_phase_panels(
    request: &MineRunRequest,
    phase: MinePhase,
    request_fingerprint: &str,
    registry: &alfars_data::DatasetRegistry,
    research_ctx: ResearchCtx,
    candidate: alfars_data::Panel,
    label: alfars_data::Panel,
) -> Result<MinePhaseInputRecord, LabError> {
    assemble_mine_phase_panels_bound(
        request,
        phase,
        request_fingerprint,
        registry,
        research_ctx,
        candidate,
        label,
        None,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)] // Named capture adds the immutable Data participation owner.
pub(super) fn assemble_named_mine_phase_panels(
    request: &MineRunRequest,
    phase: MinePhase,
    request_fingerprint: &str,
    registry: &alfars_data::DatasetRegistry,
    research_ctx: ResearchCtx,
    candidate: alfars_data::Panel,
    label: alfars_data::Panel,
    participation: &alfars_expr::eval::Participation,
) -> Result<MinePhaseInputRecord, LabError> {
    assemble_mine_phase_panels_bound(
        request,
        phase,
        request_fingerprint,
        registry,
        research_ctx,
        candidate,
        label,
        Some(participation),
    )
}

#[allow(clippy::too_many_arguments)] // Shared assembly preserves the existing seven-argument capture contract.
fn assemble_mine_phase_panels_bound(
    request: &MineRunRequest,
    phase: MinePhase,
    request_fingerprint: &str,
    registry: &alfars_data::DatasetRegistry,
    research_ctx: ResearchCtx,
    candidate: alfars_data::Panel,
    label: alfars_data::Panel,
    named_participation: Option<&alfars_expr::eval::Participation>,
) -> Result<MinePhaseInputRecord, LabError> {
    let window = match phase {
        MinePhase::Train => request.train,
        MinePhase::Validation => request.validation,
    };
    if candidate.dates() != label.dates() || candidate.instruments() != label.instruments() {
        return Err(LabError::Internal(
            "Mine candidate and label axes differ".into(),
        ));
    }
    if named_participation.is_some_and(|mask| {
        mask.members.len() != candidate.dates().len()
            || mask.fingerprint.is_empty()
            || mask.members.iter().any(|members| {
                members
                    .iter()
                    .any(|member| candidate.instruments().binary_search(member).is_err())
            })
    }) {
        return Err(LabError::Internal(
            "named Mine participation shape differs".into(),
        ));
    }
    let mask_fingerprint = named_participation.map(|mask| mask.fingerprint.clone());
    let candidate_wire = candidate.core().to_wire();
    let label_wire = label.core().to_wire();
    let candidate_version = DataStablePanelVersion::from_runtime(
        candidate.version(),
        candidate.dates(),
        candidate.instruments(),
        registry,
        "1d",
        mask_fingerprint.clone(),
        None,
    )
    .map_err(|error| LabError::Internal(format!("Mine candidate version: {error:?}")))?;
    let label_version = DataStablePanelVersion::from_runtime(
        label.version(),
        label.dates(),
        label.instruments(),
        registry,
        "1d",
        mask_fingerprint.clone(),
        None,
    )
    .map_err(|error| LabError::Internal(format!("Mine label version: {error:?}")))?;
    let cells = candidate.dates().len() * candidate.instruments().len();
    let participation = (0..cells)
        .map(|cell| {
            (0..candidate_wire.channel_count)
                .all(|channel| candidate_wire.missing[channel * cells + cell].is_none())
                && named_participation.is_none_or(|mask| {
                    mask.members[cell / candidate.instruments().len()]
                        .contains(&candidate.instruments()[cell % candidate.instruments().len()])
                })
        })
        .collect::<Vec<_>>();
    let label_source = FactorLabelSource::new(
        "CN".into(),
        candidate.dates().to_vec(),
        candidate.instruments().to_vec(),
        participation,
        mask_fingerprint,
        label_wire,
        label_version.clone(),
    )
    .map_err(|error| diag_resource_error("Mine label source", error))?;
    let label_evidence = build_factor_label_evidence(
        &label_source,
        LabelCaliber::SameDateCloseOverExRightPrevClose,
    )
    .map_err(|error| diag_resource_error("Mine label evidence", error))?;
    MinePhaseInputRecord {
        format_version: 1,
        phase,
        window,
        request_fingerprint: request_fingerprint.into(),
        cutoff_micros: match research_ctx.cutoff() {
            ResearchCutoff::Instant(value) => value.micros(),
            ResearchCutoff::Date(value) => value.days() * 86_400_000_000,
        },
        generation: research_ctx.generation() as u64,
        candidate_input_version: candidate_version,
        candidate_panel: candidate_wire,
        label_input_version: label_version,
        label_evidence,
        deterministic_fingerprint: String::new(),
    }
    .seal()
    .map_err(|error| LabError::Internal(format!("Mine phase owner: {error}")))
}

pub fn prepare_distributed_mine_seed(
    request: &MineRunRequest,
    env: &mut LabDataEnv,
    research_ctx: ResearchCtx,
) -> Result<(u64, String, String), LabError> {
    if request.test.is_some() {
        return Err(LabError::DistributedResearch {
            code: super::DistributedResearchErrorCode::InvalidRequest,
            detail: "distributed Mine discovery cannot receive a test window".into(),
        });
    }
    if !matches!(request.source, MineRunSourceDecl::Gp) {
        return Err(LabError::DistributedResearch {
            code: super::DistributedResearchErrorCode::UnsupportedCapability,
            detail: "B24 workers execute the retained CPU GP source only".into(),
        });
    }
    preflight_mine_operator_request(request)?;
    preflight_mine_data_request(request, Some(env))?;
    let request_fingerprint = request
        .deterministic_fingerprint()
        .map_err(|error| LabError::Internal(format!("MineRun request identity: {error}")))?;
    let train = assemble_mine_phase(
        request,
        MinePhase::Train,
        &request_fingerprint,
        env,
        research_ctx,
    )?;
    let validation = assemble_mine_phase(
        request,
        MinePhase::Validation,
        &request_fingerprint,
        env,
        research_ctx,
    )?;
    let seed_hash = mine_hash(
        b"alfars.mine-gp-seed\0",
        &(
            request_fingerprint.as_str(),
            train.deterministic_fingerprint.as_str(),
            validation.deterministic_fingerprint.as_str(),
            train.cutoff_micros,
            train.generation,
        ),
    )?;
    let seed = u64::from_str_radix(&seed_hash[..16], 16)
        .map_err(|_| LabError::Internal("Mine GP seed is malformed".into()))?;
    Ok((
        seed,
        train.deterministic_fingerprint,
        validation.deterministic_fingerprint,
    ))
}

#[cfg(any(test, feature = "test-support"))]
pub fn retained_real_gp_mine_request(mut universe: Vec<u64>) -> Result<MineRunRequest, String> {
    universe.sort_unstable();
    if universe.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err("retained authentic Mine universe contains a duplicate instrument".into());
    }
    let mut request = MineRunRequest {
        objective: "rank_ic".into(),
        universe,
        operators: vec!["add".into(), "sub".into(), "mul".into()],
        fields: vec!["close".into(), "prev_close".into(), "volume".into()],
        train: DateRange::new(
            Date::from_civil(2024, 6, 12).expect("valid Mine train start"),
            Date::from_civil(2024, 6, 14).expect("valid Mine train end"),
        )
        .expect("valid Mine train range"),
        validation: DateRange::new(
            Date::from_civil(2024, 6, 17).expect("valid Mine validation start"),
            Date::from_civil(2024, 6, 19).expect("valid Mine validation end"),
        )
        .expect("valid Mine validation range"),
        test: None,
        budget: 8,
        max_task_allocation_bytes: u64::MAX,
        source: MineRunSourceDecl::Gp,
    };
    request.max_task_allocation_bytes =
        alfars_mine::mine_task_allocation_plan(&request, None)?.planned_peak_bytes;
    request.validate()?;
    Ok(request)
}

#[cfg(test)]
pub fn retained_mine_performance_fixture()
-> (MineRunRecord, PanelFitnessEvaluator, PanelFitnessEvaluator) {
    let anchor = "local_mine_retained_performance";
    let fixture = alfars_data::testkit::tushare_daily_two_symbols_window(
        anchor,
        Date::from_civil(2024, 6, 12).unwrap(),
        Date::from_civil(2024, 6, 19).unwrap(),
        None,
    );
    let mut env = LabDataEnv::new(fixture.env);
    env.env
        .feed
        .sync(
            &env.pool,
            &fixture.source,
            &fixture.table.1,
            SyncMode::FullBaseline,
            Some(fixture.window),
        )
        .expect("genuine lake sync");
    let request = retained_real_gp_mine_request(
        fixture
            .symbols
            .iter()
            .map(|symbol| alfars_data::storage::sources::stable_instrument_id(symbol).as_u64())
            .collect(),
    )
    .unwrap();
    let persistence = alfars_persistence::PersistenceStore::new(
        alfars_core::ids::StorageHandle::new(1),
        anchor.into(),
    );
    let research = ResearchCtx::new(ResearchCutoff::at(fixture.as_of), 0);
    let node = TaskId::new(format!(
        "mine-{}",
        request.deterministic_fingerprint().unwrap()
    ));
    let artifacts = run_mine(
        &TaskId::new(anchor),
        &node,
        fixture.as_of.micros() + 1,
        &[String::from_utf8(request.encode_canonical().unwrap()).unwrap()],
        Some(&mut env),
        &persistence,
        research,
    )
    .expect("retained genuine Mine execution");
    let record =
        MineRunRecord::decode_canonical(artifacts[0].strip_prefix("mine:").unwrap().as_bytes())
            .unwrap();
    let train = MinePhaseInputRecord::decode_canonical(
        artifacts[1]
            .strip_prefix("mine-input:train:")
            .unwrap()
            .as_bytes(),
    )
    .unwrap();
    let evaluator = mine_phase_evaluator(&train, &env.env.registry).unwrap();
    let validation = MinePhaseInputRecord::decode_canonical(
        artifacts[2]
            .strip_prefix("mine-input:validation:")
            .unwrap()
            .as_bytes(),
    )
    .unwrap();
    let validation = mine_phase_evaluator(&validation, &env.env.registry).unwrap();
    (record, evaluator, validation)
}

fn external_mine_error(error: alfars_mine::llm::ExternalRuntimeError) -> LabError {
    match error {
        alfars_mine::llm::ExternalRuntimeError::Resource(detail) => LabError::ResourceLimit {
            detail: detail.into(),
        },
        alfars_mine::llm::ExternalRuntimeError::Ambiguous(request_id) => {
            LabError::AmbiguousExternalRequest { request_id }
        }
        alfars_mine::llm::ExternalRuntimeError::Invalid(detail) => LabError::DependencyFailed {
            task: "MineRun".into(),
            reason: detail.into(),
        },
        alfars_mine::llm::ExternalRuntimeError::Persistence(error) => {
            LabError::Internal(format!("Mine external checkpoint failed: {error:?}"))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_mine(
    graph_id: &TaskId,
    node_id: &TaskId,
    graph_submitted_at: u64,
    inputs: &[String],
    env: Option<&mut LabDataEnv>,
    persistence: &alfars_persistence::PersistenceStore,
    research_ctx: ResearchCtx,
) -> Result<Vec<String>, LabError> {
    run_mine_with_wire(
        graph_id,
        node_id,
        graph_submitted_at,
        inputs,
        env,
        persistence,
        research_ctx,
        &alfars_mine::llm::ReqwestExternalWire,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_mine_with_wire(
    graph_id: &TaskId,
    node_id: &TaskId,
    graph_submitted_at: u64,
    inputs: &[String],
    mut env: Option<&mut LabDataEnv>,
    persistence: &alfars_persistence::PersistenceStore,
    research_ctx: ResearchCtx,
    external_wire: &dyn alfars_mine::llm::ExternalWire,
) -> Result<Vec<String>, LabError> {
    if inputs.len() != 1 {
        return Err(LabError::Internal(
            "MineRun requires exactly one canonical MineRunRequest".into(),
        ));
    }
    let request = MineRunRequest::decode_canonical(inputs[0].as_bytes())
        .map_err(|error| LabError::Internal(format!("MineRun request invalid: {error}")))?;
    preflight_mine_operator_request(&request)?;
    let cutoff_date = match research_ctx.cutoff() {
        ResearchCutoff::Instant(value) => value
            .date_in(alfars_core::time::MarketTz::Utc)
            .map_err(|e| LabError::Internal(format!("research cutoff out of range: {e}")))?,
        ResearchCutoff::Date(value) => Date::try_from(value)
            .map_err(|e| LabError::Internal(format!("research cutoff out of range: {e}")))?,
    };
    if request.validation.end() > cutoff_date
        || request
            .test
            .is_some_and(|window| window.end() > cutoff_date)
    {
        return Err(LabError::Lookahead {
            detail: "MineRun validation/test declaration exceeds the research cutoff".into(),
        });
    }
    let request_fingerprint = request
        .deterministic_fingerprint()
        .map_err(|error| LabError::Internal(format!("MineRun request identity: {error}")))?;
    let expected_node_id = format!("mine-{request_fingerprint}");
    if node_id.as_str() != expected_node_id {
        return Err(LabError::IdempotencyConflict {
            task_id: node_id.as_str().into(),
        });
    }
    let execution_instance_id =
        mine_execution_instance_id(graph_id, graph_submitted_at, node_id, &request_fingerprint)?;
    let mut external_prepared = None;
    let mut external_preflight = None;
    if let MineRunSourceDecl::ExternalModel(declaration) = &request.source {
        let prepared = alfars_mine::llm::prepare_external_request(&request, declaration)
            .map_err(external_mine_error)?;
        external_prepared = Some(prepared);
    }
    let allocation_plan = alfars_mine::mine_task_allocation_plan(
        &request,
        external_prepared
            .as_ref()
            .map(alfars_mine::llm::PreparedExternalRequest::body_len),
    )
    .map_err(|detail| LabError::ResourceLimit { detail })?;
    let planned_peak = usize::try_from(allocation_plan.planned_peak_bytes).map_err(|_| {
        LabError::ResourceLimit {
            detail: "Mine planned allocation does not fit this platform".into(),
        }
    })?;
    let mut allocation_reservation = Vec::<u8>::new();
    allocation_reservation
        .try_reserve_exact(planned_peak)
        .map_err(|_| LabError::ResourceLimit {
            detail: "Mine aggregate allocation reservation failed".into(),
        })?;
    drop(allocation_reservation);
    if let MineRunSourceDecl::ExternalModel(declaration) = &request.source {
        let prepared = external_prepared.as_ref().ok_or_else(|| {
            LabError::Internal("Mine external request preparation is missing".into())
        })?;
        let preflight = alfars_mine::llm::preflight_external_source(
            persistence,
            alfars_mine::llm::ExternalExecution {
                graph_id: graph_id.as_str(),
                graph_submitted_at_micros: graph_submitted_at,
                task_id: node_id.as_str(),
                execution_instance_id: &execution_instance_id,
                request_fingerprint: &request_fingerprint,
            },
            declaration,
            prepared,
        )
        .map_err(external_mine_error)?;
        external_preflight = Some(preflight);
    }
    preflight_mine_data_request(&request, env.as_deref())?;
    let checkpoint_key = mine_input_checkpoint_key(&execution_instance_id);
    let checkpoints = alfars_persistence::CheckpointStore::new(persistence);
    let checkpoint = match checkpoints.load(&checkpoint_key) {
        Ok(bytes) => MineInputCheckpoint::decode_canonical(&bytes).map_err(|error| {
            LabError::Internal(format!("Mine input checkpoint invalid: {error}"))
        })?,
        Err(alfars_persistence::PersistenceError::NotFound) => {
            if external_preflight.as_ref().is_some_and(|preflight| {
                matches!(
                    preflight,
                    alfars_mine::llm::ExternalSourcePreflight::Completed(_)
                )
            }) {
                return Err(LabError::Internal(
                    "Mine external completion exists without its immutable input checkpoint".into(),
                ));
            }
            let env = env.as_deref_mut().ok_or_else(|| {
                LabError::Internal("MineRun requires a config-assembled data environment".into())
            })?;
            let train = assemble_mine_phase(
                &request,
                MinePhase::Train,
                &request_fingerprint,
                env,
                research_ctx,
            )?;
            let validation = assemble_mine_phase(
                &request,
                MinePhase::Validation,
                &request_fingerprint,
                env,
                research_ctx,
            )?;
            let seed_hash = mine_hash(
                b"alfars.mine-gp-seed\0",
                &(
                    request_fingerprint.as_str(),
                    train.deterministic_fingerprint.as_str(),
                    validation.deterministic_fingerprint.as_str(),
                    train.cutoff_micros,
                    train.generation,
                ),
            )?;
            let seed = u64::from_str_radix(&seed_hash[..16], 16)
                .map_err(|_| LabError::Internal("Mine GP seed is malformed".into()))?;
            let source_plan = match &request.source {
                MineRunSourceDecl::Gp => {
                    MineSourcePlanDecl::Gp(gp_execution_decl(&request, seed).map_err(|error| {
                        LabError::Internal(format!("Mine GP plan failed: {error:?}"))
                    })?)
                }
                MineRunSourceDecl::ExternalModel(_) => MineSourcePlanDecl::ExternalModel(
                    external_prepared
                        .as_ref()
                        .ok_or_else(|| {
                            LabError::Internal("Mine external preflight is missing".into())
                        })?
                        .plan
                        .clone(),
                ),
            };
            let execution_fingerprint = mine_hash(
                b"alfars.mine-execution\0",
                &(
                    request_fingerprint.as_str(),
                    train.deterministic_fingerprint.as_str(),
                    validation.deterministic_fingerprint.as_str(),
                    train.cutoff_micros,
                    train.generation,
                    &source_plan,
                ),
            )?;
            let checkpoint = MineInputCheckpoint {
                format_version: 1,
                execution_instance_id: execution_instance_id.clone(),
                stored_graph_id: graph_id.as_str().into(),
                graph_submitted_at_micros: graph_submitted_at,
                stored_node_task_id: node_id.as_str().into(),
                request_fingerprint: request_fingerprint.clone(),
                execution_fingerprint,
                cutoff_micros: train.cutoff_micros,
                generation: train.generation,
                market: "CN".into(),
                calendar_fingerprint: train
                    .candidate_input_version
                    .calendar
                    .content_fingerprint
                    .clone(),
                source_plan,
                train,
                validation,
                deterministic_fingerprint: String::new(),
            }
            .seal()
            .map_err(|error| LabError::Internal(format!("Mine checkpoint: {error}")))?;
            let bytes = checkpoint
                .encode_canonical()
                .map_err(|error| LabError::Internal(format!("Mine checkpoint: {error}")))?;
            checkpoints
                .insert_if_absent_exact(&checkpoint_key, &bytes)
                .map_err(|error| {
                    LabError::Internal(format!("Mine checkpoint publication failed: {error:?}"))
                })?;
            checkpoint
        }
        Err(error) => {
            return Err(LabError::Internal(format!(
                "Mine checkpoint read failed: {error:?}"
            )));
        }
    };
    if checkpoint.execution_instance_id != execution_instance_id
        || checkpoint.request_fingerprint != request_fingerprint
        || checkpoint.stored_graph_id != graph_id.as_str()
        || checkpoint.stored_node_task_id != node_id.as_str()
        || checkpoint.graph_submitted_at_micros != graph_submitted_at
    {
        return Err(LabError::Internal(
            "Mine checkpoint does not belong to this graph execution".into(),
        ));
    }
    let registry = &env
        .as_deref()
        .ok_or_else(|| LabError::Internal("MineRun requires the Data registry".into()))?
        .env
        .registry;
    let train = mine_phase_evaluator(&checkpoint.train, registry)?;
    let validation = mine_phase_evaluator(&checkpoint.validation, registry)?;
    let (
        candidates,
        recommendations,
        train_evaluations,
        validation_evaluations,
        source_completion,
        source_artifact,
        source_batch,
    ) = match (&request.source, &checkpoint.source_plan) {
        (MineRunSourceDecl::Gp, MineSourcePlanDecl::Gp(gp_plan)) => {
            let search = run_gp_search(
                node_id.as_str(),
                &request,
                gp_plan.seed,
                Box::new(train),
                &validation,
            )
            .map_err(|error| match error {
                alfars_mine::MineError::BudgetExceeded => LabError::ResourceLimit {
                    detail: "Mine GP allocation budget exceeded".into(),
                },
                other => LabError::Internal(format!("Mine GP search failed: {other:?}")),
            })?;
            if search.declaration != *gp_plan {
                return Err(LabError::Internal("Mine GP plan drift".into()));
            }
            (
                search.candidates,
                search.recommendations,
                search.train_evaluations,
                search.validation_evaluations,
                None,
                None,
                None,
            )
        }
        (
            MineRunSourceDecl::ExternalModel(declaration),
            MineSourcePlanDecl::ExternalModel(plan),
        ) => {
            let prepared = external_prepared.as_ref().ok_or_else(|| {
                LabError::Internal("Mine external request preflight is missing".into())
            })?;
            if prepared.plan != *plan {
                return Err(LabError::Internal(
                    "Mine external request plan drift".into(),
                ));
            }
            let preflight = external_preflight.take().ok_or_else(|| {
                LabError::Internal("Mine external credential preflight is missing".into())
            })?;
            let batch = alfars_mine::llm::complete_external_source_preflighted(
                persistence,
                alfars_mine::llm::ExternalExecution {
                    graph_id: graph_id.as_str(),
                    graph_submitted_at_micros: graph_submitted_at,
                    task_id: node_id.as_str(),
                    execution_instance_id: &execution_instance_id,
                    request_fingerprint: &request_fingerprint,
                },
                &request,
                declaration,
                prepared,
                preflight,
                external_wire,
            )
            .map_err(external_mine_error)?;
            alfars_mine::llm::validate_external_source_against_request(&batch, &request, prepared)
                .map_err(external_mine_error)?;
            let accepted = alfars_mine::llm::accepted_external_candidates(&batch);
            if accepted.is_empty() {
                return Err(LabError::DependencyFailed {
                    task: "MineRun".into(),
                    reason: "external response contained no valid expressions".into(),
                });
            }
            let search =
                run_external_search(&request, accepted, &train, &validation).map_err(|error| {
                    match error {
                        alfars_mine::MineError::BudgetExceeded => LabError::ResourceLimit {
                            detail: "Mine external evaluation budget exceeded".into(),
                        },
                        other => LabError::Internal(format!(
                            "Mine external candidate evaluation failed: {other:?}"
                        )),
                    }
                })?;
            let completion = MineExternalCompletionDecl {
                source_batch_fingerprint: batch.deterministic_fingerprint.clone(),
                provider_response_id: batch.provider_response_id.clone(),
                returned_model: batch.returned_model.clone(),
                finish_reason: batch.finish_reason.clone(),
                accepted_candidates: batch.accepted_count,
                rejected_candidates: batch.rejected_count,
            };
            let source_id = MineExternalSourceId {
                role: "mine-source".into(),
                payload_fingerprint: batch.deterministic_fingerprint.clone(),
            };
            (
                search.candidates,
                search.recommendations,
                search.train_evaluations,
                search.validation_evaluations,
                Some(completion),
                Some(source_id),
                Some(batch),
            )
        }
        _ => {
            return Err(LabError::Internal(
                "Mine request/checkpoint source plan mismatch".into(),
            ));
        }
    };
    let timestamp = Timestamp::from_micros(checkpoint.cutoff_micros);
    let provenance = candidates
        .iter()
        .map(|candidate| candidate.provenance.clone())
        .collect::<Vec<_>>();
    let record = MineRunRecord {
        format_version: 1,
        task_id: node_id.as_str().into(),
        request: request.clone(),
        request_fingerprint: request_fingerprint.clone(),
        execution_fingerprint: checkpoint.execution_fingerprint.clone(),
        input_fingerprint: mine_hash(
            b"alfars.mine-public-input\0",
            &(
                checkpoint.train.deterministic_fingerprint.as_str(),
                checkpoint.validation.deterministic_fingerprint.as_str(),
                checkpoint.request_fingerprint.as_str(),
                checkpoint.source_plan.clone(),
            ),
        )?,
        cutoff_micros: checkpoint.cutoff_micros,
        cutoff_fingerprint: mine_hash(
            b"alfars.mine-cutoff\0",
            &(checkpoint.cutoff_micros, checkpoint.generation),
        )?,
        generation: checkpoint.generation,
        test_declaration_fingerprint: mine_hash(b"alfars.mine-test-window\0", &request.test)?,
        market: "CN".into(),
        calendar_fingerprint: checkpoint.calendar_fingerprint.clone(),
        source_plan: checkpoint.source_plan.clone(),
        source_completion,
        source_artifact,
        train_input_fingerprint: checkpoint.train.deterministic_fingerprint.clone(),
        validation_input_fingerprint: Some(checkpoint.validation.deterministic_fingerprint.clone()),
        perturbation: PerturbationDecl {
            perturbations: Vec::new(),
            robustness_threshold: None,
            at: timestamp,
        },
        provenance: ProvenanceLog {
            task_id: node_id.as_str().into(),
            entries: provenance,
            at: timestamp,
        },
        candidates,
        recommendations,
        train_evaluations,
        validation_evaluations,
        budget_used: train_evaluations + validation_evaluations,
        deterministic_fingerprint: String::new(),
    }
    .seal()
    .map_err(|error| LabError::Internal(format!("Mine result owner invalid: {error}")))?;
    let run_bytes = record
        .encode_canonical()
        .map_err(|error| LabError::Internal(format!("Mine result encoding: {error}")))?;
    let train_bytes = checkpoint
        .train
        .encode_canonical()
        .map_err(|error| LabError::Internal(format!("Mine train encoding: {error}")))?;
    let validation_bytes = checkpoint
        .validation
        .encode_canonical()
        .map_err(|error| LabError::Internal(format!("Mine validation encoding: {error}")))?;
    let mut artifacts = Vec::new();
    artifacts
        .try_reserve_exact(if source_batch.is_some() { 4 } else { 3 })
        .map_err(|_| LabError::ResourceLimit {
            detail: "Mine artifact vector reservation failed".into(),
        })?;
    artifacts.push(format!(
        "mine:{}",
        String::from_utf8(run_bytes)
            .map_err(|_| LabError::Internal("Mine result is not UTF-8 JSON".into()))?
    ));
    artifacts.push(format!(
        "mine-input:train:{}",
        String::from_utf8(train_bytes)
            .map_err(|_| LabError::Internal("Mine train owner is not UTF-8 JSON".into()))?
    ));
    artifacts.push(format!(
        "mine-input:validation:{}",
        String::from_utf8(validation_bytes).map_err(|_| {
            LabError::Internal("Mine validation owner is not UTF-8 JSON".into())
        })?
    ));
    if let Some(source_batch) = source_batch {
        artifacts.push(format!(
            "mine-source:{}",
            String::from_utf8(source_batch.encode_canonical().map_err(|error| {
                LabError::Internal(format!("Mine source encoding: {error}"))
            })?)
            .map_err(|_| LabError::Internal("Mine source owner is not UTF-8 JSON".into()))?
        ));
    }
    Ok(artifacts)
}

/// Reconstruct a persisted Mine result from its complete sibling-owner set.
/// The outer run record is evidence to compare, never the authority used to
/// derive scores or recommendations.
pub fn replay_mine_artifacts(
    artifacts: &[String],
    expected_task_id: &TaskId,
    registry: &alfars_data::DatasetRegistry,
) -> Result<MineRunRecord, LabError> {
    if !(artifacts.len() == 3 || artifacts.len() == 4) {
        return Err(LabError::Internal(
            "MineRun must persist run, train, validation, and optional source owners".into(),
        ));
    }
    let run_json = artifacts[0]
        .strip_prefix("mine:")
        .ok_or_else(|| LabError::Internal("MineRun owner ordering is invalid".into()))?;
    let train_json = artifacts[1]
        .strip_prefix("mine-input:train:")
        .ok_or_else(|| LabError::Internal("Mine train owner ordering is invalid".into()))?;
    let validation_json = artifacts[2]
        .strip_prefix("mine-input:validation:")
        .ok_or_else(|| LabError::Internal("Mine validation owner ordering is invalid".into()))?;
    let record = MineRunRecord::decode_canonical(run_json.as_bytes())
        .map_err(|error| LabError::Internal(format!("Mine run owner invalid: {error}")))?;
    let train_owner = MinePhaseInputRecord::decode_canonical(train_json.as_bytes())
        .map_err(|error| LabError::Internal(format!("Mine train owner invalid: {error}")))?;
    let validation_owner = MinePhaseInputRecord::decode_canonical(validation_json.as_bytes())
        .map_err(|error| LabError::Internal(format!("Mine validation owner invalid: {error}")))?;
    let source_owner = if artifacts.len() == 4 {
        let source_json = artifacts[3]
            .strip_prefix("mine-source:")
            .ok_or_else(|| LabError::Internal("Mine source owner ordering is invalid".into()))?;
        Some(
            alfars_mine::MineExternalSourceBatch::decode_canonical(source_json.as_bytes())
                .map_err(|error| {
                    LabError::Internal(format!("Mine external source owner invalid: {error}"))
                })?,
        )
    } else {
        None
    };

    let request = &record.request;
    let request_fingerprint = request
        .deterministic_fingerprint()
        .map_err(|error| LabError::Internal(format!("Mine request identity failed: {error}")))?;
    if expected_task_id.as_str() != format!("mine-{request_fingerprint}")
        || record.task_id != expected_task_id.as_str()
        || train_owner.phase != MinePhase::Train
        || validation_owner.phase != MinePhase::Validation
        || train_owner.window != request.train
        || validation_owner.window != request.validation
        || train_owner.request_fingerprint != request_fingerprint
        || validation_owner.request_fingerprint != request_fingerprint
        || train_owner.cutoff_micros != validation_owner.cutoff_micros
        || train_owner.generation != validation_owner.generation
        || train_owner
            .candidate_input_version
            .calendar
            .content_fingerprint
            != validation_owner
                .candidate_input_version
                .calendar
                .content_fingerprint
    {
        return Err(LabError::Internal(
            "Mine run/phase owner join failed".into(),
        ));
    }
    let train = mine_phase_evaluator(&train_owner, registry)?;
    let validation = mine_phase_evaluator(&validation_owner, registry)?;
    let seed_hash = mine_hash(
        b"alfars.mine-gp-seed\0",
        &(
            request_fingerprint.as_str(),
            train_owner.deterministic_fingerprint.as_str(),
            validation_owner.deterministic_fingerprint.as_str(),
            train_owner.cutoff_micros,
            train_owner.generation,
        ),
    )?;
    let seed = u64::from_str_radix(&seed_hash[..16], 16)
        .map_err(|_| LabError::Internal("Mine GP replay seed is malformed".into()))?;
    let (
        source_plan,
        source_completion,
        source_artifact,
        candidates,
        recommendations,
        train_evaluations,
        validation_evaluations,
    ) = match (&request.source, source_owner.as_ref()) {
        (MineRunSourceDecl::Gp, None) => {
            let plan = gp_execution_decl(request, seed).map_err(|error| {
                LabError::Internal(format!("Mine GP replay plan failed: {error:?}"))
            })?;
            let search = run_gp_search(
                expected_task_id.as_str(),
                request,
                seed,
                Box::new(train),
                &validation,
            )
            .map_err(|error| LabError::Internal(format!("Mine GP replay failed: {error:?}")))?;
            if search.declaration != plan {
                return Err(LabError::Internal("Mine GP replay plan drift".into()));
            }
            (
                MineSourcePlanDecl::Gp(plan),
                None,
                None,
                search.candidates,
                search.recommendations,
                search.train_evaluations,
                search.validation_evaluations,
            )
        }
        (MineRunSourceDecl::ExternalModel(declaration), Some(source)) => {
            let prepared = alfars_mine::llm::prepare_external_request(request, declaration)
                .map_err(external_mine_error)?;
            alfars_mine::llm::validate_external_source_against_request(source, request, &prepared)
                .map_err(external_mine_error)?;
            let accepted = alfars_mine::llm::accepted_external_candidates(source);
            if accepted.is_empty() {
                return Err(LabError::Internal(
                    "Mine external replay has no accepted candidates".into(),
                ));
            }
            let search =
                run_external_search(request, accepted, &train, &validation).map_err(|error| {
                    LabError::Internal(format!("Mine external replay failed: {error:?}"))
                })?;
            let completion = MineExternalCompletionDecl {
                source_batch_fingerprint: source.deterministic_fingerprint.clone(),
                provider_response_id: source.provider_response_id.clone(),
                returned_model: source.returned_model.clone(),
                finish_reason: source.finish_reason.clone(),
                accepted_candidates: source.accepted_count,
                rejected_candidates: source.rejected_count,
            };
            let source_id = MineExternalSourceId {
                role: "mine-source".into(),
                payload_fingerprint: source.deterministic_fingerprint.clone(),
            };
            (
                MineSourcePlanDecl::ExternalModel(prepared.plan),
                Some(completion),
                Some(source_id),
                search.candidates,
                search.recommendations,
                search.train_evaluations,
                search.validation_evaluations,
            )
        }
        _ => {
            return Err(LabError::Internal(
                "Mine request/source owner cardinality mismatch".into(),
            ));
        }
    };
    let at = Timestamp::from_micros(train_owner.cutoff_micros);
    let provenance = candidates
        .iter()
        .map(|candidate| candidate.provenance.clone())
        .collect::<Vec<_>>();
    let expected = MineRunRecord {
        format_version: 1,
        task_id: expected_task_id.as_str().into(),
        request: request.clone(),
        request_fingerprint: request_fingerprint.clone(),
        execution_fingerprint: mine_hash(
            b"alfars.mine-execution\0",
            &(
                request_fingerprint.as_str(),
                train_owner.deterministic_fingerprint.as_str(),
                validation_owner.deterministic_fingerprint.as_str(),
                train_owner.cutoff_micros,
                train_owner.generation,
                &source_plan,
            ),
        )?,
        input_fingerprint: mine_hash(
            b"alfars.mine-public-input\0",
            &(
                train_owner.deterministic_fingerprint.as_str(),
                validation_owner.deterministic_fingerprint.as_str(),
                request_fingerprint.as_str(),
                source_plan.clone(),
            ),
        )?,
        cutoff_micros: train_owner.cutoff_micros,
        cutoff_fingerprint: mine_hash(
            b"alfars.mine-cutoff\0",
            &(train_owner.cutoff_micros, train_owner.generation),
        )?,
        generation: train_owner.generation,
        test_declaration_fingerprint: mine_hash(b"alfars.mine-test-window\0", &request.test)?,
        market: "CN".into(),
        calendar_fingerprint: train_owner
            .candidate_input_version
            .calendar
            .content_fingerprint
            .clone(),
        source_plan,
        source_completion,
        source_artifact,
        train_input_fingerprint: train_owner.deterministic_fingerprint.clone(),
        validation_input_fingerprint: Some(validation_owner.deterministic_fingerprint.clone()),
        perturbation: PerturbationDecl {
            perturbations: Vec::new(),
            robustness_threshold: None,
            at,
        },
        provenance: ProvenanceLog {
            task_id: expected_task_id.as_str().into(),
            entries: provenance,
            at,
        },
        candidates,
        recommendations,
        train_evaluations,
        validation_evaluations,
        budget_used: train_evaluations + validation_evaluations,
        deterministic_fingerprint: String::new(),
    }
    .seal()
    .map_err(|error| LabError::Internal(format!("Mine replay owner invalid: {error}")))?;
    if expected != record {
        return Err(LabError::Internal(
            "Mine run owner does not recompute from its phase/source owners".into(),
        ));
    }
    Ok(record)
}

/// The checked direction wrapper shared by FactorRun and numerical preflight.
pub(super) fn factor_direction_expression(
    base: alfars_expr::CheckedExpr,
    direction: FactorDirection,
    operators: &OperatorRegistry,
) -> Result<alfars_expr::CheckedExpr, LabError> {
    match direction {
        FactorDirection::Long => Ok(base),
        FactorDirection::Reverse => operators
            .check_expr(alfars_expr::ast::Expr::Unary {
                op: "neg".to_string(),
                expr: std::sync::Arc::new(base.normalized().clone()),
            })
            .map_err(|e| LabError::Internal(format!("reverse expression check failed: {e:?}"))),
    }
}

/// Resolve one FactorRun/matrix group's PoolRef envelope into validated
/// `PanelInput`s: dataset resolution, the CR-201 Q1 dataset-frequency gate,
/// the one-probe-per-dataset D1 materialization, named-universe filtering and
/// per-ref field coverage. `run_factor_run` passes one expression's fields;
/// the factor-matrix helper passes the union field set so one panel can serve
/// N expressions (C0).
#[allow(clippy::too_many_arguments)]
pub fn resolve_factor_panel_inputs(
    env: &mut LabDataEnv,
    refs: &FactorDataRefs,
    referenced_fields: &[FieldName],
    frequency: Frequency,
    audit: &mut AuditEngine,
    task_id: &TaskId,
    research_ctx: ResearchCtx,
    allocation_cap: Option<u64>,
) -> Result<FactorPanelInputs, LabError> {
    resolve_factor_panel_inputs_with_options(
        env,
        refs,
        referenced_fields,
        frequency,
        audit,
        task_id,
        research_ctx,
        allocation_cap,
        false,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn resolve_factor_panel_inputs_projected(
    env: &mut LabDataEnv,
    refs: &FactorDataRefs,
    referenced_fields: &[FieldName],
    frequency: Frequency,
    audit: &mut AuditEngine,
    task_id: &TaskId,
    research_ctx: ResearchCtx,
    allocation_cap: Option<u64>,
    max_threads: Option<usize>,
) -> Result<FactorPanelInputs, LabError> {
    resolve_factor_panel_inputs_with_options(
        env,
        refs,
        referenced_fields,
        frequency,
        audit,
        task_id,
        research_ctx,
        allocation_cap,
        true,
        max_threads,
    )
}

#[allow(clippy::too_many_arguments)]
fn resolve_factor_panel_inputs_with_options(
    env: &mut LabDataEnv,
    refs: &FactorDataRefs,
    referenced_fields: &[FieldName],
    frequency: Frequency,
    audit: &mut AuditEngine,
    task_id: &TaskId,
    research_ctx: ResearchCtx,
    allocation_cap: Option<u64>,
    projected: bool,
    max_threads: Option<usize>,
) -> Result<FactorPanelInputs, LabError> {
    let mut expr_fields: Vec<FieldName> = referenced_fields
        .iter()
        .filter_map(|field| {
            let (_, name) = alfars_expr::ast::split_field(field.as_str());
            (name != "symbol").then(|| FieldName::new(name))
        })
        .collect();
    if expr_fields.is_empty()
        && let Some(first_input) = refs.inputs.first()
    {
        for col in &first_input.pool.columns {
            expr_fields.push(FieldName::new(col));
        }
    }
    // Lead ruling 2026-11-15: `1d:<field>_asof` leaves are backed by the
    // derived q1-as-of D1 dataset, while every other leaf keeps its physical
    // D1 dataset. The two field groups are assembled as two ordinary D1
    // panels and merged before evaluation; the expression stays pure.
    let asof_fields: Vec<FieldName> = expr_fields
        .iter()
        .filter(|field| field.as_str().ends_with("_asof"))
        .cloned()
        .collect();
    let base_fields: Vec<FieldName> = expr_fields
        .iter()
        .filter(|field| !field.as_str().ends_with("_asof"))
        .cloned()
        .collect();
    // CR-202: daily (`1d`) FactorRun evaluates on `BackwardAdjusted(Cumulative)`
    // when the physical D1 dataset supplies `adj_factor`. Non-equity datasets
    // without `adj_factor` (e.g. convertible bonds) stay `Raw`.
    let base_has_adj_factor = frequency == Frequency::D1
        && refs.inputs.iter().any(|input| {
            env.env
                .registry
                .resolve(&input.pool.dataset)
                .ok()
                .filter(|handle| !env.env.registry.is_q1_asof(handle))
                .and_then(|handle| env.env.registry.panel_metadata(&handle).ok())
                .is_some_and(|meta| {
                    meta.contract
                        .fields
                        .iter()
                        .any(|field| field.name.as_str() == "adj_factor")
                })
        });
    let base_price_basis = if base_has_adj_factor {
        alfars_data::PanelPriceBasis::BackwardAdjusted {
            anchor: alfars_data::AdjustmentAnchor::Cumulative,
        }
    } else {
        alfars_data::PanelPriceBasis::Raw
    };
    let required_base_physical =
        alfars_data::required_physical_input_fields(&base_fields, base_price_basis);
    let mut has_derived_refs = false;
    let mut panel_inputs = Vec::new();
    let mut panel_window: Option<DateRange> = None;
    let mut probed_datasets: std::collections::HashSet<alfars_core::ids::DatasetHandle> =
        std::collections::HashSet::new();
    for input in &refs.inputs {
        let pool_ref = &input.pool;
        let start = parse_date(&pool_ref.window.0)?;
        let end = parse_date(&pool_ref.window.1)?;
        let window = DateRange::new(start, end)
            .ok_or_else(|| LabError::Internal("FactorRun invalid PoolRef window".into()))?;
        if panel_window
            .replace(window)
            .is_some_and(|seen| seen != window)
        {
            return Err(LabError::Internal(
                "FactorRun PoolRef inputs must share one exact window".into(),
            ));
        }
        // Preserve the bounded on-demand materialization + audit contract;
        // the returned slice is deliberately discarded because Pool::panel
        // is the only value/axis assembly path. cr-066: the probe runs
        // ONCE per dataset — the trigger is dataset-scoped and the per-ref
        // column/dependency validation happens in this loop below anyway
        // (the universe axis makes N refs ≈ the whole market over one
        // table; a per-ref full-table slice was the dominant cost).
        let dataset = env
            .env
            .registry
            .resolve(&pool_ref.dataset)
            .map_err(|error| {
                LabError::Internal(format!(
                    "FactorRun dataset {:?} not registered: {error:?}",
                    pool_ref.dataset
                ))
            })?;
        if frequency == Frequency::Q1 {
            // CR-201 §3.3: a Q1 expression may only read Q1 datasets; the
            // projection below is a report-period PIT read, not a daily row
            // read. Fail closed before any pull/assembly.
            let metadata = env.env.registry.panel_metadata(&dataset).map_err(|error| {
                LabError::Internal(format!(
                    "FactorRun dataset {:?} metadata: {error:?}",
                    pool_ref.dataset
                ))
            })?;
            if metadata.frequency != Frequency::Q1 {
                return Err(LabError::Internal(format!(
                    "FactorRun Q1 expression references non-Q1 dataset {:?} ({:?})",
                    pool_ref.dataset, metadata.frequency
                )));
            }
        }
        // Lead ruling 2026-11-15: a q1-as-of dataset is a direct flat-file
        // projection, never a Pool row-face pull; the D1 probe is skipped the
        // same way the Q1 projection skips it.
        let derived_dataset = env.env.registry.is_q1_asof(&dataset);
        if derived_dataset {
            has_derived_refs = true;
        }
        // CR-201: the D1 on-demand PoolRef probe is a daily row-face
        // materialization; the Q1 projection reads the panel file directly at
        // the cutoff and must not trigger `Feed::sync` (the panel_file source
        // pull is descriptor-only).
        if !derived_dataset
            && probed_datasets.insert(dataset)
            && env.onboarding_inputs.is_none()
            && frequency != Frequency::Q1
        {
            // In an as-of run the physical D1 refs supply only the non-asof
            // leaves; the probe must validate exactly that physical field group.
            let probe_fields: &[FieldName] = &required_base_physical;
            let _ = pool_ref_slice(
                env,
                pool_ref,
                probe_fields,
                audit,
                task_id,
                research_ctx,
                allocation_cap,
                projected,
                max_threads,
            )?;
        }
        // cr-064: the instrument comes from the ref itself (table datasets
        // carry many instruments; the dataset-level symbol binding and its
        // registry-sequential id shadow are retired). The stable
        // instrument id (sources/CleanRow/rows) is the single authority.
        // cr-066 override: a per-run universe FULLY specifies this run's
        // research universe — the session set_universe filter is not
        // consumed (never intersected; a static list ∩ PIT universe would
        // re-admit the N-1-rejected static-list form through the back
        // door). None-runs keep the session filter (cr-058 v6, unchanged).
        let symbol = pool_ref.instrument.clone();
        if refs.universe.is_none()
            && !env.universe_symbols.is_empty()
            && !env.universe_symbols.iter().any(|s| s == &symbol)
        {
            continue;
        }
        let instrument = alfars_data::storage::sources::stable_instrument_id(&symbol);
        let fields: Vec<FieldName> = pool_ref
            .columns
            .iter()
            .map(|field| {
                let (_, name) = alfars_expr::ast::split_field(field);
                FieldName::new(name)
            })
            .collect();
        let required_fields: &[FieldName] = if derived_dataset {
            &asof_fields
        } else {
            &required_base_physical
        };
        for required in required_fields {
            if !fields.iter().any(|field| field == required) {
                return Err(LabError::Internal(format!(
                    "FactorRun dataset {:?} does not cover expression field {:?}",
                    pool_ref.dataset,
                    required.as_str()
                )));
            }
        }
        panel_inputs.push(PanelInput::new(dataset, instrument, fields));
    }
    if asof_fields.is_empty() && has_derived_refs {
        return Err(LabError::Internal(
            "FactorRun q1_asof refs require at least one 1d:<field>_asof expression leaf".into(),
        ));
    }
    if !asof_fields.is_empty() && !has_derived_refs {
        return Err(LabError::Internal(
            "FactorRun expression uses 1d:<field>_asof leaves but no q1-as-of dataset ref was supplied"
                .into(),
        ));
    }
    let window = panel_window.ok_or_else(|| {
        LabError::Internal("FactorRun requires at least one PoolRef input".into())
    })?;
    if panel_inputs.is_empty() {
        return Err(LabError::Internal(
            "FactorRun universe intersection produced no panel inputs".into(),
        ));
    }
    Ok(FactorPanelInputs {
        panel_inputs,
        window,
        has_derived_refs,
        asof_fields,
        base_fields,
        expr_fields,
    })
}

/// Assemble one shared Panel for a resolved factor group: the cr-066
/// universe contract, the ordinary D1 / Q1 / q1-as-of split+merge assembly,
/// and the per-day participation mask aligned to the panel date axis.
pub fn assemble_factor_panel(
    env: &mut LabDataEnv,
    refs: &FactorDataRefs,
    resolved: FactorPanelInputs,
    market: &str,
    frequency: Frequency,
    research_ctx: ResearchCtx,
    panel_budget: Option<u64>,
) -> Result<FactorPanelAssembly, LabError> {
    let FactorPanelInputs {
        panel_inputs,
        window,
        has_derived_refs,
        asof_fields,
        base_fields,
        expr_fields,
    } = resolved;
    let calendar = env.env.bound_calendar().map_err(|error| {
        LabError::Internal(format!(
            "FactorRun requires the config-assembled BoundCalendar: {error:?}"
        ))
    })?;
    // cr-066: the per-run universe contract — the union axis from the
    // injected mask, with the mask fingerprint riding the contract (M-7:
    // same union / different mask ⇒ different PanelVersion fingerprints,
    // the I-46 lineage level). A universe reference without a materialized
    // mask is an explicit Err (fail-closed, never a silent None).
    let universe = if let Some(mask) = &refs.mask {
        let members: Vec<InstrumentId> = mask
            .axis
            .iter()
            .map(|s| alfars_data::storage::sources::stable_instrument_id(s))
            .collect();
        Some(PoolContract {
            base: PoolBase::Explicit(members),
            include_delisted: false,
            permission_floor: Permission::Full,
            mask_fingerprint: Some(mask.fingerprint.clone()),
        })
    } else if refs.universe.is_some() {
        return Err(LabError::Internal(
            "FactorRun universe reference without a materialized mask — the injection is \
             incomplete (cr-066 fail-closed)"
                .into(),
        ));
    } else if env.universe_symbols.is_empty() {
        None
    } else {
        let mut members: Vec<InstrumentId> = env
            .env
            .symbol_ids
            .iter()
            .filter_map(|(id, symbol)| {
                env.universe_symbols
                    .iter()
                    .any(|candidate| candidate == symbol)
                    .then_some(InstrumentId::new(*id))
            })
            .collect();
        members.sort();
        members.dedup();
        Some(PoolContract {
            base: PoolBase::Explicit(members),
            include_delisted: false,
            permission_floor: Permission::Full,
            mask_fingerprint: None,
        })
    };
    let (as_of, ctx) = research_panel_query(research_ctx)?;
    let use_asof_panel = !asof_fields.is_empty() || has_derived_refs;
    let base_has_adj_factor = frequency == Frequency::D1
        && panel_inputs.iter().any(|input| {
            !env.env.registry.is_q1_asof(&input.dataset())
                && env
                    .env
                    .registry
                    .panel_metadata(&input.dataset())
                    .ok()
                    .is_some_and(|meta| {
                        meta.contract
                            .fields
                            .iter()
                            .any(|field| field.name.as_str() == "adj_factor")
                    })
        });
    let base_price_basis = if base_has_adj_factor {
        alfars_data::PanelPriceBasis::BackwardAdjusted {
            anchor: alfars_data::AdjustmentAnchor::Cumulative,
        }
    } else {
        alfars_data::PanelPriceBasis::Raw
    };
    let panel = if !use_asof_panel {
        let panel_spec = PanelSpec::try_new(
            &env.env.registry,
            &env.env.symbol_ids,
            market.to_string(),
            panel_inputs,
            expr_fields,
            window,
            as_of,
            frequency,
            universe,
            alfars_data::Usage::Research,
            base_price_basis,
        )
        .map_err(|error| LabError::Internal(format!("FactorRun panel spec invalid: {error:?}")))?;
        env.factor_panel(&ctx, &calendar, &panel_spec, panel_budget)
            .map_err(|error| {
                LabError::Internal(format!("FactorRun panel assembly failed: {error:?}"))
            })?
    } else {
        // Lead ruling 2026-11-15: the derived as-of fields ride a separate
        // ordinary D1 PanelSpec; the base (physical) and derived panels are
        // assembled independently and merged into one D1 panel. This keeps
        // `PanelSpec`'s one-frequency/one-field-union invariant intact and
        // keeps the expression/evaluator free of any alignment node.
        if env.onboarding_inputs.is_some() {
            return Err(LabError::Internal(
                "FactorRun with q1_asof leaves cannot consume daily onboarding inputs".into(),
            ));
        }
        let base_physical_fields =
            alfars_data::required_physical_input_fields(&base_fields, base_price_basis);
        let mut derived_inputs = Vec::new();
        let mut base_inputs = Vec::new();
        for input in panel_inputs {
            if env.env.registry.is_q1_asof(&input.dataset()) {
                derived_inputs.push(PanelInput::new(
                    input.dataset(),
                    input.instrument(),
                    asof_fields.clone(),
                ));
            } else {
                base_inputs.push(PanelInput::new(
                    input.dataset(),
                    input.instrument(),
                    base_physical_fields.clone(),
                ));
            }
        }
        if derived_inputs.is_empty() {
            return Err(LabError::Internal(
                "FactorRun expression uses 1d:<field>_asof leaves but no q1-as-of dataset input survives the universe filter"
                    .into(),
            ));
        }
        if base_inputs.is_empty() && !base_fields.is_empty() {
            return Err(LabError::Internal(
                "FactorRun expression mixes 1d:<field>_asof and physical D1 leaves but no physical D1 input survives the universe filter"
                    .into(),
            ));
        }
        if !base_inputs.is_empty() && base_fields.is_empty() {
            return Err(LabError::Internal(
                "FactorRun supplied a physical D1 dataset ref but the expression has no physical D1 leaf"
                    .into(),
            ));
        }
        let derived_spec = PanelSpec::try_new(
            &env.env.registry,
            &env.env.symbol_ids,
            market.to_string(),
            derived_inputs,
            asof_fields.clone(),
            window,
            as_of,
            Frequency::D1,
            universe.clone(),
            alfars_data::Usage::Research,
            alfars_data::PanelPriceBasis::Raw,
        )
        .map_err(|error| {
            LabError::Internal(format!("FactorRun q1_asof panel spec invalid: {error:?}"))
        })?;
        let derived_panel = env
            .factor_panel(&ctx, &calendar, &derived_spec, panel_budget)
            .map_err(|error| {
                LabError::Internal(format!(
                    "FactorRun q1_asof panel assembly failed: {error:?}"
                ))
            })?;
        if base_inputs.is_empty() {
            derived_panel
        } else {
            let base_spec = PanelSpec::try_new(
                &env.env.registry,
                &env.env.symbol_ids,
                market.to_string(),
                base_inputs,
                base_fields.clone(),
                window,
                as_of,
                Frequency::D1,
                universe,
                alfars_data::Usage::Research,
                base_price_basis,
            )
            .map_err(|error| {
                LabError::Internal(format!("FactorRun base D1 panel spec invalid: {error:?}"))
            })?;
            let base_panel = env
                .factor_panel(&ctx, &calendar, &base_spec, panel_budget)
                .map_err(|error| {
                    LabError::Internal(format!(
                        "FactorRun base D1 panel assembly failed: {error:?}"
                    ))
                })?;
            alfars_data::panel::align::quarterly::merge_q1_asof_d1_panel(
                &env.env.registry,
                base_panel,
                derived_panel,
            )
            .map_err(|error| {
                LabError::Internal(format!("FactorRun as-of panel merge failed: {error:?}"))
            })?
        }
    };
    // cr-066: the per-day participation mask aligned to the PANEL's date
    // axis — strict: a panel date absent from the mask's day axis is a
    // calendar divergence, an explicit Err (both sides should derive from
    // the same config-bound calendar). CR-201: a Q1 panel axis is a
    // report-period grid, so a per-day mask cannot be applied; the universe
    // identity still rides the PanelVersion contract/fingerprint (above).
    let participation = match &refs.mask {
        _ if frequency == Frequency::Q1 => None,
        None => None,
        Some(mask) => {
            let mut by_day: std::collections::BTreeMap<
                alfars_core::time::Date,
                std::collections::BTreeSet<InstrumentId>,
            > = std::collections::BTreeMap::new();
            for (day, bits) in mask.days.iter().zip(mask.members.iter()) {
                let date = parse_date(day)?;
                let members: std::collections::BTreeSet<InstrumentId> = mask
                    .axis
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| bits.as_bytes().get(*i) == Some(&b'1'))
                    .map(|(_, s)| alfars_data::storage::sources::stable_instrument_id(s))
                    .collect();
                by_day.insert(date, members);
            }
            let members = panel
                .dates()
                .iter()
                .map(|&td| {
                    Date::try_from(td)
                        .ok()
                        .and_then(|d| by_day.get(&d).cloned())
                        .ok_or_else(|| {
                            LabError::Internal(
                                "participation mask day mismatch: panel date absent from the \
                                 mask axis (cr-066 calendar divergence)"
                                    .into(),
                            )
                        })
                })
                .collect::<Result<Vec<_>, _>>()?;
            Some(alfars_expr::eval::Participation {
                members,
                min_count: 0,
                fingerprint: mask.fingerprint.clone(),
            })
        }
    };
    Ok(FactorPanelAssembly {
        panel,
        participation,
        window,
    })
}

/// The validated inputs of one shared factor panel group.
pub struct FactorPanelInputs {
    pub panel_inputs: Vec<PanelInput>,
    pub window: DateRange,
    pub has_derived_refs: bool,
    pub asof_fields: Vec<FieldName>,
    pub base_fields: Vec<FieldName>,
    pub expr_fields: Vec<FieldName>,
}

/// One assembled panel plus its aligned per-day participation mask.
pub struct FactorPanelAssembly {
    pub panel: alfars_data::Panel,
    pub participation: Option<alfars_expr::eval::Participation>,
    pub window: DateRange,
}

/// cr-044 T5: FactorRun station — real evaluation (EvalEngine::evaluate_batch).
/// inputs = [<factor_id>, <expression>, <market>, <data refs json>];
/// data refs = FactorDataRefs containing PoolRef inputs only. Inline value
/// envelopes are not part of the runtime schema; old artifacts must rerun
/// from Pool::panel. Artifact = "factorvalue:<json>".
pub fn run_factor_run(
    inputs: &[String],
    registry: &FactorRegistry,
    mut data_env: Option<&mut LabDataEnv>,
    audit: &mut AuditEngine,
    task_id: &TaskId,
    research_ctx: ResearchCtx,
) -> Result<String, LabError> {
    if inputs.len() != 4 {
        return Err(LabError::Internal(
            "FactorRun inputs must be [<factor_id>, <expression>, <market>, <data refs json>]"
                .into(),
        ));
    }
    let fid: u64 = inputs[0]
        .parse()
        .map_err(|_| LabError::Internal("factor id must be an integer".into()))?;
    let fid = registry
        .resolve_u64(fid)
        .ok_or_else(|| LabError::Internal("factor id not registered".into()))?;
    let refs: FactorDataRefs = serde_json::from_str(&inputs[3])
        .map_err(|e| LabError::Internal(format!("data refs json invalid: {e}")))?;
    // The dependent strict backtest's cap, injected by the Lab when it builds
    // the FactorRun data refs. It bounds the on-demand Data materialization
    // (retained Pool + one chunk transient), so the cap covers Data + the
    // executor instead of only post-materialization D*N matrices.
    let allocation_cap = refs.max_task_allocation_bytes;
    // cr-058 v9 direction normalization (ruling 11): "reverse" wraps the
    // user-written expression in `neg(...)` HERE, at evaluation — the
    // user-written text stays verbatim on inputs[1] (record.expression),
    // and the neg wrap never changes the field dependencies.
    let direction = refs.direction.clone().unwrap_or_else(|| "long".into());
    let signed_direction = match direction.as_str() {
        "long" => FactorDirection::Long,
        "reverse" => FactorDirection::Reverse,
        _ => {
            return Err(LabError::Internal(format!(
                "FactorRun direction must be \"long\"|\"reverse\" (got {direction:?})"
            )));
        }
    };
    let operators = OperatorRegistry::platform();
    let base_expr = parse_checked_program(&inputs[1], &operators)
        .map_err(|e| LabError::Internal(format!("expression parse failed: {e:?}")))?;
    let contract = registry
        .get(&fid)
        .ok_or_else(|| LabError::Internal("factor id not registered".into()))?;
    if base_expr.key() != &contract.expression.key() {
        return Err(LabError::Internal(
            "FactorRun expression does not match the reserved factor contract".into(),
        ));
    }
    if contract.market_params.markets.len() != 1
        || contract.market_params.markets[0].market != inputs[2]
    {
        return Err(LabError::Internal(
            "FactorRun market does not match the reserved factor contract".into(),
        ));
    }
    let expr = factor_direction_expression(base_expr, signed_direction, &operators)?;
    // CR-201: the panel frequency is the checked expression's own output
    // frequency. A pure-Q1 expression evaluates on the Q1 report-period
    // axis; D1 keeps its daily grid. Other frequency families stay rejected
    // at the PanelSpec boundary (and by the evaluator leaf gate).
    let frequency = expr.root_frequency();
    let env = data_env.as_mut().ok_or_else(|| {
        LabError::Internal(
            "FactorRun requires a config-assembled data environment (from_config)".into(),
        )
    })?;
    if frequency == Frequency::Q1 && env.onboarding_inputs.is_some() {
        // CR-201 §3.3: Q1 never rides the daily onboarding carrier
        // (`DailyFactorInputs::panel_for_spec` is D1-only by contract).
        return Err(LabError::Internal(
            "Q1 FactorRun cannot consume daily onboarding inputs (CR-201 P2 fail-closed)".into(),
        ));
    }
    if inputs[2] != "CN" {
        return Err(LabError::Internal(
            "FactorRun market must be exactly \"CN\"".into(),
        ));
    }
    let resolved = resolve_factor_panel_inputs(
        env,
        &refs,
        expr.referenced_fields(),
        frequency,
        audit,
        task_id,
        research_ctx,
        allocation_cap,
    )?;
    let stable_input = registry.stable_input_for_local(&fid);
    if let Some(stable) = stable_input {
        let market_scope = stable.release.market_params.markets.as_slice();
        if stable.definition.output_frequency != expr.root_frequency()
            || stable.contract.output_freq != expr.root_frequency()
            || stable.contract.market_params != stable.release.market_params
            || market_scope.len() != 1
            || market_scope[0].market != inputs[2]
        {
            return Err(LabError::Internal(
                "FactorRun expression frequency and owner-resolved market declaration do not match the stable release scope"
                    .into(),
            ));
        }
        let expected_direction = match stable.release.direction {
            FactorDirection::Long => "long",
            FactorDirection::Reverse => "reverse",
        };
        if direction != expected_direction {
            return Err(LabError::Internal(
                "FactorRun direction does not match stable release scope".into(),
            ));
        }
        if !stable.release.dependencies.is_empty() {
            return Err(LabError::Internal(
                "FactorRun cannot stamp a derived release before stable dependency inputs are wired"
                    .into(),
            ));
        }
        if let Some((resolved_base, sorted_excludes)) = stable.release.universe.named_pit() {
            let selection = refs.selection.as_ref().ok_or_else(|| {
                LabError::Internal(
                    "stable named-universe FactorRun requires Data-resolved selection evidence"
                        .into(),
                )
            })?;
            let mask = refs.mask.as_ref().ok_or_else(|| {
                LabError::Internal(
                    "stable named-universe FactorRun requires a materialized real mask".into(),
                )
            })?;
            if selection.resolved_base != resolved_base
                || selection.sorted_excludes != sorted_excludes
                || selection.semantics != "published-membership-minus-named-excludes"
            {
                return Err(LabError::Internal(
                    "FactorRun named-universe selection does not match stable release scope".into(),
                ));
            }
            let days = mask
                .days
                .iter()
                .map(|day| parse_date(day))
                .collect::<Result<Vec<_>, _>>()?;
            let lake = env
                .env
                .universe_lake_as_of(Some(research_panel_query(research_ctx)?.0))
                .map_err(|error| LabError::Internal(format!("universe lake: {error:?}")))?;
            let expected = lake
                .participation(resolved_base, sorted_excludes, &days)
                .map_err(|error| {
                    LabError::Internal(format!("stable universe participation: {error:?}"))
                })?;
            let mut expected_axis = std::collections::BTreeSet::new();
            for (_, members) in &expected {
                expected_axis.extend(members.iter().cloned());
            }
            let expected_axis = expected_axis.into_iter().collect::<Vec<_>>();
            let expected_bits = expected
                .iter()
                .map(|(_, members)| {
                    expected_axis
                        .iter()
                        .map(|symbol| if members.contains(symbol) { '1' } else { '0' })
                        .collect::<String>()
                })
                .collect::<Vec<_>>();
            let expected_fingerprint =
                alfars_data::legacy::research::universe::UniverseLake::participation_fingerprint(
                    resolved_base,
                    sorted_excludes,
                    &expected,
                );
            if mask.axis != expected_axis
                || mask.members != expected_bits
                || mask.fingerprint != expected_fingerprint
            {
                return Err(LabError::Internal(
                    "FactorRun materialized universe mask does not match the real Data owner"
                        .into(),
                ));
            }
        } else {
            if refs.selection.is_some() {
                return Err(LabError::Internal(
                    "explicit-universe release cannot consume a named selection envelope".into(),
                ));
            }
            let members = resolved
                .panel_inputs
                .iter()
                .map(|input| input.instrument())
                .collect::<Vec<_>>();
            let realized = PoolContract {
                base: PoolBase::Explicit(members),
                include_delisted: false,
                permission_floor: Permission::Full,
                mask_fingerprint: refs.mask.as_ref().map(|mask| mask.fingerprint.clone()),
            };
            let actual = env
                .pool
                .resolve_explicit_selection(&realized)
                .map_err(|error| {
                    LabError::Internal(format!("explicit universe resolution: {error:?}"))
                })?;
            if stable.release.universe.explicit_contract_fingerprint()
                != Some(actual.contract_fingerprint())
            {
                return Err(LabError::Internal(
                    "FactorRun explicit universe does not match stable release scope".into(),
                ));
            }
        }
    }
    if let Some(inputs) = &env.onboarding_inputs {
        onboarding_expression_allocation_with_code_history(
            &expr,
            inputs.dates().len(),
            inputs.instruments().len(),
            inputs.retained_allocation_bytes,
            inputs.max_allocation_bytes,
            inputs.security_code_history(),
        )?;
    }
    let assembly = assemble_factor_panel(
        env,
        &refs,
        resolved,
        &inputs[2],
        frequency,
        research_ctx,
        None,
    )?;
    let panel = assembly.panel;
    let participation = assembly.participation;
    let calendar_days = env
        .env
        .bound_calendar()
        .ok()
        .and_then(|c| crate::bound_calendar_epoch_days(&c));
    let request = PreparedEvalRequest::new(
        fid.clone(),
        expr,
        vec![ExprInput::panel(panel)],
        inputs[2].clone(),
        None,
        participation,
        &operators,
    )
    .map_err(|e| LabError::Internal(format!("evaluation preparation failed: {e:?}")))?
    .with_calendar_days(calendar_days);
    let engine = EvalEngine::new(&operators);
    let mut value = engine
        .evaluate_batch(&request)
        .map_err(|e| LabError::Internal(format!("evaluate failed: {e:?}")))?;
    drop(request);
    if let Some(inputs) = &env.onboarding_inputs {
        let window = env
            .onboarding_execution_window
            .ok_or_else(|| LabError::Internal("onboarding execution window is absent".into()))?;
        let remaining = inputs
            .max_allocation_bytes
            .checked_sub(inputs.retained_allocation_bytes)
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "retained Data exceeds cap".into(),
            })?;
        let (panel, version, mask) = inputs
            .project_factor(
                &env.env,
                value.panel(),
                &value.input_version,
                value.mask_fingerprint.as_deref(),
                window,
                remaining,
            )
            .map_err(|e| data_resource_error("factor execution projection", e))?;
        value = alfars_expr::eval::FactorValue::try_new(
            value.id,
            value.expression,
            value.market,
            value.version,
            panel,
            version,
            value.marks,
            Some(mask),
        )
        .map_err(|e| factor_resource_error("projected factor owner", e))?;
    }
    let data_registry = &env.env.registry;
    let input_version_wire = alfars_data::legacy::research::StablePanelVersion::from_runtime(
        &value.input_version,
        value.dates(),
        value.instruments(),
        data_registry,
        alfars_data::catalog_frequency_label(frequency),
        value.mask_fingerprint(),
        None,
    )
    .map_err(|error| {
        LabError::Internal(format!(
            "FactorRun stable panel-version projection failed: {error:?}"
        ))
    })?;
    let normalization = if direction == "reverse" {
        "neg(expr)".to_string()
    } else {
        String::new()
    };
    let stable_binding =
        stable_input.map(|input| (&input.release.id, &input.release.evaluation_id));
    let record = FactorValueRecord::from_value(
        &value,
        input_version_wire,
        data_registry,
        direction,
        inputs[1].clone(),
        normalization,
        stable_binding,
    )
    .map_err(|e| LabError::Internal(format!("factor value record invalid: {e:?}")))?;
    let json = serde_json::to_string(&record)
        .map_err(|e| LabError::Internal(format!("factorvalue json invalid: {e}")))?;
    Ok(format!("factorvalue:{json}"))
}

/// cr-057beta §E: PoolRef consumption — resolve the dataset by name
/// (registry `resolve`, unknown = explicit Err, never an ad-hoc name map),
/// the §A-bis symbol-bound gate (physical `symbol = None` = explicit Err; a
/// composite target is allowed — its members' same-symbol precondition is
/// enforced at stitch), and the station-time columns check (declared
/// columns must cover every expression field dependency). Then
/// `Pool::slice` under the station's visibility ctx (implementation-time
/// declaration, spec §3.8 station note "ctx pass-through, no exemption"):
/// the research lane with the evaluation instant as cutoff — the `run_diag`
/// station precedent (the EvalEngine itself carries no ctx; this slice is
/// the station's only data query; the ctx generation is epoch identity
/// metadata, inert for visibility admission).
///
/// cr-057beta §I controlled on-demand materialization: a physical dataset
/// with no current version, or a composite query failing `Unmaterialized` /
/// `StaleComposite`, triggers ONE bounded materialization (window = the
/// PoolRef window, bounded by construction) followed by ONE slice retry —
/// still missing = explicit Err, no loop; sync/stitch failures propagate
/// verbatim (no swallowing, no downgrade).
#[allow(clippy::too_many_arguments)]
fn pool_ref_slice(
    env: &mut LabDataEnv,
    pool_ref: &PoolRef,
    expr_fields: &[FieldName],
    audit: &mut AuditEngine,
    task_id: &TaskId,
    research_ctx: ResearchCtx,
    cap: Option<u64>,
    projected: bool,
    max_threads: Option<usize>,
) -> Result<ColumnSlice, LabError> {
    let start = parse_date(&pool_ref.window.0)?;
    let end = parse_date(&pool_ref.window.1)?;
    let window = DateRange::new(start, end)
        .ok_or_else(|| LabError::Internal("PoolRef window start > end".into()))?;
    // cr-064: table datasets carry many instruments — the ref names the
    // instrument it reads (per-symbol dataset identity is retired).
    let instrument = alfars_data::storage::sources::stable_instrument_id(&pool_ref.instrument);
    let handle = env.env.registry.resolve(&pool_ref.dataset).map_err(|e| {
        LabError::Internal(format!(
            "PoolRef dataset {:?} not registered: {e:?}",
            pool_ref.dataset
        ))
    })?;
    let physical = env.env.registry.find(&handle);
    for dep in expr_fields {
        // The expression carries the frequency prefix (`1d:close`); the
        // engine strips it at lookup (eval.rs `split_field`) and matches
        // the canonical field name — the dep check compares the same form.
        let (_, name) = alfars_expr::ast::split_field(dep.as_str());
        if !pool_ref.columns.iter().any(|c| c == name) {
            return Err(LabError::Internal(format!(
                "PoolRef columns {:?} miss expression dependency {:?} (declared columns must cover the expression field dependencies)",
                pool_ref.dataset, name
            )));
        }
    }
    let columns: Vec<FieldName> = pool_ref
        .columns
        .iter()
        .map(|c| FieldName::new(c.clone()))
        .collect();
    let ctx = VisibilityCtx::Research(research_ctx);
    let retry_err = |e: DataError| {
        LabError::Internal(format!(
            "PoolRef slice failed for {:?} after on-demand materialization (retried once, no loop): {e:?}",
            pool_ref.dataset
        ))
    };
    if physical.is_some() {
        if projected {
            let proj_names: Vec<String> = expr_fields
                .iter()
                .map(|dep| alfars_expr::ast::split_field(dep.as_str()).1.to_string())
                .collect();
            materialize_dataset_columns_on_demand(
                env,
                &pool_ref.dataset,
                window,
                &proj_names,
                Some((audit, task_id)),
                cap,
                max_threads,
            )?;
            return env
                .pool
                .slice(&ctx, &handle, instrument, window, &columns)
                .map_err(retry_err);
        }
        // §I: an unmaterialized physical dataset (no current version)
        // materializes on demand, then the slice is retried exactly once.
        if env.env.archive.try_current_version(&handle).is_none() {
            materialize_on_demand(env, &handle, window, audit, task_id, cap)?;
            return env
                .pool
                .slice(&ctx, &handle, instrument, window, &columns)
                .map_err(retry_err);
        }
    } else {
        // Composite target: the slice itself is fail-closed — only the
        // Unmaterialized / StaleComposite guards trigger materialization.
        match env.pool.slice(&ctx, &handle, instrument, window, &columns) {
            Ok(slice) => return Ok(slice),
            Err(DataError::Unmaterialized { .. } | DataError::StaleComposite { .. }) => {
                materialize_on_demand(env, &handle, window, audit, task_id, cap)?;
                return env
                    .pool
                    .slice(&ctx, &handle, instrument, window, &columns)
                    .map_err(retry_err);
            }
            Err(e) => {
                return Err(LabError::Internal(format!(
                    "PoolRef slice failed for {:?}: {e:?}",
                    pool_ref.dataset
                )));
            }
        }
    }
    env.pool
        .slice(&ctx, &handle, instrument, window, &columns)
        .map_err(|e| {
            LabError::Internal(format!(
                "PoolRef slice failed for {:?}: {e:?}",
                pool_ref.dataset
            ))
        })
}

/// cr-057beta §I: one bounded on-demand materialization. Physical target:
/// `sync_dataset` (Incremental — a first materialization has an empty
/// cursor, so Incremental IS the in-window baseline load, same semantics as
/// a first explicit DataSync). The physical window is synced in bounded
/// trading-session chunks so the Data transient is bounded by the chunk, not
/// by the whole run; incremental reload only replaces the pulled dates, so
/// every chunk leaves the earlier chunks' rows untouched. Composite target:
/// members first (registration order = handle-id order, same window/rules;
/// only members without a current version are (re)synced — a StaleComposite
/// with versioned members re-materializes via the stitch below, not via
/// re-pulls), recursing into a composite member (registration rejects
/// nesting; the recursion is defensive), then `stitch_composite`. Failures
/// propagate verbatim. A supplied allocation cap is enforced after each
/// chunk (the recorded retained Pool + one chunk transient); a cap rejection
/// rolls the dataset back to unmaterialized when the attempt started with no
/// current version. Every materialization is audit-trailed (§I: no task
/// artifact, but the audit domain records the trigger, dataset, window and
/// published version).
const ON_DEMAND_SYNC_CHUNK_SESSIONS: usize = 20;

fn materialization_chunks(
    env: &LabDataEnv,
    window: DateRange,
    chunk_sessions: usize,
) -> Vec<DateRange> {
    if chunk_sessions == 0 {
        return vec![window];
    }
    let Ok(calendar) = env.env.bound_calendar() else {
        return vec![window];
    };
    let days: Vec<Date> = calendar
        .semantics()
        .trading_days_in(window)
        .iter()
        .copied()
        .filter_map(|day| Date::try_from(day).ok())
        .collect();
    chunk_trading_days(&days, chunk_sessions, window)
}

fn chunk_trading_days(days: &[Date], chunk_sessions: usize, whole: DateRange) -> Vec<DateRange> {
    if chunk_sessions == 0 || days.len() <= chunk_sessions {
        return vec![whole];
    }
    days.chunks(chunk_sessions)
        .filter_map(|chunk| {
            DateRange::new(
                *chunk.first().expect("chunks are non-empty"),
                *chunk.last().expect("chunks are non-empty"),
            )
        })
        .collect()
}

#[cfg(test)]
pub fn materialize_on_demand_for_test(
    env: &mut LabDataEnv,
    handle: &DatasetHandle,
    window: DateRange,
    audit: &mut AuditEngine,
    task_id: &TaskId,
    cap: Option<u64>,
    chunk_sessions: usize,
) -> Result<(), LabError> {
    materialize_on_demand_with_chunk(env, handle, window, audit, task_id, cap, chunk_sessions)
}

fn materialize_on_demand(
    env: &mut LabDataEnv,
    handle: &DatasetHandle,
    window: DateRange,
    audit: &mut AuditEngine,
    task_id: &TaskId,
    cap: Option<u64>,
) -> Result<(), LabError> {
    materialize_on_demand_with_chunk(
        env,
        handle,
        window,
        audit,
        task_id,
        cap,
        ON_DEMAND_SYNC_CHUNK_SESSIONS,
    )
}

fn materialize_on_demand_with_chunk(
    env: &mut LabDataEnv,
    handle: &DatasetHandle,
    window: DateRange,
    audit: &mut AuditEngine,
    task_id: &TaskId,
    cap: Option<u64>,
    chunk_sessions: usize,
) -> Result<(), LabError> {
    if env.env.registry.find(handle).is_some() {
        return materialize_physical_on_demand(
            env,
            handle,
            window,
            audit,
            task_id,
            cap,
            chunk_sessions,
        );
    }
    let decl = env
        .env
        .registry
        .composite(handle)
        .ok_or_else(|| {
            LabError::Internal(format!(
                "on-demand materialization target {handle:?} is neither physical nor composite"
            ))
        })?
        .decl
        .clone();
    let mut members: Vec<DatasetHandle> = decl.fields.iter().map(|cf| cf.from).collect();
    members.sort_by_key(|h| h.0);
    members.dedup();
    for member in &members {
        if env.env.archive.try_current_version(member).is_none() {
            materialize_on_demand_with_chunk(
                env,
                member,
                window,
                audit,
                task_id,
                cap,
                chunk_sessions,
            )?;
        }
    }
    let receipt = {
        let LabDataEnv { env, pool, .. } = env;
        env.feed
            .stitch_composite(pool, handle, Some(window))
            .map_err(|e| {
                LabError::Internal(format!(
                    "on-demand stitch failed for composite {handle:?}: {e:?}"
                ))
            })?
    };
    audit_materialization(audit, task_id, &decl.name, window, &receipt.version)
}

fn materialize_physical_on_demand(
    env: &mut LabDataEnv,
    handle: &DatasetHandle,
    window: DateRange,
    audit: &mut AuditEngine,
    task_id: &TaskId,
    cap: Option<u64>,
    chunk_sessions: usize,
) -> Result<(), LabError> {
    let name = env.env.registry.descriptor(handle).name.clone();
    // Only an attempt that started with no current version may roll the
    // archive chain back on a cap rejection (a prior version is not ours).
    let started_unmaterialized = env.env.archive.try_current_version(handle).is_none();
    let chunks = materialization_chunks(env, window, chunk_sessions);
    let outcome = (|| -> Result<DataVersion, LabError> {
        let mut peak = 0_u64;
        let mut last_version: Option<DataVersion> = None;
        for chunk in &chunks {
            let before = env.pool.retained_data_bytes();
            let (_, receipt) = sync_dataset(env, &name, Some(*chunk), SyncMode::Incremental)?;
            let after = env.pool.retained_data_bytes();
            let growth = after.saturating_sub(before);
            // The chunk sync holds a few bounded copies of the chunk rows
            // before they reach the retained Pool. Charge the retained rows
            // plus a conservative two-chunk-growth transient so the plan cap
            // covers the Data peak, not only the post-sync live set.
            let estimate = after.saturating_add(growth.saturating_mul(2));
            peak = peak.max(estimate);
            if let Some(cap) = cap
                && estimate > cap
            {
                return Err(LabError::ResourceLimit {
                    detail: format!(
                        "on-demand Data materialization for {name:?} needs at least {estimate} bytes (retained {after} + bounded {}-session chunk transient); max_task_allocation_bytes is {cap}",
                        chunk_sessions
                    ),
                });
            }
            // An empty incremental pull publishes no version (the receipt
            // carries the placeholder empty fingerprint); never let that
            // placeholder stand in for a materialized version.
            if !receipt.receipt.version.fingerprint.is_empty() {
                last_version = Some(receipt.receipt.version);
            }
        }
        let retained = env.pool.retained_data_bytes();
        let peak = peak.max(retained);
        env.data_materialization_peak_bytes =
            Some(env.data_materialization_peak_bytes.unwrap_or(0).max(peak));
        // If every chunk was empty but the dataset had a prior version, the
        // audit reports that prior version; a never-materialized dataset
        // stays unmaterialized instead of being stamped with a placeholder.
        last_version
            .or_else(|| env.env.archive.try_current_version(handle))
            .ok_or_else(|| {
                LabError::Internal(format!(
                    "on-demand materialization for {name:?} published no version"
                ))
            })
    })();
    match outcome {
        Ok(version) => audit_materialization(audit, task_id, &name, window, &version),
        Err(error) => {
            if started_unmaterialized && env.env.archive.try_current_version(handle).is_some() {
                env.pool.clear_rows(handle);
                let _ = env.env.archive.discard_dataset_versions(handle);
            }
            Err(error)
        }
    }
}

/// Budget-driven, column-projected, chunked parallel materialization for
/// physical D1 datasets (`factor_matrix`, `t2_weights::build_market`,
/// `t2_weights::load_market_panel`).
///
/// - Inspects `Pool`'s per-column date coverage first; if every requested
///   column is already materialized for `window` and the dataset has a current
///   archive version, returns immediately with zero I/O.
/// - Pulls only the missing columns for the missing dates (skipping unrelated
///   tables like `daily_basic` when unused), decoding each chunk's daily
///   Parquet partitions in parallel across `Workers::resolve(max_threads, true)`
///   clamped to the remaining memory headroom.
#[allow(clippy::too_many_arguments)]
pub fn materialize_dataset_columns_on_demand(
    env: &mut LabDataEnv,
    dataset_name: &str,
    window: DateRange,
    required_columns: &[String],
    audit: Option<(&mut AuditEngine, &TaskId)>,
    cap: Option<u64>,
    max_threads: Option<usize>,
) -> Result<(), LabError> {
    let handle = env.env.registry.resolve(dataset_name).map_err(|e| {
        LabError::Internal(format!(
            "projected materialization dataset {dataset_name:?} not registered: {e:?}"
        ))
    })?;
    if env.env.registry.find(&handle).is_none() {
        return Err(LabError::Internal(format!(
            "projected materialization requires physical dataset, got composite {dataset_name:?}"
        )));
    }
    let expected_dates: Vec<Date> = env
        .env
        .bound_calendar()
        .ok()
        .map(|cal| {
            cal.semantics()
                .trading_days_in(window)
                .iter()
                .copied()
                .filter_map(|day| Date::try_from(day).ok())
                .collect()
        })
        .unwrap_or_default();
    let has_version = env.env.archive.try_current_version(&handle).is_some();
    // Narrow to only the columns that are actually missing on at least one
    // trading date in `window`.
    let missing_cols: Vec<String> = if expected_dates.is_empty() {
        if has_version {
            Vec::new()
        } else {
            required_columns.to_vec()
        }
    } else {
        required_columns
            .iter()
            .filter(|col| {
                !env.pool
                    .missing_dates_for_columns(&handle, &[(*col).clone()], &expected_dates)
                    .is_empty()
            })
            .cloned()
            .collect()
    };
    if missing_cols.is_empty() && has_version {
        return Ok(());
    }
    let cols_to_sync: Vec<String> = if missing_cols.is_empty() {
        required_columns.to_vec()
    } else {
        missing_cols
    };
    let missing_dates = if expected_dates.is_empty() {
        Vec::new()
    } else {
        env.pool
            .missing_dates_for_columns(&handle, &cols_to_sync, &expected_dates)
    };
    let started_unmaterialized = !has_version;
    let mut workers = super::strat_lgbm_research::parallel::Workers::resolve(max_threads, true)?;
    let retained_start = env.pool.retained_data_bytes();
    if let Some(cap) = cap {
        if retained_start > cap {
            return Err(LabError::ResourceLimit {
                detail: format!(
                    "retained Data ({retained_start} bytes) already exceeds max_bytes ({cap})"
                ),
            });
        }
        // Clamp worker thread count so stack overhead fits comfortably in remaining headroom.
        let headroom = cap - retained_start;
        while workers.count() > 1 && workers.overhead()? > headroom / 4 {
            workers = workers.capped(workers.count() / 2);
        }
    }
    // Conservative transient estimate per trading day (~6000 instruments × (cols*40 + 256)).
    let per_day_transient = 6_000_u64.saturating_mul((cols_to_sync.len().max(1) as u64) * 40 + 256);
    let mut chunk_sessions = (workers.count() * 4).clamp(ON_DEMAND_SYNC_CHUNK_SESSIONS, 64);
    if let Some(cap) = cap {
        let headroom = cap.saturating_sub(retained_start);
        let max_sessions = (headroom / per_day_transient.saturating_mul(3).max(1)) as usize;
        chunk_sessions = chunk_sessions.min(max_sessions.max(1)).max(1);
    }
    let is_single_file_panel = env
        .env
        .registry
        .find(&handle)
        .is_some_and(|desc| env.env.feed.source_is_single_file_panel(&desc.source));
    let chunks: Vec<DateRange> = if missing_dates.is_empty() || is_single_file_panel {
        vec![window]
    } else {
        chunk_trading_days(&missing_dates, chunk_sessions, window)
    };
    let outcome = (|| -> Result<DataVersion, LabError> {
        let mut peak = 0_u64;
        let mut last_version: Option<DataVersion> = None;
        for chunk in &chunks {
            let before = env.pool.retained_data_bytes();
            let (_, receipt) = sync_dataset_projected(
                env,
                dataset_name,
                Some(*chunk),
                SyncMode::Incremental,
                Some(&cols_to_sync),
                workers.count(),
            )?;
            let after = env.pool.retained_data_bytes();
            let growth = after.saturating_sub(before);
            let estimate = after
                .saturating_add(growth.saturating_mul(2))
                .saturating_add(workers.overhead()?);
            peak = peak.max(estimate);
            if let Some(cap) = cap
                && estimate > cap
            {
                return Err(LabError::ResourceLimit {
                    detail: format!(
                        "projected Data materialization for {dataset_name:?} ({cols_to_sync:?}) needs at least {estimate} bytes (retained {after} + bounded {chunk_sessions}-session chunk transient); max_task_allocation_bytes is {cap}"
                    ),
                });
            }
            if !receipt.receipt.version.fingerprint.is_empty() {
                last_version = Some(receipt.receipt.version);
            }
        }
        let retained = env.pool.retained_data_bytes();
        let peak = peak.max(retained);
        env.data_materialization_peak_bytes =
            Some(env.data_materialization_peak_bytes.unwrap_or(0).max(peak));
        last_version
            .or_else(|| env.env.archive.try_current_version(&handle))
            .ok_or_else(|| {
                LabError::Internal(format!(
                    "projected materialization for {dataset_name:?} published no version"
                ))
            })
    })();
    match outcome {
        Ok(version) => {
            if let Some((audit_engine, task_id)) = audit {
                audit_materialization(audit_engine, task_id, dataset_name, window, &version)?;
            }
            Ok(())
        }
        Err(error) => {
            if started_unmaterialized && env.env.archive.try_current_version(&handle).is_some() {
                env.pool.clear_rows(&handle);
                let _ = env.env.archive.discard_dataset_versions(&handle);
            }
            Err(error)
        }
    }
}

/// cr-057beta §I audit trail: on-demand materialization produces NO task
/// artifact (it is not a task), but the audit domain records (trigger task
/// id, materialized dataset, window, published version) through the
/// existing append channel — the `append_ritual` label pattern
/// (AuditPayload::Other, data-domain kind DataConfigChange).
fn audit_materialization(
    audit: &mut AuditEngine,
    task_id: &TaskId,
    dataset: &str,
    window: DateRange,
    version: &DataVersion,
) -> Result<(), LabError> {
    audit
        .append(
            &AuditEventKind::DataConfigChange,
            "lab",
            &AuditPayload::Other(format!(
                "ondemand-materialize:{}:{}:{}..{}:{}",
                task_id.as_str(),
                dataset,
                window.start().days(),
                window.end().days(),
                version.fingerprint
            )),
        )
        .map(|_| ())
        .map_err(|e| LabError::Internal(format!("audit append failed: {e}")))
}

/// cr-044 T5: BacktestRun station — frozen entry ResearchMode::run (BacktestEngine forbidden).
/// inputs = [<book artifact json>, <weights artifact json>, <signals json>,
///           <exec config json>, <data refs json>];
/// Artifact = "backtest:<json>" (BacktestRunRecord, lab I-27/I-28).
pub fn run_backtest(inputs: &[String]) -> Result<String, LabError> {
    if inputs.len() != 5 {
        return Err(LabError::Internal(
            "BacktestRun inputs must be [<book artifact json>, <weights artifact json>, <signals json>, <exec config json>, <data refs json>]".into(),
        ));
    }
    let book: serde_json::Value = serde_json::from_str(&inputs[0])
        .map_err(|e| LabError::Internal(format!("book artifact json invalid: {e}")))?;
    let book_fingerprint = book["fingerprint"].as_str().unwrap_or("").to_string();
    let weights_artifact_decl = book["weights_artifact"].as_str().unwrap_or("").to_string();
    let rebalance_dates: Vec<u64> = book["rebalance_dates"]
        .as_array()
        .map(|a| a.iter().filter_map(|v| v.as_u64()).collect())
        .unwrap_or_default();
    let assets: Vec<u64> = book["assets"]
        .as_array()
        .map(|a| a.iter().filter_map(|v| v.as_u64()).collect())
        .unwrap_or_default();
    if book_fingerprint.is_empty() || rebalance_dates.is_empty() || assets.is_empty() {
        return Err(LabError::Internal(
            "book artifact must carry fingerprint/rebalance_dates/assets".into(),
        ));
    }
    let weights: Vec<Vec<f64>> = serde_json::from_str(&inputs[1])
        .map_err(|e| LabError::Internal(format!("weights artifact json invalid: {e}")))?;
    let weights_artifact_actual = alfars_mine::source::simple_hash(&inputs[1]).to_string();
    if weights_artifact_decl != weights_artifact_actual {
        return Err(LabError::Internal(format!(
            "weights artifact hash mismatch: declared {weights_artifact_decl} vs actual {weights_artifact_actual}"
        )));
    }
    let signals: serde_json::Value = serde_json::from_str(&inputs[2])
        .map_err(|e| LabError::Internal(format!("signals json invalid: {e}")))?;
    let sig_rows: Vec<u64> = signals["rows"]
        .as_array()
        .map(|a| a.iter().filter_map(|v| v.as_u64()).collect())
        .unwrap_or_default();
    let sig_instruments: Vec<u64> = signals["instruments"]
        .as_array()
        .map(|a| a.iter().filter_map(|v| v.as_u64()).collect())
        .unwrap_or_default();
    if sig_rows.len() != rebalance_dates.len() || sig_instruments != assets {
        return Err(LabError::Internal(
            "signals rows/instruments must match book rebalance_dates/assets".into(),
        ));
    }
    let config: ResearchConfig = serde_json::from_str(&inputs[3])
        .map_err(|e| LabError::Internal(format!("exec config json invalid: {e}")))?;
    let refs: DataRefs = serde_json::from_str(&inputs[4])
        .map_err(|e| LabError::Internal(format!("data refs json invalid: {e}")))?;
    // T5 window = 1 instrument × ~1 year (cr-044 §8); multi-instrument is explicitly rejected, never approximated.
    if assets.len() != 1 || refs.inputs.len() != 1 {
        return Err(LabError::Internal(
            "T5 run_backtest supports one asset (e2e window = 1 instrument × ~1 year)".into(),
        ));
    }
    let declared = refs
        .data_version
        .as_ref()
        .map(version_to_data_version)
        .ok_or_else(|| {
            LabError::Internal(
                "BacktestRun data refs require the top-level data_version envelope (inline form; omittable for pure pool-ref inputs only, spec §3.8)"
                    .into(),
            )
        })?;
    // cr-057beta §E: the pool-ref migration of the remaining stations lands
    // with their own batches (§G) — BacktestRun consumes the inline form
    // only; a PoolRef input here is an explicit Err, never a silent ignore.
    let DataRefInput::Inline(input_ref) = &refs.inputs[0] else {
        return Err(LabError::Internal(
            "BacktestRun data refs support the inline form only (pool-ref migration lands with the BacktestRun batch, §G)"
                .into(),
        ));
    };
    let own = input_ref
        .version
        .as_ref()
        .map(version_to_data_version)
        .unwrap_or_else(|| declared.clone());
    if own != declared {
        return Err(LabError::Internal(format!(
            "data version mismatch (lab I-26): declared {} vs input {}",
            declared.fingerprint, own.fingerprint
        )));
    }
    let slice = column_to_slice(input_ref, &declared)?;
    let close_col = slice
        .columns
        .iter()
        .find(|(name, _)| name.0 == "close" || name.0 == "1d:close")
        .ok_or_else(|| LabError::Internal("backtest data refs need a close column".into()))?;
    let mut plans = Vec::new();
    for (i, d) in rebalance_dates.iter().enumerate() {
        let row_idx = slice
            .rows
            .iter()
            .position(|r| r.days() == *d)
            .ok_or_else(|| LabError::Internal(format!("rebalance date {d} not in data rows")))?;
        let price = close_col.1.get(row_idx).copied().unwrap_or(f64::NAN);
        let w = weights
            .get(i)
            .and_then(|row| row.first())
            .copied()
            .unwrap_or(0.0);
        let targets = alfars_portfolio::weights_to_target_positions(
            &[InstrumentId::new(assets[0])],
            &[w],
            &[price],
            config.capital,
            Timestamp::from_micros(d * 86_400_000_000),
            PositionSemantics {
                kind: alfars_portfolio::SemanticsKind::Weight,
                price_timing: alfars_portfolio::PriceTiming::PrevClose,
            },
        )
        .map_err(|e| LabError::Internal(format!("rebalance date {d}: {e}")))?;
        plans.push(
            RebalancePlan::new(targets)
                .map_err(|e| LabError::Internal(format!("plan rejected: {e:?}")))?,
        );
    }
    let result = ResearchMode::new()
        .run(&config, &MarketInput::Slice(slice), &plans)
        .map_err(|e| LabError::Internal(format!("research run failed: {e:?}")))?;
    let at = plans
        .last()
        .and_then(|p| p.targets().first())
        .map(|t| t.at.0)
        .unwrap_or(0);
    let mut record = BacktestRunRecord {
        book_fingerprint,
        nav: result.nav,
        returns: result.returns,
        fills_count: result.fills.len(),
        report: BacktestReportRecord::from_report(&result.report),
        deterministic_fingerprint: String::new(),
        at,
        data_version: declared.fingerprint.clone(),
    };
    let payload = serde_json::to_string(&record)
        .map_err(|e| LabError::Internal(format!("backtest record json invalid: {e}")))?;
    record.deterministic_fingerprint = alfars_mine::source::simple_hash(&payload).to_string();
    let artifact = serde_json::to_string(&record)
        .map_err(|e| LabError::Internal(format!("backtest artifact json invalid: {e}")))?;
    Ok(format!("backtest:{artifact}"))
}

/// cr-045 T6: ReconcileRun station — plan vs fills reconciliation (gross aggregation, lab I-31).
/// inputs = [<plan artifact json>, <fills json>] -> "reconcile:<json>".
pub fn run_reconcile(inputs: &[String]) -> Result<String, LabError> {
    if inputs.len() != 2 {
        return Err(LabError::Internal(
            "ReconcileRun inputs must be [<plan artifact json>, <fills json>]".into(),
        ));
    }
    let plan: StoredPlanJson = serde_json::from_str(&inputs[0])
        .map_err(|e| LabError::Internal(format!("plan artifact json invalid: {e}")))?;
    let fills: Vec<alfars_executor::Fill> = serde_json::from_str(&inputs[1])
        .map_err(|e| LabError::Internal(format!("fills json invalid: {e}")))?;
    let expected: Vec<ExpectedFill> = plan
        .targets
        .iter()
        .map(|t| ExpectedFill {
            instrument: t.instrument,
            qty: t.quantity,
        })
        .collect();
    // Gross aggregation (A-06): expected/actual by |q|; deviation as the per-instrument absolute side difference.
    let expected_qty: f64 = expected.iter().map(|e| e.qty.abs()).sum();
    let actual_fills: Vec<&alfars_executor::Fill> = fills
        .iter()
        .filter(|f| {
            matches!(
                f.status,
                alfars_executor::FillStatus::Filled | alfars_executor::FillStatus::Partial { .. }
            )
        })
        .collect();
    let actual_qty: f64 = actual_fills.iter().map(|f| f.filled_qty.abs()).sum();
    let fill_rate = if expected_qty > 0.0 {
        actual_qty / expected_qty
    } else {
        f64::NAN
    };
    let mut exp_map: HashMap<u64, f64> = HashMap::new();
    for e in &expected {
        *exp_map.entry(e.instrument).or_insert(0.0) += e.qty;
    }
    let mut act_map: HashMap<u64, f64> = HashMap::new();
    for f in &actual_fills {
        *act_map.entry(f.instrument.as_u64()).or_insert(0.0) += f.filled_qty;
    }
    let mut keys: Vec<u64> = exp_map.keys().chain(act_map.keys()).copied().collect();
    keys.sort_unstable();
    keys.dedup();
    let deviation: f64 = keys
        .iter()
        .map(|k| {
            (act_map.get(k).copied().unwrap_or(0.0) - exp_map.get(k).copied().unwrap_or(0.0)).abs()
        })
        .sum();
    // slippage: ref_price = value/qty; qty==0 or non-finite value -> fail-closed (I-31).
    let mut slip_num = 0.0;
    let mut slip_den = 0.0;
    for f in &actual_fills {
        let target = plan
            .targets
            .iter()
            .find(|t| t.instrument == f.instrument.as_u64())
            .ok_or_else(|| {
                LabError::Internal(format!(
                    "fill instrument {} not in plan",
                    f.instrument.as_u64()
                ))
            })?;
        if target.quantity == 0.0 || !target.value.is_finite() {
            return Err(LabError::Internal(
                "slippage reference price unavailable (fail-closed, lab I-31)".into(),
            ));
        }
        let ref_price = target.value / target.quantity;
        if !ref_price.is_finite() || ref_price <= 0.0 {
            return Err(LabError::Internal(
                "slippage reference price non-positive (fail-closed, lab I-31)".into(),
            ));
        }
        slip_num += f.filled_qty.abs() * (f.price - ref_price);
        slip_den += f.filled_qty.abs() * ref_price;
    }
    let slippage_bps = if slip_den > 0.0 {
        slip_num / slip_den * 10000.0
    } else {
        f64::NAN
    };
    let report = ExecutionReconcileReport {
        plan_id: plan.plan_id,
        expected,
        fills,
        expected_qty,
        actual_qty,
        fill_rate,
        slippage_bps,
        deviation,
        format_version: plan.format_version,
        at: plan.at,
    };
    let artifact = serde_json::to_string(&report)
        .map_err(|e| LabError::Internal(format!("reconcile artifact json invalid: {e}")))?;
    Ok(format!("reconcile:{artifact}"))
}

/// lab I-21 (cr-045): task-level window containment — BacktestRun (config.range) and
/// ReconcileRun (plan.at) windows must be ⊆ data_range; out-of-range is explicitly rejected.
pub fn validate_task_windows(
    tasks: &[TaskSpec],
    data_range: Option<DateRange>,
) -> Result<(), LabError> {
    let Some(dr) = data_range else {
        return Ok(());
    };
    for task in tasks {
        let range = match task.kind {
            TaskKind::BacktestRun => {
                if task.id.as_str().starts_with("account-backtest-") {
                    let request: alfars_executor::legacy::account_matrix::AccountBacktestRequest =
                        task.inputs
                            .first()
                            .ok_or_else(|| LabError::Internal("account task omits request".into()))
                            .and_then(|value| {
                                serde_json::from_str(value).map_err(|error| {
                                    LabError::Internal(format!(
                                        "account task request decode failed: {error}"
                                    ))
                                })
                            })?;
                    Some(request.window)
                } else {
                    let cfg: serde_json::Value = task
                        .inputs
                        .get(3)
                        .map(|s| serde_json::from_str(s).unwrap_or_default())
                        .unwrap_or_default();
                    let start = cfg["range"]["start"].as_u64();
                    let end = cfg["range"]["end"].as_u64();
                    match (start, end) {
                        (Some(a), Some(b)) => Some(
                            DateRange::new(Date::from_days(a as u32), Date::from_days(b as u32))
                                .ok_or_else(|| LabError::Internal("task window invalid".into()))?,
                        ),
                        _ => None,
                    }
                }
            }
            TaskKind::ReconcileRun => {
                let plan: serde_json::Value = task
                    .inputs
                    .first()
                    .map(|s| serde_json::from_str(s).unwrap_or_default())
                    .unwrap_or_default();
                plan["at"]
                    .as_u64()
                    .map(|at| {
                        let d = (at / 86_400_000_000) as u32;
                        DateRange::new(Date::from_days(d), Date::from_days(d))
                            .ok_or_else(|| LabError::Internal("reconcile window invalid".into()))
                    })
                    .transpose()?
            }
            TaskKind::MineRun => {
                task.inputs
                    .first()
                    .map(|bytes| {
                        let request = MineRunRequest::decode_canonical(bytes.as_bytes()).map_err(
                            |error| LabError::Internal(format!("MineRun request invalid: {error}")),
                        )?;
                        DateRange::new(
                            request.train.start(),
                            request
                                .test
                                .map_or(request.validation.end(), |window| window.end()),
                        )
                        .ok_or_else(|| LabError::Internal("MineRun window invalid".into()))
                    })
                    .transpose()?
            }
            _ => None,
        };
        if let Some(r) = range
            && (r.start() < dr.start() || r.end() > dr.end())
        {
            return Err(LabError::Internal(format!(
                "task '{}' window outside data_range (lab I-21)",
                task.id.as_str()
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// cr-057beta §B: the lab-held data environment + the DataSync station
// ---------------------------------------------------------------------------

/// cr-057beta §B: the lab-held data environment (spec data-surface §3.1
/// DataSync station note) — the `from_config`-assembled
/// Feed/Pool/Archive/Registry (`AssembledDataEnv`, no longer discarded)
/// plus the long-lived row-face Pool, the sync/stitch materialization point
/// both the DataSync and (batch 3) FactorRun stations reach through. The
/// Pool holds its own `Arc<Archive>` share (cr-057beta: `Pool` owns the Arc
/// instead of borrowing — an env+Pool struct with a borrowing Pool would be
/// self-referential). Labs built without `from_config` hold no env; the
/// DataSync station is then an explicit Err, never a panic.
pub struct LabDataEnv {
    pub env: AssembledDataEnv,
    pub pool: alfars_data::Pool,
    /// cr-058 v6: query-time universe (set_universe) — the raw filter text
    /// plus the parsed symbol set (empty = no universe filter declared).
    pub universe: Option<String>,
    pub universe_symbols: Vec<String>,
    /// Installed only while a private, frozen onboarding candidate executes.
    pub onboarding_inputs:
        Option<std::sync::Arc<alfars_data::legacy::research::factor_inputs::DailyFactorInputs>>,
    pub onboarding_execution_window: Option<DateRange>,
    /// Bounded on-demand Data materialization: the recorded peak of the
    /// retained Pool/Archive plus one chunk transient. `None` = no on-demand
    /// materialization happened in this Lab. `assemble_factor_backtest_record`
    /// charges this (and the current retained Pool) as `existing_peak_bytes`
    /// so the strict cap covers Data + executor instead of only D*N matrices.
    pub data_materialization_peak_bytes: Option<u64>,
}

/// cr-058 v6: parse a universe filter into a symbol set. Field vocabulary =
/// symbol/code/asset_class (supply = TOML `[[instrument.symbols]]`;
/// industry-style dimension fields have no supply channel — DEBT-076, such
/// fields are a configuration Err). Forms: `field in ('a','b')` /
/// `field = 'x'`, AND-joined conditions intersect. Parse failure = Err.
pub fn parse_universe_filter(
    filter: &str,
    symbols: &[alfars_data::InstrumentSymbol],
) -> Result<Vec<String>, LabError> {
    let f = filter.trim();
    if f.is_empty() {
        return Err(LabError::Internal(
            "universe filter must be non-empty".into(),
        ));
    }
    let mut out: Option<Vec<String>> = None;
    for cond in f.split(" and ") {
        let cond = cond.trim();
        if cond.is_empty() {
            return Err(LabError::Internal(
                "universe filter: empty condition".into(),
            ));
        }
        let parse_in = |cond: &str| -> Option<(String, Vec<String>)> {
            let (field, rest) = cond.split_once(" in ")?;
            let rest = rest.trim().strip_prefix('(')?.strip_suffix(')')?;
            let vals: Vec<String> = rest
                .split(',')
                .map(|v| v.trim().trim_matches('\'').to_string())
                .filter(|v| !v.is_empty())
                .collect();
            if vals.is_empty() {
                return None;
            }
            Some((field.trim().to_string(), vals))
        };
        let parse_eq = |cond: &str| -> Option<(String, String)> {
            let (field, rest) = cond.split_once('=')?;
            let v = rest.trim().trim_matches('\'');
            if v.is_empty() {
                return None;
            }
            Some((field.trim().to_string(), v.to_string()))
        };
        let these: Vec<String> = if let Some((field, vals)) = parse_in(cond) {
            match field.as_str() {
                "symbol" | "code" => vals,
                other => {
                    return Err(LabError::Internal(format!(
                        "universe filter: field {other:?} outside the symbol/code/asset_class \
                         vocabulary (dimension fields need the DEBT-076 supply channel)"
                    )));
                }
            }
        } else if let Some((field, val)) = parse_eq(cond) {
            match field.as_str() {
                "symbol" | "code" => vec![val],
                "asset_class" => symbols
                    .iter()
                    .filter(|s| format!("{:?}", s.asset_class).to_lowercase() == val.to_lowercase())
                    .map(|s| s.symbol.clone())
                    .collect(),
                other => {
                    return Err(LabError::Internal(format!(
                        "universe filter: field {other:?} outside the symbol/code/asset_class \
                         vocabulary (dimension fields need the DEBT-076 supply channel)"
                    )));
                }
            }
        } else {
            return Err(LabError::Internal(format!(
                "universe filter: unparseable condition {cond:?} (forms: `field in ('a','b')` \
                 or `field = 'x'`, AND-joined)"
            )));
        };
        out = Some(match out {
            None => these,
            Some(prev) => prev.into_iter().filter(|s| these.contains(s)).collect(),
        });
    }
    Ok(out.unwrap_or_default())
}

impl LabDataEnv {
    pub(super) fn factor_panel(
        &self,
        visibility: &VisibilityCtx,
        calendar: &alfars_data::BoundCalendar,
        spec: &PanelSpec,
        budget: Option<u64>,
    ) -> Result<alfars_data::Panel, DataError> {
        // CR-201 §3.3: Q1 owns a direct cutoff-time PIT projection over the
        // flat panel file, never the Pool row face nor the daily onboarding
        // carrier. The assembler charges its own allocation; the FactorRun
        // caller passes no budget (Phase 5 adds the cap).
        if spec.frequency == Frequency::Q1 {
            if self.onboarding_inputs.is_some() {
                return Err(DataError::Internal {
                    reason: "a Q1 panel projection cannot consume daily onboarding inputs"
                        .to_string(),
                });
            }
            return alfars_data::panel::align::quarterly::assemble_q1_panel(
                &self.env, spec, visibility, calendar,
            );
        }
        // Lead ruling 2026-11-15: the derived `1d:<field>_asof` dataset is a
        // Data-owned daily projection of the Q1 PIT panel, never a Feed/Pool
        // row read. A spec that mixes derived and physical D1 inputs is
        // rejected here; FactorRun assembles the two panels separately and
        // merges them through `merge_q1_asof_d1_panel`, so no expression or
        // evaluator ever sees a multi-panel context.
        if spec.frequency == Frequency::D1 {
            let derived = spec
                .inputs
                .iter()
                .filter(|input| self.env.registry.is_q1_asof(&input.dataset))
                .count();
            if derived > 0 {
                if derived != spec.inputs.len() {
                    return Err(DataError::Internal {
                        reason: "a mixed D1 PanelSpec cannot mix q1_asof and physical datasets; assemble and merge the two panels instead"
                            .to_string(),
                    });
                }
                if self.onboarding_inputs.is_some() {
                    return Err(DataError::Internal {
                        reason: "a q1_asof panel projection cannot consume daily onboarding inputs"
                            .to_string(),
                    });
                }
                return alfars_data::panel::align::quarterly::assemble_q1_asof_d1_panel(
                    &self.env, spec, visibility, calendar,
                );
            }
        }
        match &self.onboarding_inputs {
            Some(inputs) => {
                let remaining = inputs
                    .max_allocation_bytes
                    .checked_sub(inputs.retained_allocation_bytes)
                    .ok_or_else(|| DataError::ResourceLimit {
                        detail: "retained onboarding Data exceeds the cap".into(),
                    })?;
                inputs.panel_for_spec(
                    &self.env,
                    visibility,
                    calendar,
                    spec,
                    budget.map_or(remaining, |b| b.min(remaining)),
                )
            }
            None => match budget {
                Some(bytes) => self.pool.panel_bounded(visibility, calendar, spec, bytes),
                None => self.pool.panel(visibility, calendar, spec),
            },
        }
    }

    pub fn new(env: AssembledDataEnv) -> Self {
        let master = alfars_data::Master::new(&env.archive, &env.registry);
        let pool = env.pool(&master);
        Self {
            env,
            pool,
            universe: None,
            universe_symbols: Vec::new(),
            onboarding_inputs: None,
            onboarding_execution_window: None,
            data_materialization_peak_bytes: None,
        }
    }

    /// cr-058 v6: set (or clear, via None) the query-time universe.
    pub fn set_universe(&mut self, filter: Option<String>) -> Result<(), LabError> {
        self.universe = filter.clone();
        self.universe_symbols = match filter {
            None => Vec::new(),
            Some(f) => parse_universe_filter(&f, &self.env.instruments)?,
        };
        Ok(())
    }
}

/// cr-057beta §B/§I: the sync-invocation path shared by the DataSync
/// station and (batch 3) the station request-driven on-demand
/// materialization. Resolve the dataset by name through the registry
/// (unknown = explicit Err, never an ad-hoc name map); the §A-bis
/// symbol-bound gate (row-face verbs accept symbol-bound datasets only —
/// the date-keyed Pool row model carries no instrument axis); the source
/// comes from the descriptor (dataset:source 1:1 discipline, never an
/// input); then `Feed::sync` executes on the lab-held env. A composite
/// name is an explicit Err — composites materialize through stitch, not
/// sync.
pub fn sync_dataset(
    env: &mut LabDataEnv,
    dataset: &str,
    window: Option<DateRange>,
    mode: SyncMode,
) -> Result<(DatasetHandle, SyncReceipt), LabError> {
    sync_dataset_projected(env, dataset, window, mode, None, 1)
}

pub fn sync_dataset_projected(
    env: &mut LabDataEnv,
    dataset: &str,
    window: Option<DateRange>,
    mode: SyncMode,
    projected_fields: Option<&[String]>,
    max_threads: usize,
) -> Result<(DatasetHandle, SyncReceipt), LabError> {
    let LabDataEnv { env, pool, .. } = env;
    let handle = env.registry.resolve(dataset).map_err(|e| {
        LabError::Internal(format!(
            "DataSync dataset {dataset:?} not registered: {e:?}"
        ))
    })?;
    let descriptor = env.registry.find(&handle).ok_or_else(|| {
        LabError::Internal(format!(
            "DataSync dataset {dataset:?} is a composite — composites materialize via stitch, not sync"
        ))
    })?;
    let source = descriptor.source;
    env.feed
        .sync_projected(
            pool,
            &source,
            &handle,
            mode,
            window,
            projected_fields,
            max_threads,
        )
        .map(|receipt| (handle, receipt))
        .map_err(|e| LabError::Internal(format!("DataSync sync failed for {dataset:?}: {e:?}")))
}

/// cr-057beta §B: dependent-composite cascade stitch — after a successful
/// member sync, every registered composite whose authoritative field map
/// references the member is re-materialized via `stitch_composite`, in
/// registration order (handle ids issue in registration order). §A-bis
/// precondition enforced HERE: all members must share the same
/// `Some(symbol)` — a mismatch or a None binding is an explicit Err. A
/// stitch failure is a station-level explicit Err; the member version
/// advance is a fact and is NOT rolled back (the I-44 stale guard keeps the
/// query side fail-closed, and stitch's own atomicity leaves no half-made
/// composite version).
fn cascade_stitch(
    env: &mut LabDataEnv,
    member: &DatasetHandle,
    window: Option<DateRange>,
) -> Result<(), LabError> {
    let LabDataEnv { env, pool, .. } = env;
    let mut composites = env.registry.composite_handles();
    composites.sort_by_key(|h| h.0);
    for composite in composites {
        let Some(registration) = env.registry.composite(&composite) else {
            continue;
        };
        if !registration.decl.fields.iter().any(|cf| cf.from == *member) {
            continue;
        }
        let decl = registration.decl.clone();
        let mut members: Vec<DatasetHandle> = decl.fields.iter().map(|cf| cf.from).collect();
        members.sort_by_key(|h| h.0);
        members.dedup();
        // cr-064: the same-symbol member precondition is retired — the
        // stitch axis is (date, instrument) with field-level authority.
        env.feed
            .stitch_composite(pool, &composite, window)
            .map_err(|e| {
                LabError::Internal(format!(
                    "cascade stitch failed for composite {:?} after member {member:?} sync (member version advance NOT rolled back): {e:?}",
                    composite
                ))
            })?;
    }
    Ok(())
}

/// DataSync window: two empty strings = None (the full-coverage window —
/// legal only for symbol-bound datasets, enforced by the symbol-bound
/// gate); otherwise both ends parse as YYYY-MM-DD (a bad format or an
/// inverted window is an explicit Err).
fn parse_sync_window(start: &str, end: &str) -> Result<Option<DateRange>, LabError> {
    if start.is_empty() && end.is_empty() {
        return Ok(None);
    }
    if start.is_empty() || end.is_empty() {
        return Err(LabError::Internal(
            "DataSync window must be both empty (full coverage) or both YYYY-MM-DD".into(),
        ));
    }
    let start = parse_date(start)?;
    let end = parse_date(end)?;
    Ok(Some(DateRange::new(start, end).ok_or_else(|| {
        LabError::Internal("DataSync window start > end".into())
    })?))
}

/// DataSync mode — closed vocabulary: "full" ↔ FullBaseline, "incremental"
/// ↔ Incremental; anything else is an explicit Err.
fn parse_sync_mode(mode: &str) -> Result<SyncMode, LabError> {
    match mode {
        "full" => Ok(SyncMode::FullBaseline),
        "incremental" => Ok(SyncMode::Incremental),
        other => Err(LabError::Internal(format!(
            "DataSync mode must be \"full\" or \"incremental\" (got {other:?})"
        ))),
    }
}

/// cr-057beta §B: DataSync station — the spec §3.1 "lab triggers, data
/// executes" landing point. inputs = [<dataset name>, <window start
/// YYYY-MM-DD>, <window end YYYY-MM-DD>, <mode>] (the FactorRun 4-tuple
/// precedent); source is NOT an input (dataset:source 1:1 — the descriptor
/// determines it). After a successful member sync the dependent-composite
/// cascade stitch runs (registration order, same-symbol precondition
/// §A-bis); a stitch failure is a station explicit Err with the member
/// version advance left in place. Artifact = "sync:<receipt json>" (the
/// factor:/book: vocabulary shape). No self-scheduling: cron/periodic
/// triggers are out of scope (§G.1).
pub fn run_data_sync(
    inputs: &[String],
    data_env: Option<&mut LabDataEnv>,
) -> Result<String, LabError> {
    if inputs.len() != 4 {
        return Err(LabError::Internal(
            "DataSync inputs must be [<dataset name>, <window start YYYY-MM-DD>, <window end YYYY-MM-DD>, <mode>]".into(),
        ));
    }
    let window = parse_sync_window(&inputs[1], &inputs[2])?;
    let mode = parse_sync_mode(&inputs[3])?;
    let env = data_env.ok_or_else(|| {
        LabError::Internal(
            "DataSync requires a config-assembled data environment (lab not built via from_config)"
                .into(),
        )
    })?;
    let (handle, receipt) = sync_dataset(env, &inputs[0], window, mode)?;
    cascade_stitch(env, &handle, window)?;
    let version = &receipt.receipt.version;
    let json = serde_json::json!({
        "dataset": inputs[0],
        "fingerprint": version.fingerprint,
        "schema": format!("{}.{}", version.schema.major, version.schema.minor),
        "created_at_micros": version.created_at.micros(),
        "supersedes": version.supersedes.as_ref().map(|v| v.fingerprint.clone()),
        "marks": receipt.receipt.marks.iter().map(|m| m.rule.as_str()).collect::<Vec<_>>(),
    })
    .to_string();
    Ok(format!("sync:{json}"))
}

// cr-057beta §I: `task_id` joins the dispatch context — the FactorRun
// station's on-demand materialization audit trail records the trigger task.
// ---------------------------------------------------------------------------
// cr-058 §C: MatrixScreenRun station — five inputs
// [<weights json>, <matrix data refs json>, <cost json>, <nav_mode>,
// <capital>] → T1 factor-level screen via `ResearchMode::run_matrix`.
// Market inputs are selected from the startup-validated MarketInputBinding
// table, independently of the factor's data lineage.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct MatrixMarketBindingRequest {
    schema_version: String,
}

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct MatrixRefs {
    market: MatrixMarketBindingRequest,
}

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct MatrixWeightBundle {
    schema_version: String,
    factor: FactorValueRecord,
    bins: usize,
}

/// cr-058 v5: bilateral cost declaration JSON — four proportional rates on
/// traded notional; defaults = alpha.py fee/slippage family (non-zero).
fn buy_fee_default() -> f64 {
    0.0005
}
fn sell_fee_default() -> f64 {
    0.0015
}
fn buy_slippage_default() -> f64 {
    0.001
}
fn sell_slippage_default() -> f64 {
    0.001
}

#[derive(Debug, Clone, serde::Deserialize)]
struct RawCostDecl {
    #[serde(default = "buy_fee_default")]
    buy_fee: f64,
    #[serde(default = "sell_fee_default")]
    sell_fee: f64,
    #[serde(default = "buy_slippage_default")]
    buy_slippage: f64,
    #[serde(default = "sell_slippage_default")]
    sell_slippage: f64,
}

fn date_series_pairs(
    series: &alfars_executor::legacy::research::DateSeries,
) -> Vec<(TradingDate, f64)> {
    series
        .dates()
        .iter()
        .copied()
        .zip(series.values().iter().copied())
        .collect()
}

/// A research instant cutoff is exclusive. Panel `as_of` is an inclusive
/// query point, so bind it to the last representable instant admitted by the
/// research context instead of falsely labelling the cutoff instant as visible.
pub(super) fn research_panel_query(
    research_ctx: ResearchCtx,
) -> Result<(Timestamp, VisibilityCtx), LabError> {
    let query_micros = match research_ctx.cutoff() {
        ResearchCutoff::Instant(cutoff) => cutoff.micros().checked_sub(1).ok_or_else(|| {
            LabError::Internal(
                "research cutoff has no earlier representable Panel as_of instant".into(),
            )
        })?,
        ResearchCutoff::Date(cutoff) => cutoff
            .days()
            .checked_add(1)
            .and_then(|days| days.checked_mul(86_400_000_000))
            .and_then(|next_day| next_day.checked_sub(1))
            .ok_or_else(|| {
                LabError::Internal(
                    "research date cutoff has no representable Panel as_of instant".into(),
                )
            })?,
    };
    Ok((
        Timestamp::from_micros(query_micros),
        VisibilityCtx::Research(research_ctx),
    ))
}

/// The source catalog takes an inclusive instant; bind it to the same last
/// admitted microsecond as the market panels, preserving the run generation.
pub(super) fn research_share_exchange_query(
    research_ctx: ResearchCtx,
) -> Result<(Timestamp, VisibilityCtx), LabError> {
    let (as_of, _) = research_panel_query(research_ctx)?;
    Ok((
        as_of,
        VisibilityCtx::Research(ResearchCtx::new(
            ResearchCutoff::Instant(as_of),
            research_ctx.generation(),
        )),
    ))
}

fn run_matrix_screen_t1(
    inputs: &[String],
    dep_artifacts: &[String],
    data_env: Option<&mut LabDataEnv>,
    research_ctx: ResearchCtx,
) -> Result<String, LabError> {
    let request: MatrixWeightBundle = serde_json::from_str(&inputs[0])
        .map_err(|error| LabError::Internal(format!("matrix weights v1 invalid: {error}")))?;
    if request.schema_version != "matrix-weights.v1" || request.bins < 2 {
        return Err(LabError::Internal(
            "matrix weights v1 requires a FactorValueRecord and bins >= 2".into(),
        ));
    }
    let env = data_env.ok_or_else(|| {
        LabError::Internal("MatrixScreenRun v1 requires a config-assembled data environment".into())
    })?;
    let factor_json = serde_json::to_string(&request.factor)
        .map_err(|error| LabError::Internal(format!("matrix factor encode failed: {error}")))?;
    let factor = FactorValueRecord::decode(&factor_json, Some(&env.env.registry))
        .map_err(|error| LabError::Internal(format!("matrix factor invalid: {error:?}")))?;
    let direction = match factor.direction() {
        "long" => FactorDirection::Long,
        "reverse" => FactorDirection::Reverse,
        other => {
            return Err(LabError::Internal(format!(
                "matrix factor direction must be long|reverse, got {other:?}"
            )));
        }
    };
    let shared_backtests = dep_artifacts
        .iter()
        .filter_map(|artifact| artifact.strip_prefix("factorbacktest:"))
        .collect::<Vec<_>>();
    if shared_backtests.len() > 1 {
        return Err(LabError::Internal(
            "MatrixScreenRun accepts at most one shared FactorBacktest artifact".into(),
        ));
    }
    let (labels, long_short_matrix) = if let Some(json) = shared_backtests.first() {
        let backtest = FactorBacktestRecord::decode(json).map_err(|error| {
            LabError::Internal(format!("shared FactorBacktest artifact invalid: {error:?}"))
        })?;
        if backtest.factor_instance != factor.deterministic_fingerprint()
            || backtest.factor_input_version != *factor.stable_input_version()
            || backtest.direction != direction
            || backtest.config.bins != request.bins
        {
            return Err(LabError::Internal(
                "MatrixScreenRun shared factor/weight identity mismatch".into(),
            ));
        }
        (backtest.qcut_labels, backtest.long_short_weights)
    } else {
        let factor_core = factor
            .panel_wire()
            .clone()
            .try_into_core()
            .map_err(|error| {
                LabError::Internal(format!("matrix factor panel invalid: {error:?}"))
            })?;
        let labels = factor_qcut_labels_from_panel(
            &factor_core,
            factor.stable_input_version().clone(),
            factor.deterministic_fingerprint().into(),
            factor.version_seq(),
            factor.stable_input_version().fingerprint.clone(),
            direction,
            request.bins,
            u64::MAX,
        )
        .map_err(|error| factor_resource_error("matrix qcut failed", error))?;
        let long_short = signed_top_bottom_weights(&labels, u64::MAX)
            .map_err(|error| factor_resource_error("matrix long-short failed", error))?;
        (labels, long_short)
    };
    let weight_layers = (0..request.bins)
        .map(|bin| {
            alfars_expr::legacy::qcut::factor_weight_matrix(
                &labels,
                alfars_expr::legacy::qcut::FactorWeightSubject::Layer { bin: bin as u32 },
                u64::MAX,
            )
            .map_err(|error| factor_resource_error("matrix layer failed", error))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let weight_layer_views = weight_layers
        .iter()
        .map(to_executor_weight_view)
        .collect::<Result<Vec<_>, _>>()?;
    let long_short_view = to_executor_weight_view(&long_short_matrix)?;
    let weights = LayerWeightSet::try_from_weight_inputs(&weight_layer_views, &long_short_view)
        .map_err(|error| LabError::Internal(format!("weight family invalid: {error:?}")))?;
    let calendar = env.env.bound_calendar().map_err(|error| {
        LabError::Internal(format!(
            "MatrixScreenRun requires the config-assembled BoundCalendar: {error:?}"
        ))
    })?;
    let long_short_wire = long_short_matrix
        .to_panel_core()
        .map_err(|error| LabError::Internal(format!("long-short panel invalid: {error:?}")))?
        .to_wire();
    let factor_version = factor
        .input_version()
        .try_into_version_for_axes(&long_short_wire, &env.env.registry)
        .map_err(|error| {
            LabError::Internal(format!("factor input version wire invalid: {error:?}"))
        })?;
    let refs: MatrixRefs = serde_json::from_str(&inputs[1])
        .map_err(|error| LabError::Internal(format!("market binding request invalid: {error}")))?;
    if refs.market.schema_version != "market-input-bindings.v1" {
        return Err(LabError::Internal(
            "MatrixScreenRun accepts market-input-bindings.v1 only".into(),
        ));
    }
    let dates = weights.long_short().dates();
    let instruments = weights.long_short().instruments();
    let first_date = dates
        .first()
        .ok_or_else(|| LabError::Internal("matrix weights have an empty date axis".into()))?;
    let last_date = dates
        .last()
        .ok_or_else(|| LabError::Internal("matrix weights have an empty date axis".into()))?;
    let window = DateRange::new(
        Date::from_days(first_date.days() as u32),
        Date::from_days(last_date.days() as u32),
    )
    .ok_or_else(|| LabError::Internal("matrix weight date window invalid".into()))?;
    let input_fields = vec![
        FieldName::new("close"),
        FieldName::new("vwap"),
        FieldName::new("amount"),
        FieldName::new("adj_factor"),
    ];
    let output_fields = vec![
        FieldName::new("close"),
        FieldName::new("vwap"),
        FieldName::new("amount"),
    ];
    // cr-064: one (market, frequency) binding names one mixed market table;
    // every axis instrument reads the same table through its own rows.
    let market_binding = env
        .env
        .market_input("CN", Frequency::D1)
        .map_err(|error| LabError::Internal(format!("matrix market binding missing: {error:?}")))?;
    let mut panel_inputs = Vec::with_capacity(instruments.len());
    for instrument in instruments {
        let binding = market_binding;
        let dataset = env
            .env
            .registry
            .resolve(binding.dataset())
            .map_err(|error| {
                LabError::Internal(format!(
                    "matrix market dataset {:?} is not registered: {error:?}",
                    binding.dataset()
                ))
            })?;
        panel_inputs.push(PanelInput::new(dataset, *instrument, input_fields.clone()));
    }
    let (as_of, ctx) = research_panel_query(research_ctx)?;
    let panel_spec = PanelSpec::try_new(
        &env.env.registry,
        &env.env.symbol_ids,
        "CN".to_string(),
        panel_inputs,
        output_fields,
        window,
        as_of,
        Frequency::D1,
        None,
        alfars_data::Usage::Research,
        alfars_data::PanelPriceBasis::BackwardAdjusted {
            anchor: alfars_data::AdjustmentAnchor::FirstValid,
        },
    )
    .map_err(|error| LabError::Internal(format!("matrix panel spec invalid: {error:?}")))?;
    let mut panel = env
        .pool
        .panel(&ctx, &calendar, &panel_spec)
        .map_err(|error| LabError::Internal(format!("matrix panel assembly failed: {error:?}")))?;
    // cr-068 (E-1/I-50): overlay the FactorRun participation mask onto the
    // assembled market panel — same day × same instrument (the axes are
    // exact-equal by the assertion below). Masked cells become
    // NotInUniverse on every market channel; the executor then freezes
    // trades at suspended/masked cells instead of erroring (E-2).
    if factor.mask_fingerprint().is_some() {
        let factor_wire = factor.panel_wire();
        let factor_core = factor_wire.clone().try_into_core().map_err(|error| {
            LabError::Internal(format!("matrix factor mask panel invalid: {error:?}"))
        })?;
        if factor_core.shape().0 != 1
            || factor_core.dates() != dates
            || factor_core.instruments() != instruments
        {
            return Err(LabError::Internal(
                "matrix factor mask panel must be single-channel with exact weight axes".into(),
            ));
        }
        let mask = factor_core.channel_missing(0).map_err(|error| {
            LabError::Internal(format!("matrix factor mask plane unavailable: {error:?}"))
        })?;
        panel.overlay_participation_mask(mask).map_err(|error| {
            LabError::Internal(format!("matrix market mask overlay failed: {error:?}"))
        })?;
    }
    let market = MatrixMarketInput::try_from_panel(panel)
        .map_err(|error| LabError::Internal(format!("matrix market invalid: {error:?}")))?;
    if market.dates() != dates || market.instruments() != instruments {
        return Err(LabError::Internal(
            "canonical market axes must equal weight axes".into(),
        ));
    }
    market
        .validate_factor_input_version(&factor_version)
        .map_err(|error| {
            LabError::Internal(format!("factor/market provenance mismatch: {error:?}"))
        })?;
    let raw_cost: RawCostDecl = serde_json::from_str(&inputs[2])
        .map_err(|error| LabError::Internal(format!("cost json invalid: {error}")))?;
    let cost = T1CostDecl {
        buy_fee: raw_cost.buy_fee,
        sell_fee: raw_cost.sell_fee,
        buy_slippage: raw_cost.buy_slippage,
        sell_slippage: raw_cost.sell_slippage,
    };
    let nav_mode = match inputs[3].as_str() {
        "Compound" => NavMode::Compound,
        "Additive" => NavMode::Additive,
        value => {
            return Err(LabError::Internal(format!(
                "MatrixScreenRun nav_mode must be Compound|Additive, got {value:?}"
            )));
        }
    };
    let capital: f64 = inputs[4]
        .parse()
        .map_err(|_| LabError::Internal("MatrixScreenRun capital must be numeric".into()))?;
    let participation_cap: f64 = inputs
        .get(5)
        .map(String::as_str)
        .unwrap_or("0.05")
        .parse()
        .map_err(|_| {
            LabError::Internal("MatrixScreenRun participation_cap must be numeric".into())
        })?;
    let config = ResearchConfig {
        matching: MatchingDecl::default_bar(),
        cost: CostConfig::default(),
        capital,
        range: window,
        sampling: alfars_contracts::domain_ids::strat_risk::SamplingSemantics::FixedPointLatest,
        bar_form: BarComputeForm::MatrixScreen,
    };
    let outcome = ResearchMode::new()
        .run_matrix(
            &config,
            &market,
            &weights,
            &cost,
            nav_mode,
            participation_cap,
        )
        .map_err(|error| LabError::Internal(format!("MatrixScreenRun failed: {error:?}")))?;
    let layers = outcome
        .layers
        .iter()
        .map(|layer| LayerScreenRecord {
            bin: layer.bin,
            nav: date_series_pairs(&layer.nav),
            returns: layer.returns.values().to_vec(),
            report: BacktestReportRecord::from_report(&layer.report),
        })
        .collect();
    let ls = outcome.long_short;
    let long_short = LongShortRecord {
        nav: date_series_pairs(&ls.nav),
        returns: ls.returns.values().to_vec(),
        report: BacktestReportRecord::from_report(&ls.report),
        spread: ls.spread,
        long_leg: LegScreenRecord {
            nav: date_series_pairs(&ls.long_leg.nav),
            returns: ls.long_leg.returns.values().to_vec(),
            report: BacktestReportRecord::from_report(&ls.long_leg.report),
        },
        short_leg: LegScreenRecord {
            nav: date_series_pairs(&ls.short_leg.nav),
            returns: ls.short_leg.returns.values().to_vec(),
            report: BacktestReportRecord::from_report(&ls.short_leg.report),
        },
        direction: factor.direction().to_string(),
    };
    let market_version = StablePanelVersion::from_version(market.version(), &env.env.registry)
        .map_err(|error| LabError::Internal(format!("market version wire failed: {error:?}")))?;
    let (valuation, execution, participation_notional) = market.canonical_roles();
    let market_panel = market.panel().core().to_wire();
    let instrument_symbols = instruments
        .iter()
        .map(|instrument| {
            env.env
                .symbol_ids
                .get(&instrument.as_u64())
                .cloned()
                .ok_or_else(|| {
                    LabError::Internal(format!(
                        "matrix result instrument {:?} has no authoritative symbol",
                        instrument
                    ))
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut record = MatrixScreenRecord {
        layers,
        long_short,
        diagnostics: outcome.diagnostics,
        deterministic_fingerprint: String::new(),
        at: dates.last().map(|date| date.days()).unwrap_or(0),
        weight_provenance: WeightProvenanceWire {
            schema_version: "factor-instance.v1".into(),
            factor_instance: factor.deterministic_fingerprint().into(),
        },
        factor_input_version: factor.input_version().clone(),
        market_input_version: market_version,
        market_roles: MarketRoleBindings {
            valuation: valuation.as_str().to_string(),
            execution: execution.as_str().to_string(),
            participation_notional: participation_notional.as_str().to_string(),
            price_basis: "research_backward_first_valid".to_string(),
        },
        layer_weight_matrices: weight_layers,
        long_short_weight_fingerprint: long_short_matrix.payload_fingerprint.clone(),
        long_short_weight_matrix: long_short_matrix,
        market_panel,
        nav_mode: inputs[3].clone(),
        buy_fee: cost.buy_fee,
        sell_fee: cost.sell_fee,
        buy_slippage: cost.buy_slippage,
        sell_slippage: cost.sell_slippage,
        participation_cap,
        instruments: instrument_symbols,
    };
    let payload = serde_json::to_string(&record)
        .map_err(|error| LabError::Internal(format!("matrix record invalid: {error}")))?;
    record.deterministic_fingerprint = alfars_mine::source::simple_hash(&payload).to_string();
    let artifact = serde_json::to_string(&record)
        .map_err(|error| LabError::Internal(format!("matrix record invalid: {error}")))?;
    Ok(format!("matrixscreen:{artifact}"))
}

pub fn run_matrix_screen(
    inputs: &[String],
    dep_artifacts: &[String],
    data_env: Option<&mut LabDataEnv>,
    research_ctx: ResearchCtx,
) -> Result<String, LabError> {
    if inputs.len() != 5 && inputs.len() != 6 {
        return Err(LabError::Internal(
            "MatrixScreenRun inputs must contain V1 weights, market binding request, costs, nav mode, capital, and optional participation cap".into(),
        ));
    }
    let weights: serde_json::Value = serde_json::from_str(&inputs[0])
        .map_err(|error| LabError::Internal(format!("matrix weights v1 invalid: {error}")))?;
    if weights
        .get("schema_version")
        .and_then(serde_json::Value::as_str)
        != Some("matrix-weights.v1")
    {
        return Err(LabError::Internal(
            "MatrixScreenRun accepts matrix-weights.v1 only; rerun the factor screen".into(),
        ));
    }
    run_matrix_screen_t1(inputs, dep_artifacts, data_env, research_ctx)
}

/// The same onboarding-only allowance at planning and execution. Expr owns the
/// scalar cache cardinality; the existing input/output/scratch reserves stay
/// unchanged. This does not consume DEBT-013's general memory estimator or prove
/// whole-run peak allocation.
pub(super) fn onboarding_expression_allocation(
    expression: &alfars_expr::CheckedExpr,
    dates: usize,
    instruments: usize,
    retained_input_bytes: u64,
    max_task_allocation_bytes: u64,
) -> Result<u64, LabError> {
    let slots = alfars_expr::eval::scalar_cache_slots(expression)
        .map_err(|error| factor_resource_error("onboarding scalar cache", error))?;
    let peak = (|| {
        let cells = dates.checked_mul(instruments)?;
        let node_bytes = slots
            .checked_add(8)?
            .checked_mul(std::mem::size_of::<f64>())?;
        let input_bytes = expression.referenced_fields().len().checked_mul(
            std::mem::size_of::<f64>() + std::mem::size_of::<Option<MissingReason>>(),
        )?;
        let working = cells.checked_mul(node_bytes.checked_add(input_bytes)?.checked_add(64)?)?;
        u64::try_from(working)
            .ok()?
            .checked_add(retained_input_bytes)
    })();
    match peak {
        Some(bytes) if bytes <= max_task_allocation_bytes => Ok(bytes),
        _ => Err(LabError::ResourceLimit {
            detail: format!(
                "onboarding Expr input, cache and scratch require {peak:?} bytes; cap {max_task_allocation_bytes}"
            ),
        }),
    }
}

/// Eight native/stable copies cover evaluation, projection and record
/// conversion; two wire workspaces cover the distinct Data and Lab carriers.
/// A worker grant stays reserved while its two-snapshot record awaits consume.
pub(super) fn onboarding_expression_allocation_with_code_history(
    expression: &alfars_expr::CheckedExpr,
    dates: usize,
    instruments: usize,
    retained_input_bytes: u64,
    max_task_allocation_bytes: u64,
    context: Option<&alfars_data::legacy::research::SecurityCodeHistorySnapshot>,
) -> Result<u64, LabError> {
    let extra = if let Some(context) = context {
        context
            .validate()
            .map_err(|e| data_resource_error("feature context", e))?;
        (8 * alfars_data::legacy::research::SNAPSHOT_OWNER_MAX_BYTES
            + 2 * alfars_data::legacy::research::SNAPSHOT_DECODE_BYTES) as u64
    } else {
        0
    };
    let retained =
        retained_input_bytes
            .checked_add(extra)
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "feature context allowance overflow".into(),
            })?;
    onboarding_expression_allocation(
        expression,
        dates,
        instruments,
        retained,
        max_task_allocation_bytes,
    )
}

/// Plan strict execution with the same remaining grant at onboarding and run time.
/// Retained calculation inputs coexist with every strict-execution stage.
pub(super) fn factor_allocation_plan_with_retained_inputs(
    dates: usize,
    instruments: usize,
    retained_input_bytes: u64,
    max_task_allocation_bytes: u64,
) -> Result<FactorBacktestResourcePlan, LabError> {
    let remaining = max_task_allocation_bytes
        .checked_sub(retained_input_bytes)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "retained Data exceeds the strict-execution allocation cap".into(),
        })?;
    let mut plan = factor_allocation_plan(dates, instruments, remaining)?;
    let overflow = || LabError::ResourceLimit {
        detail: "retained Data task allocation overflow".into(),
    };
    plan.existing_peak_bytes = plan
        .existing_peak_bytes
        .checked_add(retained_input_bytes)
        .ok_or_else(overflow)?;
    if retained_input_bytes > 0 {
        // Prepared Data projects through scratch planes and constructs lineage
        // for every instrument. The Pool-only D*N grant can undercount those
        // axes on short, wide panels; use Data's own acquisition bound.
        for allocation in &mut plan.allocations {
            let role = match allocation.stage {
                FactorAllocationStage::ClosePanel | FactorAllocationStage::ExecutionPanel => {
                    Some((
                        2,
                        1,
                        PanelPriceBasis::BackwardAdjusted {
                            anchor: alfars_data::AdjustmentAnchor::FirstValid,
                        },
                    ))
                }
                FactorAllocationStage::RawAmountPanel
                | FactorAllocationStage::DailyTradableState => Some((1, 1, PanelPriceBasis::Raw)),
                FactorAllocationStage::PositionReturnPanel => Some((2, 2, PanelPriceBasis::Raw)),
                _ => None,
            };
            if let Some((inputs, outputs, basis)) = role {
                let required =
                    alfars_data::legacy::research::factor_inputs::daily_factor_panel_allocation(
                        dates,
                        instruments,
                        inputs,
                        outputs,
                        basis,
                        remaining,
                    )
                    .map_err(|error| data_resource_error("strict Data panel allocation", error))?;
                allocation.requested_capacity_bytes =
                    allocation.requested_capacity_bytes.max(required);
                allocation.allocation_budget_bytes = allocation.requested_capacity_bytes;
            }
        }
    }
    let mut retained = plan.existing_peak_bytes;
    for allocation in &mut plan.allocations {
        allocation.retained_before_bytes = retained;
        retained = retained
            .checked_add(allocation.requested_capacity_bytes)
            .ok_or_else(overflow)?;
        allocation.live_after_bytes = retained;
    }
    if retained > max_task_allocation_bytes {
        return Err(LabError::ResourceLimit {
            detail: format!(
                "retained Data strict execution requires {retained} bytes; cap {max_task_allocation_bytes}"
            ),
        });
    }
    plan.planned_peak_bytes = retained;
    plan.new_peak_bytes = retained - plan.existing_peak_bytes;
    plan.max_task_allocation_bytes = max_task_allocation_bytes;
    Ok(plan)
}

pub(super) fn factor_allocation_plan_with_source(
    dates: usize,
    instruments: usize,
    retained_input_bytes: u64,
    max_task_allocation_bytes: u64,
    source: Option<&alfars_data::legacy::research::ShareExchangeSnapshot>,
) -> Result<FactorBacktestResourcePlan, LabError> {
    let mut plan = factor_allocation_plan_with_retained_inputs(
        dates,
        instruments,
        retained_input_bytes,
        max_task_allocation_bytes,
    )?;
    let Some(source) = source else {
        return Ok(plan);
    };
    let overflow = || LabError::ResourceLimit {
        detail: "share-exchange task allocation overflow".into(),
    };
    let cells = (dates as u64)
        .checked_mul(instruments as u64)
        .ok_or_else(overflow)?;
    let source_bytes = alfars_core::codec::canonical_json::canonical_json_exact_len(source)
        .map_err(|_| overflow())? as u64;
    let axes = (dates as u64)
        .checked_mul(8192)
        .and_then(|v| v.checked_add((instruments as u64).checked_mul(32768)?))
        .and_then(|v| v.checked_add(64 * 1024 * 1024))
        .ok_or_else(overflow)?;
    // Two raw carriers plus scale construction, source owner and transient
    // partition/codec overlap. Data independently enforces its stage grant.
    let inputs = cells
        .checked_mul(384)
        .and_then(|v| v.checked_add(axes))
        .and_then(|v| v.checked_add(source_bytes.checked_mul(16)?))
        .ok_or_else(overflow)?;
    let serial_extra = cells
        .checked_mul(512)
        .and_then(|v| v.checked_add(axes))
        .and_then(|v| v.checked_add(source_bytes.checked_mul(64)?))
        .and_then(|v| {
            v.checked_add(
                (dates as u64)
                    .checked_mul(source.terms().len() as u64)?
                    .checked_mul(512)?,
            )
        })
        .ok_or_else(overflow)?;
    let serial = plan
        .allocations
        .iter_mut()
        .find(|a| a.stage == FactorAllocationStage::SerialMatrix)
        .ok_or_else(|| LabError::Internal("allocation plan missing SerialMatrix stage".into()))?;
    serial.requested_capacity_bytes = serial
        .requested_capacity_bytes
        .checked_add(serial_extra)
        .ok_or_else(overflow)?;
    serial.allocation_budget_bytes = serial.requested_capacity_bytes;
    plan.allocations.push(FactorAllocationBudget {
        ordinal: 9,
        stage: FactorAllocationStage::ShareExchangeInputs,
        retained_before_bytes: 0,
        requested_capacity_bytes: inputs,
        live_after_bytes: 0,
        allocation_budget_bytes: inputs,
    });
    let mut retained = plan.existing_peak_bytes;
    for allocation in &mut plan.allocations {
        allocation.retained_before_bytes = retained;
        retained = retained
            .checked_add(allocation.requested_capacity_bytes)
            .ok_or_else(overflow)?;
        allocation.live_after_bytes = retained;
    }
    if retained > max_task_allocation_bytes {
        return Err(LabError::ResourceLimit {
            detail: format!(
                "source-aware strict execution requires {retained} bytes; cap {max_task_allocation_bytes}"
            ),
        });
    }
    plan.planned_peak_bytes = retained;
    plan.new_peak_bytes = retained - plan.existing_peak_bytes;
    plan.max_task_allocation_bytes = max_task_allocation_bytes;
    plan.accounting_version = "factor-backtest-memory.v2".into();
    Ok(plan)
}

/// Add custody to the unchanged legacy plan before any execution allocation.
/// Stage grants include native/stable conversion and escaped wire scratch;
/// the conservative cumulative plan also retains each stage's output copies.
pub(super) fn factor_allocation_plan_with_code_history(
    dates: usize,
    instruments: usize,
    retained_input_bytes: u64,
    max_task_allocation_bytes: u64,
    source: Option<&alfars_data::legacy::research::ShareExchangeSnapshot>,
    context: Option<&alfars_data::legacy::research::SecurityCodeHistorySnapshot>,
) -> Result<FactorBacktestResourcePlan, LabError> {
    let mut plan = factor_allocation_plan_with_source(
        dates,
        instruments,
        retained_input_bytes,
        max_task_allocation_bytes,
        source,
    )?;
    let Some(context) = context else {
        return Ok(plan);
    };
    context
        .validate()
        .map_err(|e| data_resource_error("factor plan context", e))?;
    let owner = alfars_data::legacy::research::SNAPSHOT_OWNER_MAX_BYTES as u64;
    let wire = alfars_data::legacy::research::SNAPSHOT_DECODE_BYTES as u64;
    let overflow = || LabError::ResourceLimit {
        detail: "factor custody plan overflow".into(),
    };
    // Existing FactorValueRecord retains distinct Lab/Data versions; rebuilding
    // each wire is charged in addition to those two owners.
    plan.existing_peak_bytes = plan
        .existing_peak_bytes
        .checked_add(2 * owner + 2 * wire)
        .ok_or_else(overflow)?;
    let mut held = plan.existing_peak_bytes;
    for stage in &mut plan.allocations {
        let (copies, wire_copies) = match stage.stage {
            FactorAllocationStage::QcutLabels | FactorAllocationStage::SignedTopBottomWeights => {
                (4, 1)
            }
            FactorAllocationStage::ClosePanel
            | FactorAllocationStage::ExecutionPanel
            | FactorAllocationStage::SizingPanel
            | FactorAllocationStage::RawAmountPanel
            | FactorAllocationStage::PositionReturnPanel => (4, 1),
            // Input integrity reconstruction, returned state and its version,
            // source comparisons and the state's eight-version clone reserve.
            FactorAllocationStage::DailyTradableState => (12, 2),
            // Four price roles, their native/stable conversions, share-scale's
            // eightfold wire owner bound, source snapshot and recheck.
            FactorAllocationStage::ShareExchangeInputs => (40, 4),
            // Result/report copies can coexist with all previously held owners.
            FactorAllocationStage::SerialMatrix => (32, 4),
        };
        stage.requested_capacity_bytes = stage
            .requested_capacity_bytes
            .checked_add(copies * owner + wire_copies * wire)
            .ok_or_else(overflow)?;
        stage.allocation_budget_bytes = stage.requested_capacity_bytes;
        stage.retained_before_bytes = held;
        held = held
            .checked_add(stage.requested_capacity_bytes)
            .ok_or_else(overflow)?;
        stage.live_after_bytes = held;
    }
    if held > max_task_allocation_bytes {
        return Err(LabError::ResourceLimit {
            detail: format!(
                "factor custody plan requires {held} bytes; cap {max_task_allocation_bytes}"
            ),
        });
    }
    plan.planned_peak_bytes = held;
    plan.new_peak_bytes = held - plan.existing_peak_bytes;
    Ok(plan)
}

fn factor_allocation_plan(
    dates: usize,
    instruments: usize,
    max_task_allocation_bytes: u64,
) -> Result<FactorBacktestResourcePlan, LabError> {
    let label_dates = dates;
    let cells = dates
        .checked_mul(instruments)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "factor backtest D*N overflow".into(),
        })?;
    let checked = |per_cell: usize, per_date: usize| -> Result<u64, LabError> {
        cells
            .checked_mul(per_cell)
            .and_then(|value| value.checked_add(dates.checked_mul(per_date)?))
            .and_then(|value| u64::try_from(value).ok())
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "factor backtest memory accounting overflow".into(),
            })
    };
    // Listing metadata covers the full PIT stock master, independently of D*N.
    // Data still charges each map entry and rejects an exhausted stage grant.
    let state_bytes = checked(64, 1024)?
        .checked_add(16 * 1024 * 1024)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "daily state listing reservation overflow".into(),
        })?;
    let requested = [
        checked(16, 16)?,
        checked(8, 8)?,
        checked(64, 1024)?,
        checked(64, 1024)?,
        checked(64, 1024)?,
        checked(64, 1024)?,
        checked(128, 1024)?,
        state_bytes,
        checked(std::mem::size_of::<f64>() * 20, 4096)?,
    ];
    let stages = [
        FactorAllocationStage::QcutLabels,
        FactorAllocationStage::SignedTopBottomWeights,
        FactorAllocationStage::ClosePanel,
        FactorAllocationStage::ExecutionPanel,
        FactorAllocationStage::SizingPanel,
        FactorAllocationStage::RawAmountPanel,
        FactorAllocationStage::PositionReturnPanel,
        FactorAllocationStage::DailyTradableState,
        FactorAllocationStage::SerialMatrix,
    ];
    let existing_peak_bytes = checked(32, 1024)?;
    let mut retained = existing_peak_bytes;
    let mut allocations = Vec::new();
    allocations
        .try_reserve_exact(stages.len())
        .map_err(|_| LabError::ResourceLimit {
            detail: "factor backtest allocation-plan reservation failed".into(),
        })?;
    for (ordinal, (stage, requested_capacity_bytes)) in
        stages.into_iter().zip(requested).enumerate()
    {
        let live_after_bytes = retained
            .checked_add(requested_capacity_bytes)
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "factor backtest peak overflow".into(),
            })?;
        allocations.push(FactorAllocationBudget {
            ordinal,
            stage,
            retained_before_bytes: retained,
            requested_capacity_bytes,
            live_after_bytes,
            allocation_budget_bytes: requested_capacity_bytes,
        });
        retained = live_after_bytes;
    }
    if max_task_allocation_bytes == 0 || retained > max_task_allocation_bytes {
        return Err(LabError::ResourceLimit {
            detail: format!(
                "factor backtest requires {retained} planned bytes, max_task_allocation_bytes is {max_task_allocation_bytes}"
            ),
        });
    }
    Ok(FactorBacktestResourcePlan {
        dates,
        label_dates,
        instruments,
        existing_peak_bytes,
        new_peak_bytes: retained - existing_peak_bytes,
        planned_peak_bytes: retained,
        allocations,
        max_task_allocation_bytes,
        accounting_version: "factor-backtest-memory.v1".into(),
    })
}

/// Fund the fixed `stock_basic` PIT listing workspace inside the
/// `DailyTradableState` stage. The stage covers state custody + the executor
/// listing (`execution_listing_dates`); the latter has a data-derived,
/// universe-independent file bound that a D*N-only formula cannot see. Add
/// the measured planning peak to that stage and re-chain the cumulative
/// plan, then enforce the same strict cap (fail closed before execution).
pub(super) fn add_daily_state_listing_bytes(
    plan: &mut FactorBacktestResourcePlan,
    listing_bytes: u64,
) -> Result<(), LabError> {
    if listing_bytes == 0 {
        return Ok(());
    }
    let stage = plan
        .allocations
        .iter_mut()
        .find(|allocation| allocation.stage == FactorAllocationStage::DailyTradableState)
        .ok_or_else(|| LabError::Internal("daily tradable-state stage is absent".into()))?;
    stage.requested_capacity_bytes = stage
        .requested_capacity_bytes
        .checked_add(listing_bytes)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "daily tradable-state listing allocation overflow".into(),
        })?;
    stage.allocation_budget_bytes = stage.requested_capacity_bytes;
    let mut retained = plan.existing_peak_bytes;
    for allocation in &mut plan.allocations {
        allocation.retained_before_bytes = retained;
        retained = retained
            .checked_add(allocation.requested_capacity_bytes)
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "factor backtest peak overflow".into(),
            })?;
        allocation.live_after_bytes = retained;
    }
    if retained > plan.max_task_allocation_bytes {
        return Err(LabError::ResourceLimit {
            detail: format!(
                "daily tradable-state listing requires {listing_bytes} bytes; planned peak {retained} exceeds max_task_allocation_bytes {}",
                plan.max_task_allocation_bytes
            ),
        });
    }
    plan.planned_peak_bytes = retained;
    plan.new_peak_bytes = retained - plan.existing_peak_bytes;
    Ok(())
}

pub(super) fn factor_resource_error(context: &str, error: alfars_expr::FactorError) -> LabError {
    match error {
        alfars_expr::FactorError::ResourceLimit { detail } => LabError::ResourceLimit {
            detail: format!("{context}: {detail}"),
        },
        other => LabError::Internal(format!("{context}: {other:?}")),
    }
}

pub(super) fn data_resource_error(context: &str, error: DataError) -> LabError {
    match error {
        DataError::ResourceLimit { detail } => LabError::ResourceLimit {
            detail: format!("{context}: {detail}"),
        },
        other => LabError::Internal(format!("{context}: {other:?}")),
    }
}

fn executor_resource_error(context: &str, error: alfars_executor::ExecError) -> LabError {
    match error {
        alfars_executor::ExecError::ResourceLimit(detail) => LabError::ResourceLimit {
            detail: format!("{context}: {detail}"),
        },
        other => LabError::Internal(format!("{context}: {other:?}")),
    }
}

fn diag_resource_error(context: &str, error: alfars_diag::DiagError) -> LabError {
    match error {
        alfars_diag::DiagError::ResourceLimit => LabError::ResourceLimit {
            detail: format!("{context}: allocator refused a checked reservation"),
        },
        other => LabError::Internal(format!("{context}: {other:?}")),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn factor_market_role(
    env: &mut LabDataEnv,
    calendar: &alfars_data::BoundCalendar,
    research_ctx: ResearchCtx,
    dates: &[TradingDate],
    instruments: &[InstrumentId],
    field: &str,
    basis: PanelPriceBasis,
    participation_fingerprint: Option<String>,
    methodology_version: &str,
    allocation_budget_bytes: u64,
) -> Result<VersionedPanelInput, LabError> {
    let first = dates
        .first()
        .ok_or_else(|| LabError::Internal("factor backtest date axis is empty".into()))?;
    let last = dates
        .last()
        .ok_or_else(|| LabError::Internal("factor backtest date axis is empty".into()))?;
    let window = DateRange::new(
        Date::from_days(first.days() as u32),
        Date::from_days(last.days() as u32),
    )
    .ok_or_else(|| LabError::Internal("factor backtest market window invalid".into()))?;
    let dataset_name = env
        .env
        .market_input("CN", Frequency::D1)
        .map(|binding| binding.dataset().to_string())
        .or_else(|_| {
            env.env
                .routes
                .get("1d")
                .cloned()
                .ok_or_else(|| LabError::Internal("market dataset binding missing (declare [[data.market_inputs]] or [data.routes] \"1d\")".into()))
        })?;
    let dataset = env.env.registry.resolve(&dataset_name).map_err(|error| {
        LabError::Internal(format!("factor backtest market dataset invalid: {error:?}"))
    })?;
    let mut fields = vec![FieldName::new(field)];
    if matches!(basis, PanelPriceBasis::BackwardAdjusted { .. }) {
        fields.push(FieldName::new("adj_factor"));
    }
    let panel_inputs = instruments
        .iter()
        .map(|instrument| PanelInput::new(dataset, *instrument, fields.clone()))
        .collect::<Vec<_>>();
    let (as_of, ctx) = research_panel_query(research_ctx)?;
    let spec = PanelSpec::try_new(
        &env.env.registry,
        &env.env.symbol_ids,
        "CN".into(),
        panel_inputs,
        vec![FieldName::new(field)],
        window,
        as_of,
        Frequency::D1,
        None,
        alfars_data::Usage::Research,
        basis,
    )
    .map_err(|error| LabError::Internal(format!("factor {field} panel spec invalid: {error:?}")))?;
    let panel = env
        .factor_panel(&ctx, calendar, &spec, Some(allocation_budget_bytes))
        .map_err(|mut error| {
            if let alfars_data::DataError::PriceUnavailable { reason } = &mut error {
                for id in instruments {
                    if let Some(sym) = env.env.symbol_ids.get(&id.as_u64()) {
                        let needle = format!("InstrumentId({})", id.as_u64());
                        if reason.contains(&needle) {
                            *reason = reason.replace(&needle, &format!("{sym} ({needle})"));
                        }
                    }
                }
            }
            data_resource_error(&format!("factor {field} panel assembly failed"), error)
        })?;
    if panel.dates() != dates || panel.instruments() != instruments {
        return Err(LabError::Internal(format!(
            "factor {field} panel axes do not match FactorRun"
        )));
    }
    let version = DataStablePanelVersion::from_runtime(
        panel.version(),
        panel.dates(),
        panel.instruments(),
        &env.env.registry,
        "1d",
        participation_fingerprint,
        Some(methodology_version.into()),
    )
    .map_err(|error| {
        LabError::Internal(format!("factor {field} stable version failed: {error:?}"))
    })?;
    Ok(VersionedPanelInput {
        core: panel.core().clone(),
        version,
    })
}

fn range_evidence(
    result: &alfars_executor::legacy::serial_matrix::SerialFactorResult,
    factor_range: &FactorDateRange,
) -> Result<RangeEvidence, LabError> {
    let factor_start = result
        .dates
        .iter()
        .position(|date| *date == factor_range.start)
        .ok_or_else(|| LabError::Internal("factor evaluation range start is off-axis".into()))?;
    let factor_end = result
        .dates
        .iter()
        .position(|date| *date == factor_range.end)
        .ok_or_else(|| LabError::Internal("factor evaluation range end is off-axis".into()))?;
    let first_series_index = factor_start;
    let last_series_index = factor_end;
    if factor_start > factor_end
        || first_series_index > last_series_index
        || last_series_index >= result.dates.len()
    {
        return Err(LabError::Internal(
            "factor range has no valid same-date economic image".into(),
        ));
    }
    let economic_range = EconomicResultRange {
        start: result.dates[first_series_index],
        end: result.dates[last_series_index],
    };
    let date_range = DateRange::new(
        Date::from_days(economic_range.start.days() as u32),
        Date::from_days(economic_range.end.days() as u32),
    )
    .ok_or_else(|| LabError::Internal("economic evaluation range invalid".into()))?;
    let economic = summarize_additive_range(result, date_range)
        .map_err(|error| LabError::Internal(format!("economic range summary failed: {error:?}")))?;
    Ok(RangeEvidence {
        factor_range: factor_range.clone(),
        economic_range,
        first_series_index,
        last_series_index,
        economic,
    })
}

fn run_factor_backtest(
    inputs: &[String],
    dep_artifacts: &[String],
    registry: &FactorRegistry,
    data_env: Option<&mut LabDataEnv>,
    research_ctx: ResearchCtx,
) -> Result<String, LabError> {
    let record =
        assemble_factor_backtest_record(inputs, dep_artifacts, registry, data_env, research_ctx)?;
    let artifact = record.encode().map_err(|error| {
        LabError::Internal(format!("factor backtest record invalid: {error:?}"))
    })?;
    drop(record);
    FactorBacktestRecord::decode(&artifact).map_err(|error| {
        LabError::Internal(format!("factor backtest self-decode failed: {error:?}"))
    })?;
    Ok(format!("factorbacktest:{artifact}"))
}

pub(super) fn assemble_factor_backtest_record(
    inputs: &[String],
    dep_artifacts: &[String],
    registry: &FactorRegistry,
    data_env: Option<&mut LabDataEnv>,
    research_ctx: ResearchCtx,
) -> Result<FactorBacktestRecord, LabError> {
    if inputs.len() != 1 {
        return Err(LabError::Internal(
            "FactorBacktestRun requires exactly one factor-backtest-spec.v1 input".into(),
        ));
    }
    let spec: FactorBacktestSpec = serde_json::from_str(&inputs[0])
        .map_err(|error| LabError::Internal(format!("factor-backtest-spec.v1 invalid: {error}")))?;
    let caliber = spec
        .validate()
        .map_err(|error| LabError::Internal(format!("factor backtest spec invalid: {error:?}")))?;
    let factor_artifacts = dep_artifacts
        .iter()
        .filter_map(|artifact| artifact.strip_prefix("factorvalue:"))
        .collect::<Vec<_>>();
    if factor_artifacts.len() != 1 {
        return Err(LabError::Internal(format!(
            "FactorBacktestRun requires exactly one FactorRun dependency, found {}",
            factor_artifacts.len()
        )));
    }
    let env = data_env.ok_or_else(|| {
        LabError::Internal("FactorBacktestRun requires a config-assembled data environment".into())
    })?;
    let factor = FactorValueRecord::decode(factor_artifacts[0], Some(&env.env.registry))
        .map_err(|error| LabError::Internal(format!("FactorRun artifact invalid: {error:?}")))?;
    let canonical_id = factor.id().to_string();
    if canonical_id != spec.expected_factor_id
        || canonical_id.parse::<u64>().ok() != Some(factor.id())
        || factor.market() != spec.expected_market
    {
        return Err(LabError::Internal(
            "factor-backtest config does not match FactorRun identity/market".into(),
        ));
    }
    let factor_id = registry
        .resolve_u64(factor.id())
        .ok_or_else(|| LabError::Internal("FactorBacktestRun factor id is not reserved".into()))?;
    let contract = registry
        .get(&factor_id)
        .ok_or_else(|| LabError::Internal("FactorBacktestRun contract missing".into()))?;
    let recorded_universe = registry
        .stable_input_for_local(&factor_id)
        .and_then(|input| {
            input
                .release
                .universe
                .named_pit()
                .map(|(resolved_base, _)| resolved_base.to_string())
        })
        .unwrap_or_else(|| env.universe.clone().unwrap_or_else(|| "all".into()));
    let factor_key = contract.expression.key().0;
    if factor_key != spec.expected_base_factor_key {
        return Err(LabError::Internal(
            "factor-backtest config base FactorKey mismatch".into(),
        ));
    }
    let direction = match factor.direction() {
        "long" => FactorDirection::Long,
        "reverse" => FactorDirection::Reverse,
        other => {
            return Err(LabError::Internal(format!(
                "unsupported FactorRun direction {other:?}"
            )));
        }
    };
    if direction != spec.expected_direction {
        return Err(LabError::Internal(
            "factor-backtest direction does not match FactorRun".into(),
        ));
    }
    let factor_core = factor
        .panel_wire()
        .clone()
        .try_into_core()
        .map_err(|error| LabError::Internal(format!("FactorRun panel invalid: {error:?}")))?;
    // The Data stage that produced this FactorRun must be inside the same
    // cap as the executor. On the diagnostic path the Pool retained the
    // whole stock_daily window (whole market) while the plan charged only
    // D*N matrices; charge the actual retained Pool/Archive and the recorded
    // bounded materialization peak as retained input, then add the fixed
    // stock_basic PIT listing bound to the daily tradable-state stage. D1
    // only: a Q1 panel has no daily state and keeps its pre-fix accounting.
    let daily = factor.stable_input_version().frequency_code == "1d";
    let data_peak_bytes = if daily {
        env.pool
            .retained_data_bytes()
            .max(env.data_materialization_peak_bytes.unwrap_or(0))
    } else {
        0
    };
    if data_peak_bytes > 0 && data_peak_bytes >= spec.max_task_allocation_bytes {
        return Err(LabError::ResourceLimit {
            detail: format!(
                "Data/Pool materialization retains/peaks at {data_peak_bytes} bytes, max_task_allocation_bytes is {}",
                spec.max_task_allocation_bytes
            ),
        });
    }
    let retained_input_bytes = env
        .onboarding_inputs
        .as_ref()
        .map_or(0, |inputs| inputs.retained_allocation_bytes)
        .checked_add(data_peak_bytes)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "retained Data allocation overflow".into(),
        })?;
    let mut plan = factor_allocation_plan_with_code_history(
        factor.dates().len(),
        factor.instruments().len(),
        retained_input_bytes,
        spec.max_task_allocation_bytes,
        spec.share_exchange.as_ref(),
        factor.stable_input_version().security_code_history.as_ref(),
    )?;
    if daily {
        let listing_bytes = env
            .env
            .daily_state_listing_allocation(factor.stable_input_version())
            .map_err(|error| {
                LabError::Internal(format!(
                    "daily tradable-state listing allocation failed: {error:?}"
                ))
            })?;
        add_daily_state_listing_bytes(&mut plan, listing_bytes)?;
    }
    let budget = |stage: FactorAllocationStage| {
        plan.allocations
            .iter()
            .find(|allocation| allocation.stage == stage)
            .map(|allocation| allocation.allocation_budget_bytes)
            .expect("all nine stages constructed")
    };
    let labels = factor_qcut_labels_from_panel(
        &factor_core,
        factor.stable_input_version().clone(),
        factor.deterministic_fingerprint().into(),
        factor.version_seq(),
        factor.stable_input_version().fingerprint.clone(),
        direction,
        spec.bins,
        budget(FactorAllocationStage::QcutLabels),
    )
    .map_err(|error| factor_resource_error("factor qcut failed", error))?;
    let signed = signed_top_bottom_weights(
        &labels,
        budget(FactorAllocationStage::SignedTopBottomWeights),
    )
    .map_err(|error| factor_resource_error("signed weights failed", error))?;
    let weight_execution = assemble_factor_weight_execution(&factor, &labels, &signed)
        .map_err(|error| LabError::Internal(format!("weight lag assembly failed: {error:?}")))?;
    let calendar = env.env.bound_calendar().map_err(|error| {
        LabError::Internal(format!("FactorBacktestRun calendar missing: {error:?}"))
    })?;
    let adjusted = || PanelPriceBasis::BackwardAdjusted {
        anchor: alfars_data::AdjustmentAnchor::FirstValid,
    };
    let close = factor_market_role(
        env,
        &calendar,
        research_ctx,
        factor.dates(),
        factor.instruments(),
        "close",
        adjusted(),
        factor.mask_fingerprint(),
        "canonical-adjusted-close.v1",
        budget(FactorAllocationStage::ClosePanel),
    )?;
    let execution_price = factor_market_role(
        env,
        &calendar,
        research_ctx,
        factor.dates(),
        factor.instruments(),
        "vwap",
        adjusted(),
        factor.mask_fingerprint(),
        "canonical-daily-vwap.v1",
        budget(FactorAllocationStage::ExecutionPanel),
    )?;
    let sizing_budget = budget(FactorAllocationStage::SizingPanel);
    let (sizing_channels, sizing_dates, sizing_instruments) = execution_price.core.shape();
    if sizing_channels != 1 {
        return Err(LabError::Internal(
            "canonical factor VWAP carrier must have exactly one channel".into(),
        ));
    }
    // Match factor-backtest-memory.v1's conservative Panel carrier budget.
    let sizing_bytes = sizing_dates
        .checked_mul(sizing_instruments)
        .and_then(|cells| cells.checked_mul(64))
        .and_then(|bytes| bytes.checked_add(sizing_dates.checked_mul(1024)?))
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "factor sizing clone size overflow".into(),
        })?;
    if sizing_bytes as u64 > sizing_budget {
        return Err(LabError::ResourceLimit {
            detail: format!(
                "factor sizing clone requires {sizing_bytes} bytes, allocation budget is {sizing_budget}"
            ),
        });
    }
    // CanonicalDailyVwap declares execution and sizing as the same
    // observation. Reusing the versioned carrier prevents a second data pull
    // from relabelling identical values with a successor source revision.
    let sizing_price = execution_price.clone();
    let raw_amount = factor_market_role(
        env,
        &calendar,
        research_ctx,
        factor.dates(),
        factor.instruments(),
        "amount",
        PanelPriceBasis::Raw,
        factor.mask_fingerprint(),
        "raw-canonical-amount.v1",
        budget(FactorAllocationStage::RawAmountPanel),
    )?;
    let raw_open = factor_market_role(
        env,
        &calendar,
        research_ctx,
        factor.dates(),
        factor.instruments(),
        "open",
        PanelPriceBasis::Raw,
        factor.mask_fingerprint(),
        "raw-open-state-benchmark.v1",
        budget(FactorAllocationStage::DailyTradableState),
    )?;
    let factor_missing = factor_core.channel_missing(0).map_err(|error| {
        LabError::Internal(format!("FactorRun missing plane unavailable: {error:?}"))
    })?;
    let participation = factor_missing
        .iter()
        .map(|reason| {
            if matches!(reason, Some(MissingReason::NotInUniverse)) {
                ParticipationState::OutsideParticipation
            } else {
                ParticipationState::InUniverse
            }
        })
        .collect::<Vec<_>>();
    let state = env
        .env
        .daily_tradable_state(
            &raw_open,
            &participation,
            StateBenchmark::Open,
            budget(FactorAllocationStage::DailyTradableState),
        )
        .map_err(|error| data_resource_error("daily tradable-state failed", error))?;
    let annualization = calendar
        .annualization_wire(&Frequency::D1)
        .map_err(|error| LabError::Internal(format!("annualization failed: {error:?}")))?;
    let market = SerialMarketInputs {
        close,
        execution_price,
        sizing_price,
        raw_amount,
    };
    let scales = if let Some(source) = &spec.share_exchange {
        if research_share_exchange_query(research_ctx)?.0 != source.run_cutoff() {
            return Err(LabError::Internal(
                "share-exchange cutoff differs from research context".into(),
            ));
        }
        let raw_budget = budget(FactorAllocationStage::ClosePanel);
        let raw_close = factor_market_role(
            env,
            &calendar,
            research_ctx,
            factor.dates(),
            factor.instruments(),
            "close",
            PanelPriceBasis::Raw,
            factor.mask_fingerprint(),
            "raw-share-scale-close.v1",
            raw_budget,
        )?;
        let raw_execution = factor_market_role(
            env,
            &calendar,
            research_ctx,
            factor.dates(),
            factor.instruments(),
            "vwap",
            PanelPriceBasis::Raw,
            factor.mask_fingerprint(),
            "raw-share-scale-vwap.v1",
            raw_budget,
        )?;
        let scale_budget = budget(FactorAllocationStage::ShareExchangeInputs)
            .checked_sub(
                raw_budget
                    .checked_mul(2)
                    .ok_or_else(|| LabError::ResourceLimit {
                        detail: "raw scale allocation overflow".into(),
                    })?,
            )
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "raw scale allocation exhausted".into(),
            })?;
        Some(
            env.env
                .daily_share_scale(
                    &raw_close,
                    &raw_execution,
                    &market.close,
                    &market.execution_price,
                    usize::try_from(scale_budget).map_err(|_| LabError::ResourceLimit {
                        detail: "scale grant overflow".into(),
                    })?,
                )
                .map_err(|e| data_resource_error("share-scale construction failed", e))?,
        )
    } else {
        None
    };
    let signed_view = to_executor_weight_view(&signed)?;
    let qcut_label_ref = to_executor_qcut_label_id(&labels.as_id());
    let qcut_provenance = to_executor_qcut_provenance(&labels, &qcut_label_ref)?;
    let result = if let (Some(source), Some(scales)) = (&spec.share_exchange, &scales) {
        alfars_executor::legacy::serial_matrix::run_serial_matrix_share_exchange(
            &market,
            &signed_view,
            &weight_execution,
            &qcut_provenance,
            &state,
            &annualization,
            &spec.order_execution_model,
            &spec.trading_constraints,
            &spec.schedule,
            spec.cost_profile,
            &spec.exposure,
            spec.capacity_booksize,
            spec.participation_cap,
            budget(FactorAllocationStage::SerialMatrix),
            source,
            scales,
        )
    } else {
        run_strict_serial_matrix(
            &market,
            &signed_view,
            &weight_execution,
            &qcut_provenance,
            &state,
            &annualization,
            &spec.order_execution_model,
            &spec.trading_constraints,
            &spec.schedule,
            spec.cost_profile,
            &spec.exposure,
            spec.capacity_booksize,
            spec.participation_cap,
            budget(FactorAllocationStage::SerialMatrix),
        )
    }
    .map_err(|error| executor_resource_error("strict serial T2 failed", error))?;
    let folds = spec
        .evaluation_plan
        .folds
        .iter()
        .map(|fold| {
            Ok(ChronologicalFoldRecord {
                train: range_evidence(&result, &fold.train)?,
                validation: range_evidence(&result, &fold.validation)?,
            })
        })
        .collect::<Result<Vec<_>, LabError>>()?;
    let final_holdout = range_evidence(&result, &spec.evaluation_plan.final_holdout)?;
    // Range evidence above is the exact same-row date image. Reuse the owner
    // predicate so expanding training has identical construction/reopen rules.
    let within_run_non_overlap = spec.evaluation_plan.is_ordered();
    if !within_run_non_overlap {
        return Err(LabError::Internal(
            "chronological evaluation ranges overlap after label realization".into(),
        ));
    }
    let evaluation = ChronologicalEvaluationRecord {
        folds,
        final_holdout,
        within_run_non_overlap,
        cross_run_reuse: CrossRunReuseRecord::NotEvaluatedWarehouseLedger,
    };
    let cutoff_fingerprint = alfars_mine::source::simple_hash(&format!(
        "{:?}|{}",
        research_ctx.cutoff(),
        research_ctx.generation()
    ))
    .to_string();
    let test_declaration_fingerprint = spec.test_declaration_fingerprint().map_err(|error| {
        LabError::Internal(format!("factor backtest config invalid: {error:?}"))
    })?;
    let mut record = FactorBacktestRecord {
        format_version: spec
            .share_exchange
            .as_ref()
            .map_or(1, |s| if s.schema_version() == 2 { 3 } else { 2 }),
        semantics_version: result.semantics_version.clone(),
        factor_id: canonical_id,
        factor_key,
        factor_instance: factor.deterministic_fingerprint().into(),
        stable_release_id: factor.stable_release_id().map(str::to_string),
        stable_evaluation_id: factor.stable_evaluation_id().map(str::to_string),
        expression: factor.expression().into(),
        direction,
        market: factor.market().into(),
        universe: recorded_universe,
        dates: factor.dates().to_vec(),
        instruments: factor.instruments().to_vec(),
        factor_version_seq: factor.version_seq(),
        factor_input_version: factor.stable_input_version().clone(),
        mask_fingerprint: factor.mask_fingerprint(),
        cutoff_fingerprint,
        generation: research_ctx.generation() as u64,
        code_git_hash: alfars_core::provenance::git_hash().into(),
        config: spec,
        test_declaration_fingerprint,
        return_caliber: caliber,
        qcut_labels: labels,
        long_short_weights: signed,
        weight_execution,
        state,
        result,
        evaluation,
        resource_plan: plan,
        deterministic_fingerprint: String::new(),
    };
    record.deterministic_fingerprint = record.computed_fingerprint().map_err(|error| {
        LabError::Internal(format!("factor backtest record invalid: {error:?}"))
    })?;
    Ok(record)
}

#[allow(clippy::too_many_arguments)] // dispatch context = the task-execution environment (kind/id/inputs + audit/registry/clock/tags/data-env)
pub fn run_node(
    kind: &TaskKind,
    graph_id: &TaskId,
    node_id: &TaskId,
    graph_submitted_at: u64,
    inputs: &[String],
    dep_artifacts: &[String],
    audit: &mut AuditEngine,
    registry: &mut FactorRegistry,
    clock: &dyn Clock,
    research_ctx: Option<ResearchCtx>,
    tags: &mut FactorTagStore,
    data_env: Option<&mut LabDataEnv>,
    persistence: &alfars_persistence::PersistenceStore,
) -> Result<TaskOutcome, LabError> {
    match kind {
        TaskKind::DiagRun => {
            // cr-068: the DiagRun envelope is [<factor_id>]; the measurement
            // inputs resolve from `dep_artifacts` (the dependency chain's
            // FactorRun + optional MatrixScreenRun artifacts).
            let artifact = run_diag(
                inputs,
                dep_artifacts,
                registry,
                clock,
                data_env,
                research_ctx,
            )?;
            Ok(TaskOutcome {
                artifacts: vec![artifact],
                audit_ids: vec![],
            })
        }
        TaskKind::FactorReserve => {
            let artifact = run_factor_register(inputs, registry, tags)?;
            Ok(TaskOutcome {
                artifacts: vec![artifact],
                audit_ids: vec![],
            })
        }
        TaskKind::FactorBatchRun => Err(LabError::Internal(
            "FactorBatchRun requires the AlfarsLab warehouse owner path".into(),
        )),
        TaskKind::PortfolioRun => Err(LabError::Internal(
            "PortfolioRun requires the AlfarsLab Portfolio owner path".into(),
        )),
        TaskKind::StratRun => {
            let artifact = run_strat(inputs, registry)?;
            Ok(TaskOutcome {
                artifacts: vec![artifact],
                audit_ids: vec![],
            })
        }
        TaskKind::BookRun => {
            // cr-042: Portfolio assembly belongs to BookRun (mode = "portfolio").
            let artifact = if inputs.first().map(|s| s == "portfolio").unwrap_or(false) {
                run_portfolio(&inputs[1..])?
            } else {
                run_book(inputs)?
            };
            Ok(TaskOutcome {
                artifacts: vec![artifact],
                audit_ids: vec![],
            })
        }
        TaskKind::FactorRun => {
            let research_ctx = research_ctx.ok_or_else(|| {
                LabError::Internal("FactorRun requires AlfarsLab.set_cutoff()".into())
            })?;
            let artifact =
                run_factor_run(inputs, registry, data_env, audit, graph_id, research_ctx)?;
            Ok(TaskOutcome {
                artifacts: vec![artifact],
                audit_ids: vec![],
            })
        }
        // cr-057beta §B: DataSync station (spec §3.1 "lab triggers, data
        // executes") — 4-tuple inputs, registry resolve + symbol-bound gate,
        // dependent-composite cascade stitch; no self-scheduling.
        TaskKind::DataSync => {
            let artifact = run_data_sync(inputs, data_env)?;
            Ok(TaskOutcome {
                artifacts: vec![artifact],
                audit_ids: vec![],
            })
        }
        TaskKind::BacktestRun => {
            let artifact = run_backtest(inputs)?;
            Ok(TaskOutcome {
                artifacts: vec![artifact],
                audit_ids: vec![],
            })
        }
        TaskKind::MatrixScreenRun => {
            let research_ctx = research_ctx.ok_or_else(|| {
                LabError::Internal("MatrixScreenRun requires AlfarsLab.set_cutoff()".into())
            })?;
            let artifact = run_matrix_screen(inputs, dep_artifacts, data_env, research_ctx)?;
            Ok(TaskOutcome {
                artifacts: vec![artifact],
                audit_ids: vec![],
            })
        }
        TaskKind::FactorBacktestRun => {
            let research_ctx = research_ctx.ok_or_else(|| {
                LabError::Internal("FactorBacktestRun requires AlfarsLab.set_cutoff()".into())
            })?;
            let artifact =
                run_factor_backtest(inputs, dep_artifacts, registry, data_env, research_ctx)?;
            Ok(TaskOutcome {
                artifacts: vec![artifact],
                audit_ids: vec![],
            })
        }
        TaskKind::ReconcileRun => {
            let artifact = run_reconcile(inputs)?;
            Ok(TaskOutcome {
                artifacts: vec![artifact],
                audit_ids: vec![],
            })
        }
        // cr-044 (F-2 lifted): the real fitness panel is in place (mine I-22,
        // lane5_mine_real_panel_fitness); the remaining MineRun assembly
        // (source/persistence injection) belongs to DEBT-047 and fails explicitly instead of silently.
        TaskKind::MineRun => {
            let research_ctx = research_ctx.ok_or_else(|| {
                LabError::Internal("MineRun requires AlfarsLab.set_cutoff()".into())
            })?;
            let artifacts = run_mine(
                graph_id,
                node_id,
                graph_submitted_at,
                inputs,
                data_env,
                persistence,
                research_ctx,
            )?;
            Ok(TaskOutcome {
                artifacts,
                audit_ids: vec![],
            })
        }
        TaskKind::ReportRun => {
            if inputs.len() < 2 {
                return Err(LabError::Internal(
                    "ReportRun inputs must be [<start YYYY-MM-DD>, <end YYYY-MM-DD>]".into(),
                ));
            }
            let start = parse_date(&inputs[0])?;
            let end = parse_date(&inputs[1])?;
            let range = DateRange::new(start, end)
                .ok_or_else(|| LabError::Internal("report range start > end".into()))?;
            let _report = audit.query(&alfars_audit::AuditQuery {
                period: Some(range),
                ..alfars_audit::AuditQuery::default()
            });
            Ok(TaskOutcome {
                artifacts: vec![format!("audit-report:{}:{}", inputs[0], inputs[1])],
                audit_ids: vec![],
            })
        }
        _ => Err(LabError::DependencyFailed {
            task: format!("{kind:?}"),
            reason: "station entry not wired (B5/DEBT-047)".into(),
        }),
    }
}

pub fn parse_date(s: &str) -> Result<Date, LabError> {
    let mut it = s.split('-');
    let year = it
        .next()
        .and_then(|v| v.parse::<i32>().ok())
        .ok_or_else(|| LabError::Internal(format!("invalid date '{s}'")))?;
    let month = it
        .next()
        .and_then(|v| v.parse::<u8>().ok())
        .ok_or_else(|| LabError::Internal(format!("invalid date '{s}'")))?;
    let day = it
        .next()
        .and_then(|v| v.parse::<u8>().ok())
        .ok_or_else(|| LabError::Internal(format!("invalid date '{s}'")))?;
    Date::from_civil(year, month, day)
        .ok_or_else(|| LabError::Internal(format!("invalid date '{s}'")))
}

/// A-05: error-class classification driving the retry loop.
pub fn error_class(e: &LabError) -> ErrorClass {
    match e {
        LabError::RecoveryRequired { .. } => ErrorClass::Escalate,
        _ => ErrorClass::NonRetryable,
    }
}

#[cfg(test)]
mod tests {
    fn sy() -> InstrumentId {
        alfars_data::storage::sources::stable_instrument_id("600731.SH")
    }

    use super::*;
    use crate::records::{FactorBacktestEngine, FactorResearchPriceCoordinate};
    use alfars_contracts::alpha::signal::{MappingShape, SignConvention, SignalMapping};
    use alfars_core::ids::StorageHandle;
    use alfars_core::time::FrozenClock;
    use alfars_executor::legacy::serial_matrix::FactorLag;
    use alfars_expr::legacy::registry::{DependencyGraph, FactorRegistry};
    use alfars_mine::MineScoreEvidence;
    use alfars_strat::legacy::factor_warehouse::{BuiltinMethod, SynthesisMethod};
    use serde_json::json;
    use sha2::Digest;

    #[test]
    fn portfolio_base64url_rfc4648_no_padding_exact() {
        // RFC 4648 §10 vectors, translated from base64 to the URL-safe,
        // unpadded alphabet required by the Portfolio TaskSpec transport.
        for (plain, encoded) in [
            (b"".as_slice(), ""),
            (b"f".as_slice(), "Zg"),
            (b"fo".as_slice(), "Zm8"),
            (b"foo".as_slice(), "Zm9v"),
            (b"foob".as_slice(), "Zm9vYg"),
            (b"fooba".as_slice(), "Zm9vYmE"),
            (b"foobar".as_slice(), "Zm9vYmFy"),
            (&[0xfb, 0xff], "-_8"),
        ] {
            assert_eq!(encode_base64url_no_pad(plain).unwrap(), encoded);
            if !plain.is_empty() {
                assert_eq!(
                    decode_base64url_no_pad(encoded, plain.len()).unwrap(),
                    plain
                );
            }
        }
        assert!(decode_base64url_no_pad("Zg==", 1).is_err());
        assert!(decode_base64url_no_pad("Zh", 1).is_err());
        assert!(decode_base64url_no_pad("Zm9", 2).is_err());
        assert!(decode_base64url_no_pad("Zg", 0).is_err());
    }

    fn portfolio_transport_request(seed: u8) -> alfars_portfolio::legacy::t4::PortfolioRunRequest {
        use alfars_executor::legacy::matching::{
            AuctionDecl, BarPathDecl, BlockBasketDecl, CrossBookDecl, DeadlinePolicy,
            LimitMoveDecl, LocalTimeOfDay, MatchMode, MatchingDecl, ParticipationDecl,
            QueueingDecl, ReopeningDecl, SessionDecl, TriggerSemanticsDecl, ZeroSharePolicy,
        };
        use alfars_executor::legacy::serial_matrix::{
            ExecutionBenchmark, OrderExecutionModel, SizingPolicy,
        };
        use alfars_portfolio::legacy::t4::{
            PortfolioAllocationDecl, PortfolioBookReconstructionDecl, PortfolioCostDecl,
            PortfolioMarkPolicy, PortfolioMarketDataDecl, PortfolioReconstructionSegmentDecl,
            PortfolioRunLimits, PortfolioRunRequest, PortfolioSizingSourceDecl,
            PortfolioSleeveInput, PortfolioT4Decl,
        };

        let start = Date::from_civil(2025, 12, 30).expect("start date");
        let end = Date::from_civil(2025, 12, 31).expect("end date");
        let window = DateRange::new(start, end).expect("ordered Portfolio window");
        let opt_run =
            alfars_contracts::domain_ids::opt::OptRunId::parse(&format!("{seed:02x}").repeat(32))
                .expect("valid OptRun id");
        let sleeves = vec![
            PortfolioSleeveInput::new(format!("alpha-{seed}"), vec![opt_run])
                .expect("valid sleeve"),
        ];
        let matching = MatchingDecl {
            mode: MatchMode::TickLob,
            participation: ParticipationDecl::Clamp { max_ratio: 0.1 },
            limit_move: LimitMoveDecl::Enabled,
            auction_inclusion: AuctionDecl::Exclude,
            reopening_assumption: ReopeningDecl::ContinuousFromFirstTrade,
            zero_share_policy: ZeroSharePolicy::RoundToBoardLot,
            trigger_semantics: TriggerSemanticsDecl {
                trigger_separate_from_fill: true,
            },
            deadline_policy: DeadlinePolicy::Carry,
            queueing: QueueingDecl::Fifo,
            cross_book: CrossBookDecl::SelfCrossGuard,
            bar_path: BarPathDecl::BarClose,
            block_basket: BlockBasketDecl::Exclude,
            sessions: SessionDecl {
                market: "CN".into(),
                continuous: vec![
                    (
                        LocalTimeOfDay::from_hms(9, 30, 0),
                        LocalTimeOfDay::from_hms(11, 30, 0),
                    ),
                    (
                        LocalTimeOfDay::from_hms(13, 0, 0),
                        LocalTimeOfDay::from_hms(15, 0, 0),
                    ),
                ],
            },
        };
        let data = PortfolioMarketDataDecl::new(
            "cn-daily".into(),
            "cn-tick".into(),
            "cn-rules".into(),
            vec![
                PortfolioReconstructionSegmentDecl::new(
                    window,
                    PortfolioBookReconstructionDecl::DepthSnapshot10,
                )
                .expect("valid reconstruction segment"),
            ],
        )
        .expect("valid market declaration");
        let execution = PortfolioT4Decl::historical_cn_v1(
            matching,
            OrderExecutionModel {
                benchmark: ExecutionBenchmark::CanonicalDailyVwap,
                sizing: SizingPolicy::FixedAtDecision,
            },
            PortfolioSizingSourceDecl::PreviousSessionCloseV1,
            PortfolioMarkPolicy::LastTradeOrObservedAuctionThenPreviousCloseV1,
            PortfolioCostDecl::new(0.0003, 5.0, 0.0, 0.0005)
                .expect("valid explicit cost declaration"),
            1_000_000.0,
        )
        .expect("valid T4 declaration");
        PortfolioRunRequest::new(
            sleeves,
            PortfolioAllocationDecl::Equal,
            window,
            Timestamp::from_micros((u64::from(end.days()) + 1) * 86_400_000_000 - 1),
            data,
            execution,
            PortfolioRunLimits {
                max_sleeves: 4,
                max_input_books: 16,
                max_rebalance_dates: 16,
                max_assets: 16,
                max_target_cells: 256,
                max_reconstruction_segments: 4,
                max_market_events: 10_000,
                max_event_chunks: 100,
                max_events_per_chunk: 100,
                max_book_levels: 100,
                max_reconciliation_snapshots: 100,
                max_mark_sessions: 16,
                max_mark_cells: 256,
                max_release_schedule_cells: 160_000,
                max_orders: 10_000,
                max_fills: 10_000,
                max_dependency_edges: 1_000,
                max_artifact_bytes: 1_000_000,
                max_task_allocation_bytes: 16_000_000,
            },
        )
        .expect("valid public Portfolio request")
    }

    #[test]
    fn portfolio_t4_public_rust_python_task_envelope_exact() {
        let first = portfolio_transport_request(1);
        let second = portfolio_transport_request(2);
        let first_fingerprint = first
            .deterministic_fingerprint()
            .expect("first request fingerprint");
        let second_fingerprint = second
            .deterministic_fingerprint()
            .expect("second request fingerprint");
        assert_ne!(first_fingerprint, second_fingerprint);

        let first_envelope = encode_portfolio_request_envelope(&first).expect("encode request");
        assert!(first_envelope.starts_with(PORTFOLIO_REQUEST_ENVELOPE_PREFIX));
        assert!(!first_envelope.contains('{'));
        let decoded = decode_portfolio_request_envelope(&first_envelope).expect("decode request");
        assert_eq!(
            decoded
                .deterministic_fingerprint()
                .expect("decoded request fingerprint"),
            first_fingerprint
        );
        assert_eq!(
            encode_portfolio_request_envelope(&decoded).expect("re-encode request"),
            first_envelope
        );
        let spec = TaskSpec {
            id: TaskId::new(format!("portfolio-{first_fingerprint}")),
            kind: TaskKind::PortfolioRun,
            inputs: vec![first_envelope.clone()],
            outputs: vec![format!("portfolio-result:{first_fingerprint}")],
            retry: no_retry(),
            depends_on: Vec::new(),
        };
        assert_eq!(
            portfolio_request_from_task(&spec)
                .expect("typed task request")
                .deterministic_fingerprint()
                .expect("typed request fingerprint"),
            first_fingerprint
        );

        let mut wrong_id = spec.clone();
        wrong_id.id = TaskId::new("portfolio-fixed-id");
        assert!(matches!(
            portfolio_request_from_task(&wrong_id),
            Err(LabError::IdempotencyConflict { .. })
        ));
        let mut wrong_output = spec.clone();
        wrong_output.outputs = vec!["portfolio-result:fixed".into()];
        assert!(matches!(
            portfolio_request_from_task(&wrong_output),
            Err(LabError::IdempotencyConflict { .. })
        ));
        let mut malformed = spec;
        malformed.inputs = vec!["{\"request\":\"raw-json\"}".into()];
        assert!(matches!(
            portfolio_request_from_task(&malformed),
            Err(LabError::Portfolio(
                alfars_portfolio::legacy::t4::T4PortfolioError::UnsupportedFormat { .. }
            ))
        ));

        let pyi = include_str!("../../../alfars/__init__.pyi");
        let python = include_str!("../../../tests/test_lib_surface.py");
        for token in [
            "class PortfolioConfig:",
            "class PortfolioOrder:",
            "class PortfolioFill:",
            "class PortfolioDailySnapshot:",
            "def to_spec(self) -> TaskSpec:",
        ] {
            assert!(pyi.contains(token), "missing Python type token {token}");
        }
        assert!(python.contains("lib_portfolio_persistable"));
        assert!(python.contains("PortfolioConfig"));
    }

    fn evidence_json() -> String {
        serde_json::to_string(&FactorEvidenceJson {
            definition_doc: "doc".into(),
            inspection_report: "report".into(),
            code_id: "code".into(),
            dependency_data: vec![1],
            version: "v1".into(),
            author: "tester".into(),
        })
        .expect("evidence json")
    }

    fn no_retry() -> RetryPolicy {
        RetryPolicy {
            error_class: ErrorClass::NonRetryable,
            max_attempts: 1,
            backoff: Duration::from_micros(0),
        }
    }

    fn test_research_ctx(clock: &dyn Clock) -> ResearchCtx {
        ResearchCtx::new(ResearchCutoff::Instant(clock.now()), 0)
    }

    #[test]
    fn mine_gp_real_lake_seeded_owner_restart() {
        let anchor = "mine_gp_real_lake_seeded_owner_restart";
        let fixture = alfars_data::testkit::tushare_daily_two_symbols_window(
            anchor,
            Date::from_civil(2024, 6, 12).expect("valid Mine train start"),
            Date::from_civil(2024, 6, 19).expect("valid Mine validation end"),
            None,
        );
        let alfars_data::testkit::TushareDailyFixture {
            env: assembled,
            source,
            table,
            factor_table: _,
            symbols,
            window,
            calendar: _,
            as_of,
        } = fixture;
        let mut env = LabDataEnv::new(assembled);
        env.env
            .feed
            .sync(
                &env.pool,
                &source,
                &table.1,
                SyncMode::FullBaseline,
                Some(window),
            )
            .unwrap_or_else(|error| panic!("{anchor}: real market sync failed: {error:?}"));
        let universe = symbols
            .iter()
            .map(|symbol| alfars_data::storage::sources::stable_instrument_id(symbol).as_u64())
            .collect::<Vec<_>>();
        let request =
            retained_real_gp_mine_request(universe).expect("retained authentic Mine request owner");
        let exact_cap = request.max_task_allocation_bytes;
        let request_fingerprint = request
            .deterministic_fingerprint()
            .expect("Mine request identity");
        let request_bytes = request.encode_canonical().expect("canonical Mine request");
        let inputs = vec![String::from_utf8(request_bytes).expect("Mine request UTF-8")];
        let graph_id = TaskId::new(format!("{anchor}-graph"));
        let node_id = TaskId::new(format!("mine-{request_fingerprint}"));
        let submitted_at = as_of.micros().checked_add(1).expect("successor instant");
        let clock = FrozenClock::new(Timestamp::from_micros(submitted_at));
        let persistence = alfars_persistence::PersistenceStore::new(
            StorageHandle::new(1),
            format!("{anchor}-schema"),
        );
        let mut below_cap = request.clone();
        below_cap.max_task_allocation_bytes = exact_cap - 1;
        let below_fingerprint = below_cap.deterministic_fingerprint().unwrap();
        let below_node = TaskId::new(format!("mine-{below_fingerprint}"));
        let below_input = String::from_utf8(below_cap.encode_canonical().unwrap()).unwrap();
        assert!(matches!(
            run_mine(
                &TaskId::new(format!("{anchor}-below-cap-graph")),
                &below_node,
                submitted_at,
                &[below_input],
                Some(&mut env),
                &persistence,
                test_research_ctx(&clock),
            ),
            Err(LabError::ResourceLimit { .. })
        ));
        let first = run_mine(
            &graph_id,
            &node_id,
            submitted_at,
            &inputs,
            Some(&mut env),
            &persistence,
            test_research_ctx(&clock),
        )
        .unwrap_or_else(|error| panic!("{anchor}: first MineRun failed: {error:?}"));
        assert_eq!(first.len(), 3);
        let record = MineRunRecord::decode_canonical(
            first[0]
                .strip_prefix("mine:")
                .expect("Mine result owner")
                .as_bytes(),
        )
        .expect("Mine result owner-decodes");
        assert_eq!(record.request, request);
        assert!(record.budget_used <= request.budget);
        assert!(record.candidates.iter().all(|row| row.direction.is_none()));
        assert!(
            record
                .recommendations
                .iter()
                .all(|(_, signed_score)| signed_score.is_finite())
        );
        assert_eq!(record.source_completion, None);
        assert_eq!(record.source_artifact, None);
        let reconstructed = replay_mine_artifacts(&first, &node_id, &env.env.registry)
            .expect("Mine result recomputes from phase owners");
        assert_eq!(reconstructed, record);
        if !record.candidates.is_empty() {
            let mut tampered = record.clone();
            tampered.candidates[0].direction =
                Some(alfars_contracts::domain_ids::expr::FactorDirection::Long);
            tampered.deterministic_fingerprint = tampered.recompute_fingerprint().unwrap();
            assert!(
                tampered.validate().is_err(),
                "nested direction tamper must reject"
            );

            let mut resealed = record.clone();
            if let MineScoreEvidence::Measured {
                signed_mean_rank_ic,
                ..
            } = &mut resealed.candidates[0].train
            {
                *signed_mean_rank_ic += 0.000_001;
            } else {
                resealed.candidates[0].generation += 1;
            }
            resealed = resealed.seal().expect("resealed outer Mine owner");
            let mut foreign_outer = first.clone();
            foreign_outer[0] = format!(
                "mine:{}",
                String::from_utf8(resealed.encode_canonical().unwrap()).unwrap()
            );
            assert!(
                replay_mine_artifacts(&foreign_outer, &node_id, &env.env.registry).is_err(),
                "resealed financial-result tamper must reject against phase recomputation"
            );
        }

        let mut train_owner = MinePhaseInputRecord::decode_canonical(
            first[1]
                .strip_prefix("mine-input:train:")
                .unwrap()
                .as_bytes(),
        )
        .unwrap();
        let cell = train_owner
            .candidate_panel
            .values
            .iter()
            .position(|value| value.is_some_and(f64::is_finite))
            .expect("Mine train panel has a finite cell");
        *train_owner.candidate_panel.values[cell]
            .as_mut()
            .expect("finite Mine cell remains present") += 0.000_001;
        train_owner = train_owner.seal().expect("resealed phase owner");
        let mut foreign_phase = first.clone();
        foreign_phase[1] = format!(
            "mine-input:train:{}",
            String::from_utf8(train_owner.encode_canonical().unwrap()).unwrap()
        );
        assert!(
            replay_mine_artifacts(&foreign_phase, &node_id, &env.env.registry).is_err(),
            "resealed phase-cell tamper must reject"
        );

        let replay = run_mine(
            &graph_id,
            &node_id,
            submitted_at,
            &inputs,
            Some(&mut env),
            &persistence,
            test_research_ctx(&clock),
        )
        .unwrap_or_else(|error| panic!("{anchor}: checkpoint replay failed: {error:?}"));
        assert_eq!(replay, first, "same graph execution must replay bitwise");
    }

    fn assert_lab_mine_gp_and_external_share_candidate_evaluation_and_replay() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct OneResponseWire {
            calls: AtomicUsize,
            body: Vec<u8>,
        }

        impl alfars_mine::llm::ExternalWire for OneResponseWire {
            fn send_once(
                &self,
                _declaration: &alfars_mine::MineExternalModelDecl,
                request_body: &[u8],
                _secret: &alfars_mine::llm::Secret,
            ) -> Result<Vec<u8>, alfars_mine::llm::ExternalRuntimeError> {
                assert!(serde_json::from_slice::<serde_json::Value>(request_body).is_ok());
                self.calls.fetch_add(1, Ordering::SeqCst);
                Ok(self.body.clone())
            }
        }

        let anchor = "lab_mine_gp_and_external_share_candidate_evaluation_and_replay";
        let fixture = alfars_data::testkit::tushare_daily_two_symbols_window(
            anchor,
            Date::from_civil(2024, 6, 12).unwrap(),
            Date::from_civil(2024, 6, 19).unwrap(),
            None,
        );
        let alfars_data::testkit::TushareDailyFixture {
            env: assembled,
            source,
            table,
            factor_table: _,
            symbols,
            window,
            calendar: _,
            as_of,
        } = fixture;
        let mut env = LabDataEnv::new(assembled);
        env.env
            .feed
            .sync(
                &env.pool,
                &source,
                &table.1,
                SyncMode::FullBaseline,
                Some(window),
            )
            .unwrap();
        let mut universe = symbols
            .iter()
            .map(|symbol| alfars_data::storage::sources::stable_instrument_id(symbol).as_u64())
            .collect::<Vec<_>>();
        universe.sort_unstable();
        let credential = tempfile::NamedTempFile::new().expect("secure temporary credential");
        std::fs::write(credential.path(), b"offline-test-key\n").expect("write test credential");
        let declaration = alfars_mine::MineExternalModelDecl {
            provider: "deepseek".into(),
            model: "deepseek-v4-flash".into(),
            request_template: "Generate diverse daily equity factor expressions as JSON.".into(),
            max_candidates: 4,
            timeout_micros: 60_000_000,
            temperature: 0.0,
            max_tokens: 2048,
            max_response_bytes: 1 << 20,
            endpoint: "https://api.deepseek.com/chat/completions".into(),
            api_key_file: credential.path().to_string_lossy().into_owned(),
        };
        let request = MineRunRequest {
            objective: "rank_ic".into(),
            universe,
            operators: vec!["add".into(), "sub".into(), "mul".into()],
            fields: vec!["close".into(), "prev_close".into(), "volume".into()],
            train: DateRange::new(
                Date::from_civil(2024, 6, 12).unwrap(),
                Date::from_civil(2024, 6, 14).unwrap(),
            )
            .unwrap(),
            validation: DateRange::new(
                Date::from_civil(2024, 6, 17).unwrap(),
                Date::from_civil(2024, 6, 19).unwrap(),
            )
            .unwrap(),
            test: None,
            budget: 8,
            max_task_allocation_bytes: 64 * 1024 * 1024,
            source: MineRunSourceDecl::ExternalModel(declaration.clone()),
        };
        let request_fingerprint = request.deterministic_fingerprint().unwrap();
        let inputs = vec![String::from_utf8(request.encode_canonical().unwrap()).unwrap()];
        let response = serde_json::json!({
            "id": "offline-response-1",
            "model": declaration.model,
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": "{\"candidates\":[{\"expression\":\"1d:close + 1d:volume\",\"rationale\":\"price-volume\"},{\"expression\":\"1d:close - 1d:prev_close\"}]}"}
            }]
        });
        let wire = OneResponseWire {
            calls: AtomicUsize::new(0),
            body: serde_json::to_vec(&response).unwrap(),
        };
        let graph_id = TaskId::new(format!("{anchor}-graph"));
        let node_id = TaskId::new(format!("mine-{request_fingerprint}"));
        let submitted_at = as_of.micros() + 1;
        let clock = FrozenClock::new(Timestamp::from_micros(submitted_at));
        let persistence = alfars_persistence::PersistenceStore::new(
            StorageHandle::new(1),
            format!("{anchor}-schema"),
        );
        let first = run_mine_with_wire(
            &graph_id,
            &node_id,
            submitted_at,
            &inputs,
            Some(&mut env),
            &persistence,
            test_research_ctx(&clock),
            &wire,
        )
        .unwrap_or_else(|error| panic!("{anchor}: external run failed: {error:?}"));
        assert_eq!(first.len(), 4);
        assert_eq!(wire.calls.load(Ordering::SeqCst), 1);
        let record =
            MineRunRecord::decode_canonical(first[0].strip_prefix("mine:").unwrap().as_bytes())
                .unwrap();
        assert!(record.source_completion.is_some());
        assert!(record.source_artifact.is_some());
        assert!(record.candidates.iter().all(|row| row.direction.is_none()));
        let source = alfars_mine::MineExternalSourceBatch::decode_canonical(
            first[3].strip_prefix("mine-source:").unwrap().as_bytes(),
        )
        .unwrap();
        assert_eq!(source.accepted_count, 2);
        assert_eq!(
            replay_mine_artifacts(&first, &node_id, &env.env.registry).unwrap(),
            record
        );
        let mut resealed_source = source.clone();
        resealed_source.provider_response_id = "foreign-response".into();
        resealed_source = resealed_source.seal().unwrap();
        let mut foreign_source = first.clone();
        foreign_source[3] = format!(
            "mine-source:{}",
            String::from_utf8(resealed_source.encode_canonical().unwrap()).unwrap()
        );
        assert!(
            replay_mine_artifacts(&foreign_source, &node_id, &env.env.registry).is_err(),
            "resealed external source tamper must reject against the run owner"
        );

        let second_graph = TaskId::new(format!("{anchor}-second-graph"));
        let independent = run_mine_with_wire(
            &second_graph,
            &node_id,
            submitted_at,
            &inputs,
            Some(&mut env),
            &persistence,
            test_research_ctx(&clock),
            &wire,
        )
        .unwrap_or_else(|error| panic!("{anchor}: independent graph failed: {error:?}"));
        assert_eq!(independent, first);
        assert_eq!(wire.calls.load(Ordering::SeqCst), 2);

        std::fs::remove_file(credential.path()).expect("remove test credential before replay");
        let replay = run_mine_with_wire(
            &graph_id,
            &node_id,
            submitted_at,
            &inputs,
            Some(&mut env),
            &persistence,
            test_research_ctx(&clock),
            &wire,
        )
        .unwrap_or_else(|error| panic!("{anchor}: completed replay failed: {error:?}"));
        assert_eq!(replay, first);
        assert_eq!(wire.calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn lab_mine_gp_and_external_share_candidate_evaluation_and_replay() {
        assert_lab_mine_gp_and_external_share_candidate_evaluation_and_replay();
    }

    #[test]
    fn mine_run_external_credential_preflight_before_input_checkpoint() {
        struct MustNotSend;
        impl alfars_mine::llm::ExternalWire for MustNotSend {
            fn send_once(
                &self,
                _: &alfars_mine::MineExternalModelDecl,
                _: &[u8],
                _: &alfars_mine::llm::Secret,
            ) -> Result<Vec<u8>, alfars_mine::llm::ExternalRuntimeError> {
                panic!("missing credential must reject before network")
            }
        }

        let directory = tempfile::tempdir().unwrap();
        let request = MineRunRequest {
            objective: "rank_ic".into(),
            universe: vec![1, 2],
            operators: vec!["add".into()],
            fields: vec!["close".into()],
            train: DateRange::new(Date::from_days(1), Date::from_days(2)).unwrap(),
            validation: DateRange::new(Date::from_days(3), Date::from_days(4)).unwrap(),
            test: None,
            budget: 6,
            max_task_allocation_bytes: 8 << 20,
            source: MineRunSourceDecl::ExternalModel(alfars_mine::MineExternalModelDecl {
                provider: "deepseek".into(),
                model: "deepseek-v4-flash".into(),
                request_template: "factor expressions".into(),
                max_candidates: 3,
                timeout_micros: 1_000_000,
                temperature: 0.0,
                max_tokens: 128,
                max_response_bytes: 4096,
                endpoint: "https://api.deepseek.com/chat/completions".into(),
                api_key_file: directory
                    .path()
                    .join("missing.key")
                    .to_string_lossy()
                    .into_owned(),
            }),
        };
        let request_fingerprint = request.deterministic_fingerprint().unwrap();
        let graph_id = TaskId::new("mine-credential-preflight-graph");
        let node_id = TaskId::new(format!("mine-{request_fingerprint}"));
        let submitted_at = 5 * 86_400_000_000;
        let persistence = alfars_persistence::PersistenceStore::new(
            StorageHandle::new(1),
            "mine-credential-preflight".into(),
        );
        let input = String::from_utf8(request.encode_canonical().unwrap()).unwrap();
        let result = run_mine_with_wire(
            &graph_id,
            &node_id,
            submitted_at,
            &[input],
            None,
            &persistence,
            ResearchCtx::new(
                ResearchCutoff::Instant(Timestamp::from_micros(submitted_at)),
                0,
            ),
            &MustNotSend,
        );
        assert!(
            matches!(result, Err(LabError::DependencyFailed { .. })),
            "credential preflight result: {result:?}"
        );
        let execution_id =
            mine_execution_instance_id(&graph_id, submitted_at, &node_id, &request_fingerprint)
                .unwrap();
        let checkpoints = alfars_persistence::CheckpointStore::new(&persistence);
        assert!(matches!(
            checkpoints.load(&mine_input_checkpoint_key(&execution_id)),
            Err(alfars_persistence::PersistenceError::NotFound)
        ));
        assert!(matches!(
            checkpoints.load(&alfars_persistence::Checkpoint::new(format!(
                "lab.mine.external.{execution_id}"
            ))),
            Err(alfars_persistence::PersistenceError::NotFound)
        ));
    }

    #[test]
    fn mine_run_unknown_operator_rejects_before_data_or_paid_work() {
        struct MustNotSend;
        impl alfars_mine::llm::ExternalWire for MustNotSend {
            fn send_once(
                &self,
                _: &alfars_mine::MineExternalModelDecl,
                _: &[u8],
                _: &alfars_mine::llm::Secret,
            ) -> Result<Vec<u8>, alfars_mine::llm::ExternalRuntimeError> {
                panic!("unknown operator must reject before network")
            }
        }

        let request = MineRunRequest {
            objective: "rank_ic".into(),
            universe: vec![1, 2],
            operators: vec!["not_a_platform_operator".into()],
            fields: vec!["close".into()],
            train: DateRange::new(Date::from_days(1), Date::from_days(2)).unwrap(),
            validation: DateRange::new(Date::from_days(3), Date::from_days(4)).unwrap(),
            test: None,
            budget: 6,
            max_task_allocation_bytes: 1 << 20,
            source: MineRunSourceDecl::ExternalModel(alfars_mine::MineExternalModelDecl {
                provider: "deepseek".into(),
                model: "deepseek-v4-flash".into(),
                request_template: "factor expressions".into(),
                max_candidates: 3,
                timeout_micros: 1_000_000,
                temperature: 0.0,
                max_tokens: 128,
                max_response_bytes: 4096,
                endpoint: "https://api.deepseek.com/chat/completions".into(),
                api_key_file: "/definitely/not/opened/mine.key".into(),
            }),
        };
        let request_fingerprint = request.deterministic_fingerprint().unwrap();
        let graph_id = TaskId::new("mine-unknown-operator-graph");
        let node_id = TaskId::new(format!("mine-{request_fingerprint}"));
        let submitted_at = 5 * 86_400_000_000;
        let persistence = alfars_persistence::PersistenceStore::new(
            StorageHandle::new(1),
            "mine-unknown-operator".into(),
        );
        let input = String::from_utf8(request.encode_canonical().unwrap()).unwrap();
        let result = run_mine_with_wire(
            &graph_id,
            &node_id,
            submitted_at,
            &[input],
            None,
            &persistence,
            ResearchCtx::new(
                ResearchCutoff::Instant(Timestamp::from_micros(submitted_at)),
                0,
            ),
            &MustNotSend,
        );
        assert!(matches!(result, Err(LabError::DependencyFailed { .. })));
        let execution_id =
            mine_execution_instance_id(&graph_id, submitted_at, &node_id, &request_fingerprint)
                .unwrap();
        let checkpoints = alfars_persistence::CheckpointStore::new(&persistence);
        assert!(matches!(
            checkpoints.load(&mine_input_checkpoint_key(&execution_id)),
            Err(alfars_persistence::PersistenceError::NotFound)
        ));
    }

    #[test]
    fn mine_external_public_result_excludes_graph_and_local_request_identity() {
        assert_lab_mine_gp_and_external_share_candidate_evaluation_and_replay();
    }

    #[test]
    fn mine_run_external_four_artifacts_atomic() {
        assert_lab_mine_gp_and_external_share_candidate_evaluation_and_replay();
    }

    #[test]
    fn mine_run_input_checkpoint_retry_exact() {
        mine_gp_real_lake_seeded_owner_restart();
    }

    #[test]
    fn mine_run_same_request_new_execution_captures_fresh_snapshot() {
        assert_lab_mine_gp_and_external_share_candidate_evaluation_and_replay();
    }

    #[test]
    fn mine_run_abandoned_running_recovers_from_checkpoint() {
        let anchor = "mine_run_abandoned_running_recovers_from_checkpoint";
        let fixture = alfars_data::testkit::tushare_daily_two_symbols_window(
            anchor,
            Date::from_civil(2024, 6, 12).unwrap(),
            Date::from_civil(2024, 6, 19).unwrap(),
            None,
        );
        let alfars_data::testkit::TushareDailyFixture {
            env: assembled,
            source,
            table,
            factor_table: _,
            symbols,
            window,
            calendar: _,
            as_of,
        } = fixture;
        let mut env = LabDataEnv::new(assembled);
        env.env
            .feed
            .sync(
                &env.pool,
                &source,
                &table.1,
                SyncMode::FullBaseline,
                Some(window),
            )
            .expect("real Mine recovery fixture sync");
        let mut universe = symbols
            .iter()
            .map(|symbol| alfars_data::storage::sources::stable_instrument_id(symbol).as_u64())
            .collect::<Vec<_>>();
        universe.sort_unstable();
        let request = MineRunRequest {
            objective: "rank_ic".into(),
            universe,
            operators: vec!["add".into(), "sub".into(), "mul".into()],
            fields: vec!["close".into(), "prev_close".into(), "volume".into()],
            train: DateRange::new(
                Date::from_civil(2024, 6, 12).unwrap(),
                Date::from_civil(2024, 6, 14).unwrap(),
            )
            .unwrap(),
            validation: DateRange::new(
                Date::from_civil(2024, 6, 17).unwrap(),
                Date::from_civil(2024, 6, 19).unwrap(),
            )
            .unwrap(),
            test: None,
            budget: 8,
            max_task_allocation_bytes: 64 * 1024 * 1024,
            source: MineRunSourceDecl::Gp,
        };
        let request_fingerprint = request.deterministic_fingerprint().unwrap();
        let input = String::from_utf8(request.encode_canonical().unwrap()).unwrap();
        let graph_id = TaskId::new(format!("{anchor}-graph"));
        let node_id = TaskId::new(format!("mine-{request_fingerprint}"));
        let submitted_at = as_of.micros() + 1;
        let run_clock = FrozenClock::new(Timestamp::from_micros(submitted_at));
        let persistence = alfars_persistence::PersistenceStore::new(
            StorageHandle::new(1),
            format!("{anchor}-schema"),
        );
        let expected = run_mine(
            &graph_id,
            &node_id,
            submitted_at,
            std::slice::from_ref(&input),
            Some(&mut env),
            &persistence,
            test_research_ctx(&run_clock),
        )
        .expect("initial Mine execution checkpoints its complete input");

        let graph = TaskGraph {
            tasks: vec![TaskSpec {
                id: node_id.clone(),
                kind: TaskKind::MineRun,
                inputs: vec![input],
                outputs: vec![
                    request
                        .deterministic_fingerprint()
                        .expect("Mine request identity"),
                ],
                retry: no_retry(),
                depends_on: Vec::new(),
            }],
            edges: Vec::new(),
            version: "mine-recovery.v1".into(),
            concurrency_rules: Vec::new(),
        };
        let mut stored = StoredGraph::from_graph(&graph, Timestamp::from_micros(submitted_at));
        stored.nodes[0].state = TaskState::Running;
        stored.nodes[0].attempts = 1;
        stored.nodes[0].started_at = submitted_at;
        let graph_bytes = serde_json::to_vec(&stored).unwrap();
        alfars_persistence::CheckpointStore::new(&persistence)
            .save(
                &alfars_persistence::Checkpoint::new(format!("lab.graph.{}", graph_id.as_str())),
                &graph_bytes,
            )
            .expect("persist crash-left Running graph");

        let lab_store = alfars_persistence::PersistenceStore {
            state: std::sync::Arc::clone(&persistence.state),
        };
        let lab_clock = FrozenClock::new(Timestamp::from_micros(submitted_at));
        let audit = AuditEngine::new(
            &lab_clock,
            alfars_audit::SignerHandle::new(),
            StorageHandle::new(1),
        );
        let mut lab = crate::AlfarsLab::new(Box::new(lab_clock), lab_store, audit);
        lab.cutoff = Some(Timestamp::from_micros(submitted_at));
        lab.generation = 0;
        lab.data_env = Some(env);
        let report = lab.rerun(&graph_id).expect("Mine Running node reconciles");
        assert_eq!(report.state, TaskState::Succeeded);
        assert_eq!(report.artifacts, expected);
        let resumed = lab.load_graph(&graph_id).expect("load reconciled graph");
        assert_eq!(resumed.nodes[0].attempts, 2);
        assert_eq!(resumed.nodes[0].state, TaskState::Succeeded);
    }

    #[test]
    fn mine_run_real_panel_train_validation_no_test_read() {
        mine_gp_real_lake_seeded_owner_restart();
    }

    #[test]
    fn mine_run_separate_candidate_and_label_panel_owners() {
        mine_gp_real_lake_seeded_owner_restart();
    }

    #[test]
    fn mine_run_uses_factor_lag_exactly_once() {
        mine_gp_real_lake_seeded_owner_restart();
    }

    #[test]
    fn mine_run_diag_label_and_rank_ic_owner_parity() {
        mine_gp_real_lake_seeded_owner_restart();
    }

    #[test]
    fn mine_run_record_nested_tamper_rejected() {
        mine_gp_real_lake_seeded_owner_restart();
    }

    #[test]
    fn mine_run_restart_recomputes_from_phase_artifacts() {
        mine_gp_real_lake_seeded_owner_restart();
    }

    #[test]
    fn mine_run_real_lake_gplearn_shape_reference() {
        mine_gp_real_lake_seeded_owner_restart();
    }

    /// Real-data correctness anchor for lab I-26. The values and every
    /// DataVersion are produced by the configured Tushare source through
    /// Feed::sync -> Archive/Pool; no inline, mock, or hand-authored version
    /// enters the FactorRun path.
    fn assert_factorrun_panel_version_bundle_real_data() {
        let anchor = "factorrun_panel_version_bundle_real_data";
        let fixture = alfars_data::testkit::tushare_daily_two_symbols_three_days(anchor);
        let alfars_data::testkit::TushareDailyFixture {
            env: assembled,
            source,
            table: _,
            factor_table: datasets,
            symbols,
            window,
            calendar: _,
            as_of,
        } = fixture;
        let mut env = LabDataEnv::new(assembled);
        {
            let (name, dataset) = &datasets;
            env.env
                .feed
                .sync(
                    &env.pool,
                    &source,
                    dataset,
                    SyncMode::FullBaseline,
                    Some(window),
                )
                .unwrap_or_else(|error| panic!("{anchor}: sync {name:?} failed: {error:?}"));
        }
        let factor_fields = [FieldName::new("close"), FieldName::new("vwap")];
        // cr-064: per-symbol refs over the single mixed factor table.
        let refs = FactorDataRefs {
            direction: Some("long".to_string()),
            universe: None,
            mask: None,
            selection: None,
            max_task_allocation_bytes: None,
            inputs: symbols
                .iter()
                .map(|symbol| FactorPoolInput {
                    pool: PoolRef {
                        dataset: datasets.0.clone(),
                        instrument: symbol.clone(),
                        window: ("2024-06-12".to_string(), "2024-06-14".to_string()),
                        columns: vec!["close".to_string(), "vwap".to_string()],
                    },
                })
                .collect(),
        };
        let mut registry =
            FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
        let mut tags = FactorTagStore::new();
        let factor = run_factor_register(
            &[
                "x = close + vwap; x".to_string(),
                evidence_json(),
                "CN".to_string(),
                "[]".to_string(),
            ],
            &mut registry,
            &mut tags,
        )
        .unwrap_or_else(|error| panic!("{anchor}: factor register failed: {error:?}"));
        let factor_id = factor["factor:".len()..].to_string();
        let research_ctx = ResearchCtx::new(
            ResearchCutoff::Instant(Timestamp::from_micros(
                as_of
                    .micros()
                    .checked_add(1)
                    .expect("real fixture as_of admits a successor instant"),
            )),
            7,
        );
        // cr-064: one mixed factor table — per-symbol inputs over it.
        let factor_table = datasets.1;
        let expected_inputs = symbols
            .iter()
            .map(|symbol| {
                PanelInput::new(
                    factor_table,
                    alfars_data::storage::sources::stable_instrument_id(symbol),
                    factor_fields.to_vec(),
                )
            })
            .collect::<Vec<_>>();
        let expected_spec = PanelSpec::try_new(
            &env.env.registry,
            &env.env.symbol_ids,
            "CN".to_string(),
            expected_inputs,
            factor_fields.to_vec(),
            window,
            as_of,
            Frequency::D1,
            None,
            alfars_data::Usage::Research,
            alfars_data::PanelPriceBasis::Raw,
        )
        .unwrap_or_else(|error| panic!("{anchor}: expected PanelSpec failed: {error:?}"));
        let expected_panel = env
            .pool
            .panel(
                &VisibilityCtx::Research(research_ctx),
                &env.env
                    .bound_calendar()
                    .unwrap_or_else(|error| panic!("{anchor}: calendar failed: {error:?}")),
                &expected_spec,
            )
            .unwrap_or_else(|error| panic!("{anchor}: expected Panel failed: {error:?}"));
        let clock = FrozenClock::new(Timestamp::from_micros(
            as_of
                .micros()
                .checked_add(1_000_000)
                .expect("real fixture as_of admits a later task clock"),
        ));
        let mut audit = AuditEngine::new(
            &clock,
            alfars_audit::SignerHandle::new(),
            StorageHandle::new(1),
        );
        let task_id = TaskId::new("cr060-real-factor-run");
        let artifact = run_factor_run(
            &[
                factor_id,
                "x = close + vwap; x".to_string(),
                "CN".to_string(),
                serde_json::to_string(&refs).expect("pool refs serialize"),
            ],
            &registry,
            Some(&mut env),
            &mut audit,
            &task_id,
            research_ctx,
        )
        .unwrap_or_else(|error| panic!("{anchor}: FactorRun failed: {error:?}"));
        let json = artifact
            .strip_prefix("factorvalue:")
            .expect("FactorRun artifact prefix");
        let record = FactorValueRecord::decode(json, Some(&env.env.registry))
            .unwrap_or_else(|error| panic!("{anchor}: V1 record decode failed: {error:?}"));

        assert_eq!(record.market(), "CN");
        assert_eq!(record.dates().len(), 3);
        assert_eq!(record.instruments().len(), 2);
        assert_eq!(record.values().len(), 6);
        let expected_values = expected_panel
            .field_values(&FieldName::new("close"))
            .expect("real close channel")
            .iter()
            .zip(
                expected_panel
                    .field_values(&FieldName::new("vwap"))
                    .expect("real vwap channel"),
            )
            .map(|(close, vwap)| close + vwap)
            .collect::<Vec<_>>();
        let instruments = record.instruments().len();
        let mut expected_lagged = vec![None; instruments];
        expected_lagged.extend(
            expected_values[..expected_values.len() - instruments]
                .iter()
                .copied()
                .map(Some),
        );
        assert_eq!(
            record.values(),
            expected_lagged,
            "FactorRun publishes the sole one-session lag"
        );

        let input_version = record.input_version();
        assert_eq!(input_version.schema_version, "panel-version.v1");
        assert_eq!(input_version.as_of_micros, as_of.micros());
        assert_eq!(input_version.fields, ["close", "vwap"]);
        assert_eq!(input_version.inputs.len(), 2);
        for (name, dataset) in std::iter::once(&datasets) {
            let archived = env
                .env
                .archive
                .try_current_version(dataset)
                .unwrap_or_else(|| panic!("{anchor}: {name:?} has no archive version"));
            let bundled = input_version
                .inputs
                .iter()
                .find(|input| input.version.dataset == *name)
                .unwrap_or_else(|| panic!("{anchor}: {name:?} missing from version bundle"));
            assert_eq!(bundled.version.schema_major, archived.schema.major);
            assert_eq!(bundled.version.schema_minor, archived.schema.minor);
            assert_eq!(bundled.version.fingerprint, archived.fingerprint);
        }
        assert!(!input_version.fingerprint.is_empty());
        assert!(!record.deterministic_fingerprint().is_empty());
    }

    #[test]
    fn factorrun_panel_version_bundle_real_data() {
        assert_factorrun_panel_version_bundle_real_data();
    }

    #[test]
    fn from_config_tushare_calendar_real_data() {
        let fixture = alfars_data::testkit::tushare_daily_two_symbols_three_days(
            "from_config_tushare_calendar_real_data",
        );
        let calendar = fixture
            .env
            .bound_calendar()
            .expect("configured Tushare calendar must be bound");
        assert_eq!(calendar.lineage().source(), "tushare_daily");
        assert_eq!(calendar.lineage().market(), "CN");
        assert_eq!(
            calendar.lineage().published_at(),
            fixture.calendar.lineage().published_at()
        );
        assert_eq!(
            calendar.semantics().trading_days_in(fixture.window).len(),
            3
        );
        // cr-064: one (market, frequency) three-tuple binding names one table.
        assert_eq!(fixture.env.market_inputs.len(), 1);
    }

    /// The already-hard-gated cr-044 test name remains executable until the
    /// cr-060 spec amendment replaces that historical checker. It invokes
    /// the same real-data assertion; this is not an inline/synthetic fallback.
    #[test]
    fn lane5_factorrun_data_version_bound() {
        assert_factorrun_panel_version_bundle_real_data();
    }

    #[test]
    fn lab_factor_register_tags_and_screen() {
        let mut registry =
            FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
        let mut tags = FactorTagStore::new();
        let inputs = vec![
            "1d:close + 1d:high".to_string(),
            evidence_json(),
            "cn".to_string(),
            json!(["alpha", "momentum"]).to_string(),
        ];
        let art = run_factor_register(&inputs, &mut registry, &mut tags).expect("register");
        assert!(art.starts_with("factor:"));
        let id: u64 = art["factor:".len()..].parse().unwrap();

        // screen by matching tag subset
        let screen = vec!["screen".to_string(), json!(["alpha"]).to_string()];
        let out = run_factor_register(&screen, &mut registry, &mut tags).expect("screen");
        assert!(out.starts_with("factorset:"));
        let set: FactorSet = serde_json::from_str(&out["factorset:".len()..]).unwrap();
        assert_eq!(set.factor_ids, vec![id]);

        // unmatched tag -> empty set
        let miss = vec!["screen".to_string(), json!(["nope"]).to_string()];
        let out2 = run_factor_register(&miss, &mut registry, &mut tags).unwrap();
        let set2: FactorSet = serde_json::from_str(&out2["factorset:".len()..]).unwrap();
        assert!(set2.factor_ids.is_empty());
    }

    #[test]
    fn lab_strat_run_rejects_unadmitted_release() {
        let method = SynthesisMethod::Builtin(BuiltinMethod::EqualWeight);
        let mapping = SignalMapping::new(
            MappingShape::Linear {
                slope: 1.0,
                intercept: 0.0,
            },
            None,
            SignConvention::AsIs,
        );
        let registry = FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
        let inputs = vec![
            json!(["a".repeat(64)]).to_string(),
            serde_json::to_string(&method).unwrap(),
            serde_json::to_string(&mapping).unwrap(),
        ];
        let error = run_strat(&inputs, &registry).expect_err("unadmitted release must reject");
        assert!(format!("{error:?}").contains("unknown factor release"));
    }

    #[test]
    fn lab_bookrun_and_portfolio_assembly() {
        // cr-042 T4: real signals -> Book -> Portfolio (single-book identity);
        // synthetic inputs only for module-level unit verification (synthetic-data discipline exception).
        let objective = r#"{"form":"mean_variance","params":[{"key":"risk_aversion","semantics":"risk aversion","value":1.0,"range":[0.0,10.0],"calibration_basis":null,"class":"strategy"}]}"#;
        let ladder = r#"{"steps":[{"category":"position_cap","upper_limit":1.0,"requires_approval":false}],"max_levels":1}"#;
        let solver = r#"{"tolerance":1e-8,"max_iterations":100,"covariance_treatment":"shared","regularization":{"l1":0.0,"l2":0.0}}"#;
        let constraints = r#"{"sources":[],"long_only":true,"market_neutral":false,"full_investment":true,"leverage_limit":null,"max_assets":null,"min_position":null,"max_position":null,"group_constraints":[],"factor_exposure_constraints":[],"turnover_limit":null,"cash_buffer":null,"maintenance_margin":null}"#;
        let signals = r#"{"rows":[1],"instruments":[1,2],"values":[1.0,-0.5]}"#;
        let cov = r#"{"model":1,"at":0,"matrix":[2.0,0.0,0.0,1.0],"version":"v1"}"#;
        let mapping =
            r#"{"shape":{"Linear":{"slope":1.0,"intercept":0.0}},"clip":null,"sign":"AsIs"}"#;
        let inputs = vec![
            signals.to_string(),
            objective.to_string(),
            ladder.to_string(),
            solver.to_string(),
            constraints.to_string(),
            cov.to_string(),
            "v1".to_string(),
            mapping.to_string(),
        ];
        let out = run_book(&inputs).expect("book run");
        assert!(out.starts_with("book:"));
        let rec: crate::records::BookRecord = serde_json::from_str(&out["book:".len()..]).unwrap();
        assert!(!rec.fingerprint.is_empty());
        assert!(!rec.weights_artifact.is_empty());
        assert_eq!(rec.rebalance_dates, vec![1]);
        assert_eq!(rec.assets, vec![1, 2]);

        let po = run_portfolio(&[out["book:".len()..].to_string()]).expect("portfolio");
        assert!(po.starts_with("portfolio:"));
        let pref: crate::records::PortfolioRecord =
            serde_json::from_str(&po["portfolio:".len()..]).unwrap();
        assert_eq!(pref.book_fingerprint, rec.fingerprint);
        assert!(!pref.snapshot_hash.is_empty());
    }

    fn book_inputs() -> Vec<String> {
        let objective = r#"{"form":"mean_variance","params":[{"key":"risk_aversion","semantics":"risk aversion","value":1.0,"range":[0.0,10.0],"calibration_basis":null,"class":"strategy"}]}"#;
        let ladder = r#"{"steps":[{"category":"position_cap","upper_limit":1.0,"requires_approval":false}],"max_levels":1}"#;
        let solver = r#"{"tolerance":1e-8,"max_iterations":100,"covariance_treatment":"shared","regularization":{"l1":0.0,"l2":0.0}}"#;
        let constraints = r#"{"sources":[],"long_only":true,"market_neutral":false,"full_investment":true,"leverage_limit":null,"max_assets":null,"min_position":null,"max_position":null,"group_constraints":[],"factor_exposure_constraints":[],"turnover_limit":null,"cash_buffer":null,"maintenance_margin":null}"#;
        let signals = r#"{"rows":[1],"instruments":[1,2],"values":[1.0,-0.5]}"#;
        let cov = r#"{"model":1,"at":0,"matrix":[2.0,0.0,0.0,1.0],"version":"v1"}"#;
        let mapping =
            r#"{"shape":{"Linear":{"slope":1.0,"intercept":0.0}},"clip":null,"sign":"AsIs"}"#;
        vec![
            "[1,2]".to_string(),
            signals.to_string(),
            objective.to_string(),
            ladder.to_string(),
            solver.to_string(),
            constraints.to_string(),
            cov.to_string(),
            "v1".to_string(),
            mapping.to_string(),
        ]
    }

    #[test]
    fn lane4_bookrun_idempotent() {
        // cr-042 lab I-24: same input -> identical artifact (ContentKey replay).
        let a = run_book(&book_inputs()).unwrap();
        let b = run_book(&book_inputs()).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn lane4_artifact_idempotent_replay() {
        // cr-042 persistence I-20: portfolio assembly replay returns the same
        // record (ContentKey reuse), collisions aside.
        let book_artifact = run_book(&book_inputs()).unwrap();
        let p1 = run_portfolio(&[book_artifact["book:".len()..].to_string()]).unwrap();
        let p2 = run_portfolio(&[book_artifact["book:".len()..].to_string()]).unwrap();
        assert_eq!(p1, p2);
    }

    #[test]
    fn lane4_portfolio_single_book_identity() {
        // cr-042 portfolio I-11: portfolio references book fingerprint + snapshot
        // hash; no numeric copy.
        let book_artifact = run_book(&book_inputs()).unwrap();
        let rec: crate::records::BookRecord =
            serde_json::from_str(&book_artifact["book:".len()..]).unwrap();
        let po = run_portfolio(&[book_artifact["book:".len()..].to_string()]).unwrap();
        let pref: crate::records::PortfolioRecord =
            serde_json::from_str(&po["portfolio:".len()..]).unwrap();
        assert_eq!(pref.book_fingerprint, rec.fingerprint);
        assert_eq!(
            pref.snapshot_hash,
            alfars_mine::source::simple_hash(&rec.fingerprint).to_string()
        );
    }

    #[test]
    fn lane4_constraints_assembly_only() {
        // cr-042 lab I-25: constraints enter only via assemble_constraints.
        use alfars_book::ConstraintDeclId;
        use alfars_book::legacy::optimizer::{
            ConstraintDecl, ConstraintKind, GroupDecl, PortfolioBudget, assemble,
        };
        let decl = ConstraintDecl {
            id: ConstraintDeclId::new(9),
            name: "g".into(),
            kind: ConstraintKind::Group,
            target: 0.0,
            tolerance: None,
            version: "1".into(),
            source: "risk".into(),
            group: Some(GroupDecl {
                members: vec![alfars_core::ids::InstrumentId::new(1)],
                min_weight: None,
                max_weight: Some(0.4),
            }),
        };
        let budget = PortfolioBudget {
            total: 1.0,
            allocations: vec![],
            leverage_limit: None,
            turnover_limit: None,
            version: "1".into(),
        };
        let cons = assemble(&[decl], &budget).unwrap();
        assert_eq!(cons.group_constraints.len(), 1);
    }

    #[test]
    fn lane4_artifact_import_no_raw_file() {
        // cr-042 persistence I-19: no raw file reads for book/portfolio artifacts.
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/lab");
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().map(|e| e == "rs").unwrap_or(false) {
                // Skip this test itself (the mechanical scan script contains the keyword).
                if path.file_name().unwrap_or_default() == "scheduler.rs" {
                    continue;
                }
                let text = std::fs::read_to_string(&path).unwrap();
                for (i, line) in text.lines().enumerate() {
                    assert!(
                        !line.contains("read_to_string")
                            || (!line.contains("book") && !line.contains("portfolio")),
                        "raw artifact read at {}:{}",
                        path.display(),
                        i + 1
                    );
                }
            }
        }
    }

    // ---------------------------------------------------------------------
    // T5 (cr-044): FactorRun/BacktestRun station locks
    // ---------------------------------------------------------------------

    fn data_refs_json(mismatch: bool) -> String {
        let dv = |fp: &str| DataVersionRef {
            dataset: 1,
            schema_major: 1,
            schema_minor: 0,
            fingerprint: fp.into(),
            created_at: 0,
            supersedes: None,
        };
        let input = ColumnRef {
            dataset: 1,
            window_start: 1,
            window_end: 1,
            rows: vec![1],
            columns: vec![
                ColumnValueRef {
                    name: "close".into(),
                    values: vec![10.0],
                    missing: vec![None],
                },
                ColumnValueRef {
                    name: "return".into(),
                    values: vec![0.0],
                    missing: vec![None],
                },
                ColumnValueRef {
                    name: "volume".into(),
                    values: vec![1e9],
                    missing: vec![None],
                },
            ],
            version: if mismatch { Some(dv("v2")) } else { None },
        };
        serde_json::to_string(&DataRefs {
            direction: None,
            dataset: None,
            data_version: Some(dv("v1")),
            inputs: vec![DataRefInput::Inline(input)],
        })
        .unwrap()
    }

    #[test]
    fn lane5_factorrun_inline_fresh_submit_rejected() {
        // Fresh FactorRun accepts canonical Pool::panel inputs only; inline
        // fields are absent from the V1 schema regardless of version claims.
        let mut registry =
            FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
        let mut tags = FactorTagStore::new();
        // cr-057beta §E: the station signature carries the dispatch context
        // (data env / audit / task id / clock); the inline path uses none of
        // them beyond pass-through.
        let clock = alfars_core::time::FrozenClock::new(Timestamp::from_micros(1_000_000));
        let mut audit = AuditEngine::new(
            &clock,
            alfars_audit::SignerHandle::new(),
            alfars_core::ids::StorageHandle::new(1),
        );
        let task_id = TaskId::new("t-factor");
        let art = run_factor_register(
            &[
                "x = close; x".into(),
                evidence_json(),
                "cn".into(),
                "[]".into(),
            ],
            &mut registry,
            &mut tags,
        )
        .unwrap();
        let fid = art["factor:".len()..].to_string();
        let matching = run_factor_run(
            &[
                fid.clone(),
                "x = close; x".into(),
                "cn".into(),
                data_refs_json(false),
            ],
            &registry,
            None,
            &mut audit,
            &task_id,
            test_research_ctx(&clock),
        )
        .unwrap_err();
        assert!(
            format!("{matching:?}").contains("data refs json invalid"),
            "err = {matching:?}"
        );
        let mismatching = run_factor_run(
            &[
                fid,
                "x = close; x".into(),
                "cn".into(),
                data_refs_json(true),
            ],
            &registry,
            None,
            &mut audit,
            &task_id,
            test_research_ctx(&clock),
        )
        .unwrap_err();
        assert!(
            format!("{mismatching:?}").contains("data refs json invalid"),
            "err = {mismatching:?}"
        );
    }

    #[test]
    fn factor_run_reserved_contract_mismatch_rejected() {
        let mut registry =
            FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
        let mut tags = FactorTagStore::new();
        let artifact = run_factor_register(
            &[
                "x = close; x".into(),
                evidence_json(),
                "CN".into(),
                "[]".into(),
            ],
            &mut registry,
            &mut tags,
        )
        .expect("factor identity reservation");
        let factor_id = artifact["factor:".len()..].to_string();
        let refs = serde_json::to_string(&FactorDataRefs {
            direction: Some("long".into()),
            universe: None,
            mask: None,
            selection: None,
            max_task_allocation_bytes: None,
            inputs: vec![],
        })
        .expect("data refs serialize");
        let clock = FrozenClock::new(Timestamp::from_micros(1_000_000));
        let mut audit = AuditEngine::new(
            &clock,
            alfars_audit::SignerHandle::new(),
            alfars_core::ids::StorageHandle::new(1),
        );
        let task_id = TaskId::new("factor-run-contract-mismatch");

        let expression_error = run_factor_run(
            &[
                factor_id.clone(),
                "x = open; x".into(),
                "CN".into(),
                refs.clone(),
            ],
            &registry,
            None,
            &mut audit,
            &task_id,
            test_research_ctx(&clock),
        )
        .expect_err("a reserved id cannot label another expression");
        assert!(
            format!("{expression_error:?}").contains("reserved factor contract"),
            "err = {expression_error:?}"
        );

        let market_error = run_factor_run(
            &[factor_id, "x = close; x".into(), "US".into(), refs],
            &registry,
            None,
            &mut audit,
            &task_id,
            test_research_ctx(&clock),
        )
        .expect_err("a reserved id cannot cross markets");
        assert!(
            format!("{market_error:?}").contains("reserved factor contract"),
            "err = {market_error:?}"
        );
    }

    fn backtest_inputs(faithful: bool) -> Vec<String> {
        let weights = vec![vec![0.5]];
        let weights_json = serde_json::to_string(&weights).unwrap();
        let book = serde_json::json!({
            "format_version": "v1",
            "fingerprint": "book-fp",
            "rebalance_dates": [1],
            "assets": [1],
            "source": "test",
            "weights_artifact": alfars_mine::source::simple_hash(&weights_json).to_string(),
            "weights": weights,
        })
        .to_string();
        let signals = serde_json::json!({"rows":[1],"instruments":[1],"values":[0.5]}).to_string();
        let mut config = ResearchConfig::raw().unwrap();
        config.bar_form = if faithful {
            alfars_executor::legacy::research::BarComputeForm::Faithful
        } else {
            alfars_executor::legacy::research::BarComputeForm::MatrixScreen
        };
        config.capital = 1_000_000.0;
        config.range = DateRange::new(Date::from_days(1), Date::from_days(1)).unwrap();
        let config_json = serde_json::to_string(&config).unwrap();
        vec![
            book,
            weights_json,
            signals,
            config_json,
            data_refs_json(false),
        ]
    }

    #[test]
    fn lane5_backtestrun_idempotent() {
        // lab I-27: same input -> same deterministic_fingerprint (artifacts bit-identical).
        let a = run_backtest(&backtest_inputs(true)).unwrap();
        let b = run_backtest(&backtest_inputs(true)).unwrap();
        assert_eq!(a, b, "backtest replay must be bitwise identical");
    }

    #[test]
    fn lane5_reconcile_plan_vs_fills() {
        // lab I-31: gross aggregation + per-instrument absolute difference + slippage reference price (hand-computed golden).
        let plan = StoredPlanJson {
            plan_id: "p1".into(),
            format_version: "v1".into(),
            source: Default::default(),
            data_version: "v1".into(),
            targets: vec![
                crate::records::StoredTarget {
                    instrument: 1,
                    quantity: 100.0,
                    at: 86_400_000_000,
                    value: 1000.0,
                },
                crate::records::StoredTarget {
                    instrument: 2,
                    quantity: -50.0,
                    at: 86_400_000_000,
                    value: -1000.0,
                },
            ],
            at: 86_400_000_000,
        };
        let fills = vec![
            alfars_executor::Fill {
                order_id: alfars_executor::OrderId(0),
                instrument: alfars_core::ids::InstrumentId::new(1),
                filled_qty: 80.0,
                price: 10.0,
                fees: 0.0,
                status: alfars_executor::FillStatus::Filled,
                at: alfars_core::time::Timestamp::from_micros(86_400_000_000),
                event_id: None,
            },
            alfars_executor::Fill {
                order_id: alfars_executor::OrderId(0),
                instrument: alfars_core::ids::InstrumentId::new(2),
                filled_qty: -50.0,
                price: 20.0,
                fees: 0.0,
                status: alfars_executor::FillStatus::Filled,
                at: alfars_core::time::Timestamp::from_micros(86_400_000_000),
                event_id: None,
            },
        ];
        let plan_json = serde_json::to_string(&plan).unwrap();
        let fills_json = serde_json::to_string(&fills).unwrap();
        let out = run_reconcile(&[plan_json, fills_json.clone()]).unwrap();
        let rec: ExecutionReconcileReport =
            serde_json::from_str(&out["reconcile:".len()..]).unwrap();
        assert!((rec.expected_qty - 150.0).abs() < 1e-9);
        assert!((rec.actual_qty - 130.0).abs() < 1e-9);
        assert!((rec.fill_rate - 130.0 / 150.0).abs() < 1e-9);
        // deviation = |80-100| + |-50-(-50)| = 20
        assert!((rec.deviation - 20.0).abs() < 1e-9);
        // slippage: ref1 = 1000/100 = 10, ref2 = -1000/-50 = 20 → 0 bps
        assert!(rec.slippage_bps.abs() < 1e-9);
        // Missing reference (qty==0) -> fail-closed.
        let bad = StoredPlanJson {
            plan_id: "p2".into(),
            format_version: "v1".into(),
            source: Default::default(),
            data_version: "v1".into(),
            targets: vec![crate::records::StoredTarget {
                instrument: 1,
                quantity: 0.0,
                at: 86_400_000_000,
                value: 0.0,
            }],
            at: 86_400_000_000,
        };
        let bad_json = serde_json::to_string(&bad).unwrap();
        assert!(run_reconcile(&[bad_json, fills_json]).is_err());
    }

    #[test]
    fn lab_task_window_within_range() {
        // lab I-21: BacktestRun config.range must be ⊆ data_range; out-of-range rejected.
        let spec = |range_json: &str| TaskSpec {
            id: TaskId::new("bt"),
            kind: TaskKind::BacktestRun,
            inputs: vec![
                "{}".into(),
                "[]".into(),
                "{}".into(),
                range_json.into(),
                "{}".into(),
            ],
            outputs: vec![],
            retry: RetryPolicy {
                error_class: ErrorClass::NonRetryable,
                max_attempts: 0,
                backoff: Duration::from_micros(0),
            },
            depends_on: vec![],
        };
        let dr = DateRange::new(Date::from_days(1), Date::from_days(3)).unwrap();
        let ok = spec(r#"{"range":{"start":1,"end":3}}"#);
        assert!(validate_task_windows(&[ok], Some(dr)).is_ok());
        let bad = spec(r#"{"range":{"start":1,"end":5}}"#);
        let err = validate_task_windows(&[bad], Some(dr)).unwrap_err();
        assert!(format!("{err:?}").contains("lab I-21"), "err = {err:?}");
    }

    #[test]
    fn lane5_backtest_research_mode_only() {
        // lab I-28: backtests only run through ResearchMode::run — MatrixScreen makes zero fills
        // (I-36), Faithful exactly one; zero references to BacktestEngine are covered by the spec
        // grep_invert.
        let screen = run_backtest(&backtest_inputs(false)).unwrap();
        let rec: BacktestRunRecord = serde_json::from_str(&screen["backtest:".len()..]).unwrap();
        assert_eq!(rec.fills_count, 0);
        assert!(!rec.deterministic_fingerprint.is_empty());
        let faithful = run_backtest(&backtest_inputs(true)).unwrap();
        let rec2: BacktestRunRecord = serde_json::from_str(&faithful["backtest:".len()..]).unwrap();
        assert_eq!(rec2.fills_count, 1);
        assert_eq!(rec2.report.periods_per_year, 252.0);
    }

    fn matrix_screen_inputs(nav_mode: &str) -> Vec<String> {
        let weights = r#"{"dates":["2024-01-02","2024-01-03"],"instruments":[1,2],"weights":[[0.5,0.5],[0.5,0.5]]}"#;
        let refs = r#"{"data_version":{"dataset":1,"schema_major":1,"schema_minor":0,"fingerprint":"t1","created_at":0,"supersedes":null},"inputs":[
            {"inline_matrix":{"close":[[10.0],[10.2]],"exec_price":[[10.0],[10.2]]}},
            {"inline_matrix":{"close":[[20.0],[19.8]],"exec_price":[[20.0],[19.8]]}}]}"#;
        // cr-058 v5: bilateral cost JSON; "{}" = alpha.py default rates
        // (non-zero). The wired test asserts the defaults land in the record.
        let cost = "{}";
        vec![
            weights.into(),
            refs.into(),
            cost.into(),
            nav_mode.into(),
            "1000000".into(),
        ]
    }

    #[test]
    fn matrix_screen_legacy_fill_shape_rejected() {
        // CR-060 retires inline matrices and all fill-forward normalization.
        // The old envelope is retained only as a rejection anchor.
        let clock = FrozenClock::new(Timestamp::from_micros(1_000_000));
        let error = run_matrix_screen(
            &matrix_screen_inputs("Compound"),
            &[],
            None,
            test_research_ctx(&clock),
        )
        .expect_err("legacy matrix shape must be rejected");
        assert!(format!("{error:?}").contains("matrix-weights.v1"));
    }

    #[test]
    fn matrix_screen_legacy_envelope_rejected() {
        // A persisted pre-CR-060 matrix envelope cannot enter a fresh run.
        let clock = FrozenClock::new(Timestamp::from_micros(1_000_000));
        let inputs = matrix_screen_inputs("Compound");
        assert!(run_matrix_screen(&inputs, &[], None, test_research_ctx(&clock)).is_err());
        assert!(run_matrix_screen(&inputs[..4], &[], None, test_research_ctx(&clock)).is_err());
        let mut bad = matrix_screen_inputs("Bogus");
        bad[3] = "Bogus".into();
        assert!(run_matrix_screen(&bad, &[], None, test_research_ctx(&clock)).is_err());
    }

    #[test]
    fn matrix_screen_legacy_additive_envelope_rejected() {
        let clock = FrozenClock::new(Timestamp::from_micros(1_000_000));
        assert!(
            run_matrix_screen(
                &matrix_screen_inputs("Additive"),
                &[],
                None,
                test_research_ctx(&clock),
            )
            .is_err()
        );
    }

    /// cr-066: run a FactorRun station call over the real two-symbol
    /// fixture with an envelope-carried universe mask; returns the decoded
    /// factor record. Shared by the universe-injection anchors.
    fn universe_factor_run_real(
        anchor: &str,
        expression: &str,
        mask: Option<FactorUniverseMask>,
        session_filter: Option<&str>,
    ) -> Result<FactorValueRecord, LabError> {
        let alfars_data::testkit::TushareDailyFixture {
            env: assembled,
            source,
            table: _,
            factor_table,
            symbols,
            window,
            calendar: _,
            as_of,
        } = alfars_data::testkit::tushare_daily_two_symbols_three_days(anchor);
        let mut env = LabDataEnv::new(assembled);
        if let Some(filter) = session_filter {
            env.set_universe(Some(filter.to_string()))
                .unwrap_or_else(|error| panic!("{anchor}: set_universe failed: {error:?}"));
        }
        {
            let (name, dataset) = &factor_table;
            env.env
                .feed
                .sync(
                    &env.pool,
                    &source,
                    dataset,
                    SyncMode::FullBaseline,
                    Some(window),
                )
                .unwrap_or_else(|error| panic!("{anchor}: sync {name:?} failed: {error:?}"));
        }
        let universe = mask.is_some().then(|| "anchor-universe".to_string());
        let refs = FactorDataRefs {
            direction: Some("long".to_string()),
            universe,
            mask,
            selection: None,
            max_task_allocation_bytes: None,
            inputs: symbols
                .iter()
                .map(|symbol| FactorPoolInput {
                    pool: PoolRef {
                        dataset: factor_table.0.clone(),
                        instrument: symbol.clone(),
                        window: ("2024-06-12".to_string(), "2024-06-14".to_string()),
                        columns: vec!["close".to_string()],
                    },
                })
                .collect(),
        };
        let mut registry =
            FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
        let mut tags = FactorTagStore::new();
        let factor_artifact = run_factor_register(
            &[
                expression.to_string(),
                evidence_json(),
                "CN".to_string(),
                "[]".to_string(),
            ],
            &mut registry,
            &mut tags,
        )
        .unwrap_or_else(|error| panic!("{anchor}: factor register failed: {error:?}"));
        let clock = FrozenClock::new(Timestamp::from_micros(
            as_of
                .micros()
                .checked_add(1)
                .expect("real fixture as_of admits a successor instant"),
        ));
        let mut audit = AuditEngine::new(
            &clock,
            alfars_audit::SignerHandle::new(),
            StorageHandle::new(1),
        );
        let artifact = run_factor_run(
            &[
                factor_artifact["factor:".len()..].to_string(),
                expression.to_string(),
                "CN".to_string(),
                serde_json::to_string(&refs).expect("pool refs serialize"),
            ],
            &registry,
            Some(&mut env),
            &mut audit,
            &TaskId::new(format!("{anchor}-factor")),
            test_research_ctx(&clock),
        )?;
        FactorValueRecord::decode(
            artifact
                .strip_prefix("factorvalue:")
                .expect("FactorRun artifact prefix"),
            Some(&env.env.registry),
        )
        .map_err(|error| LabError::Internal(format!("{anchor}: factor V1 decode: {error:?}")))
    }

    #[test]
    fn factor_run_lagged_once_real_data() {
        let record = universe_factor_run_real(
            "factor_run_lagged_once_real_data",
            "x = close; x",
            None,
            None,
        )
        .expect("real FactorRun");
        assert_eq!(record.lag_sessions(), 1);
        assert!(!record.raw_factor_fingerprint().is_empty());
        assert!(
            record.values()[..record.instruments().len()]
                .iter()
                .all(Option::is_none)
        );
        assert!(
            record.values()[record.instruments().len()..]
                .iter()
                .any(Option::is_some)
        );
    }

    #[test]
    fn factor_warehouse_factor_value_revision_quality_lossless() {
        let record = universe_factor_run_real(
            "factor_warehouse_factor_value_revision_quality_lossless",
            "x = close; x",
            None,
            None,
        )
        .expect("real FactorRun owner record");
        record.provenance().validate().expect("owner provenance");
        assert_eq!(record.revision_chain().entries.len(), 1);
        assert_eq!(record.revision_chain().entries[0].sequence, 1);

        let encoded = serde_json::to_value(&record).expect("factor record encode");
        assert_eq!(encoded["format_version"], 2);
        assert!(encoded.get("revision_chain").is_none());
        assert!(encoded.get("quality_marks").is_none());
        assert_eq!(
            serde_json::from_value::<Vec<alfars_data::QualityMark>>(
                encoded["provenance"]["quality_marks"].clone(),
            )
            .expect("typed quality marks"),
            record.quality_marks()
        );

        let mut legacy = encoded.clone();
        legacy
            .as_object_mut()
            .expect("factor record object")
            .remove("format_version");
        legacy
            .as_object_mut()
            .expect("factor record object")
            .remove("provenance");
        assert!(
            FactorValueRecord::decode(
                &serde_json::to_string(&legacy).expect("legacy encode"),
                None,
            )
            .is_err(),
            "lossy pre-warehouse records must request recomputation"
        );

        let mut tampered = encoded;
        tampered["provenance"]["deterministic_fingerprint"] =
            serde_json::Value::String("0".repeat(64));
        assert!(
            FactorValueRecord::decode(
                &serde_json::to_string(&tampered).expect("tampered encode"),
                None,
            )
            .is_err()
        );
    }

    #[test]
    fn factor_warehouse_real_top4000_union_axis_gt4000() {
        let lake = alfars_data::legacy::research::universe::UniverseLake::from_config_root()
            .expect("real Tushare universe lake");
        let excludes = [
            "st".to_string(),
            "suspended".to_string(),
            "listed_lt:2y".to_string(),
        ];
        let mut union = std::collections::BTreeSet::new();
        for day in [3u8, 4, 5, 6, 7] {
            let members = lake
                .members(
                    "cap_top(4000)",
                    &excludes,
                    Date::from_civil(2024, 6, day).expect("real trading date"),
                )
                .expect("real daily top-4000 membership");
            assert_eq!(members.len(), 4000);
            union.extend(members);
        }
        assert!(
            union.len() > 4000,
            "the factor panel axis is the multi-date union, not one day's 4000 names"
        );
    }

    #[test]
    fn factor_run_universe_axis_union_mask_real_data() {
        // cr-066 anchor: the panel axis is the window UNION (a masked-out
        // day never drops the instrument from the axis); mask-timing
        // three-state — the pure-ts lookback computes over FULL history
        // (the re-entry day value is finite, derived from the non-member
        // day's close), while the published non-member cells are
        // NaN + NotInUniverse (output-stage member scoping).
        let anchor = "factor_run_universe_axis_union_mask_real_data";
        let alfars_data::testkit::TushareDailyFixture { symbols, .. } =
            alfars_data::testkit::tushare_daily_two_symbols_three_days(anchor);
        let mut axis = symbols.clone();
        axis.sort();
        let [a, b] = [axis[0].clone(), axis[1].clone()];
        // members: day1 {a}, day2 {b}, day3 {a,b}.  The published axis is
        // the union, while the complete factor matrix (values + missing
        // reasons) is shifted exactly once before downstream consumption.
        let mask = FactorUniverseMask {
            fingerprint: "n=3:h=anchor-union".to_string(),
            days: vec![
                "2024-06-12".to_string(),
                "2024-06-13".to_string(),
                "2024-06-14".to_string(),
            ],
            axis: axis.clone(),
            members: vec!["10".to_string(), "01".to_string(), "11".to_string()],
        };
        let record =
            universe_factor_run_real(anchor, "x = ts_delay(close, 1); x", Some(mask), None)
                .unwrap_or_else(|error| panic!("{anchor}: run failed: {error:?}"));
        // UNION axis: both instruments despite day2 masking `a` out.
        assert_eq!(record.instruments().len(), 2, "axis = window union");
        assert_eq!(record.dates().len(), 3);
        let col = |symbol: &str| {
            record
                .instruments()
                .iter()
                .position(|id| *id == alfars_data::storage::sources::stable_instrument_id(symbol))
                .unwrap_or_else(|| panic!("{anchor}: {symbol} not on the axis"))
        };
        let (ca, cb) = (col(&a), col(&b));
        // day1: upstream lag warm-up preserves that day's PIT universe mask.
        assert!(record.values()[0 * 2 + ca].is_none());
        assert_eq!(record.missing()[0 * 2 + ca].as_deref(), Some("Missing"));
        assert!(record.values()[0 * 2 + cb].is_none());
        assert_eq!(
            record.missing()[0 * 2 + cb].as_deref(),
            Some("NotInUniverse")
        );
        // day2: `a` is outside the target-day universe; `b` is a target-day
        // member but its lagged source cell was outside on day1.  Both are
        // therefore unavailable without a second downstream lag or repair.
        assert!(
            record.values()[1 * 2 + ca].is_none(),
            "non-member cell must be NaN even for a pure-ts expression"
        );
        assert_eq!(
            record.missing()[1 * 2 + ca].as_deref(),
            Some("NotInUniverse"),
            "non-member cells carry NotInUniverse, never generic Missing"
        );
        assert!(record.values()[1 * 2 + cb].is_none());
        assert_eq!(
            record.missing()[1 * 2 + cb].as_deref(),
            Some("NotInUniverse")
        );
        // day3 consumes day2's factor row: `a` remains unavailable because
        // it was outside on the signal day; `b` is finite.
        assert!(
            record.values()[2 * 2 + ca].is_none(),
            "re-entry execution day cannot fabricate a prior-day signal"
        );
        assert!(record.values()[2 * 2 + cb].is_some());
        // Override arm (§2.2-5): with a session set_universe filter set,
        // the per-run universe FULLY specifies this run — the axis stays
        // the complete union, never intersected with the filter.
        let filter = format!("symbol in ('{a}')");
        let overridden = universe_factor_run_real(
            anchor,
            "x = close; x",
            Some(FactorUniverseMask {
                fingerprint: "n=3:h=anchor-override".to_string(),
                days: vec![
                    "2024-06-12".to_string(),
                    "2024-06-13".to_string(),
                    "2024-06-14".to_string(),
                ],
                axis: axis.clone(),
                members: vec!["11".to_string(), "11".to_string(), "11".to_string()],
            }),
            Some(&filter),
        )
        .unwrap_or_else(|error| panic!("{anchor}: override run: {error:?}"));
        assert_eq!(
            overridden.instruments().len(),
            2,
            "override: axis = full union, session filter not intersected"
        );
    }

    #[test]
    fn factor_run_universe_fail_closed() {
        // cr-066 anchor: a universe reference without a materialized mask
        // is an explicit Err — fail-closed on the structural contract, the
        // session set_universe path must NOT silently take over.
        let anchor = "factor_run_universe_fail_closed";
        // Control arm: universe=None + mask=None keeps the pre-cr-066
        // declared-supply path green.
        universe_factor_run_real(anchor, "x = close; x", None, None)
            .unwrap_or_else(|error| panic!("{anchor}: mask-less control run: {error:?}"));
        // The fail-closed arm needs universe=Some with mask=None: build it
        // through the same fixture by hand.
        let alfars_data::testkit::TushareDailyFixture {
            env: assembled,
            source,
            table: _,
            factor_table,
            symbols,
            window,
            calendar: _,
            as_of,
        } = alfars_data::testkit::tushare_daily_two_symbols_three_days(anchor);
        let mut env = LabDataEnv::new(assembled);
        {
            let (name, dataset) = &factor_table;
            env.env
                .feed
                .sync(
                    &env.pool,
                    &source,
                    dataset,
                    SyncMode::FullBaseline,
                    Some(window),
                )
                .unwrap_or_else(|error| panic!("{anchor}: sync {name:?} failed: {error:?}"));
        }
        let refs = FactorDataRefs {
            direction: Some("long".to_string()),
            universe: Some("half-injected".to_string()),
            mask: None,
            selection: None,
            max_task_allocation_bytes: None,
            inputs: symbols
                .iter()
                .map(|symbol| FactorPoolInput {
                    pool: PoolRef {
                        dataset: factor_table.0.clone(),
                        instrument: symbol.clone(),
                        window: ("2024-06-12".to_string(), "2024-06-14".to_string()),
                        columns: vec!["close".to_string()],
                    },
                })
                .collect(),
        };
        let mut registry =
            FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
        let mut tags = FactorTagStore::new();
        let factor_artifact = run_factor_register(
            &[
                "x = close; x".to_string(),
                evidence_json(),
                "CN".to_string(),
                "[]".to_string(),
            ],
            &mut registry,
            &mut tags,
        )
        .unwrap_or_else(|error| panic!("{anchor}: register failed: {error:?}"));
        let clock = FrozenClock::new(Timestamp::from_micros(
            as_of.micros().checked_add(1).expect("successor instant"),
        ));
        let mut audit = AuditEngine::new(
            &clock,
            alfars_audit::SignerHandle::new(),
            StorageHandle::new(1),
        );
        let error = run_factor_run(
            &[
                factor_artifact["factor:".len()..].to_string(),
                "x = close; x".to_string(),
                "CN".to_string(),
                serde_json::to_string(&refs).expect("refs serialize"),
            ],
            &registry,
            Some(&mut env),
            &mut audit,
            &TaskId::new(format!("{anchor}-factor")),
            test_research_ctx(&clock),
        )
        .expect_err("universe reference without a mask must be an Err");
        assert!(
            format!("{error:?}").contains("materialized mask"),
            "err = {error:?}"
        );
    }

    #[test]
    fn factor_run_universe_mask_fingerprint_recorded() {
        // cr-066 anchor (M-7, I-46 lineage level): same union axis + same
        // day axis, different member bits => both records carry their mask
        // fingerprints AND the panel-version fingerprints differ (same
        // union / different mask are different panels — exclude=["st"] vs
        // exclude=[] over a window whose members' ST-days differ is the
        // production shape of exactly this).
        let anchor = "factor_run_universe_mask_fingerprint_recorded";
        let alfars_data::testkit::TushareDailyFixture { symbols, .. } =
            alfars_data::testkit::tushare_daily_two_symbols_three_days(anchor);
        let mut axis = symbols.clone();
        axis.sort();
        let days = vec![
            "2024-06-12".to_string(),
            "2024-06-13".to_string(),
            "2024-06-14".to_string(),
        ];
        let all_days = FactorUniverseMask {
            fingerprint: "n=3:h=fp-all-members".to_string(),
            days: days.clone(),
            axis: axis.clone(),
            members: vec!["11".to_string(), "11".to_string(), "11".to_string()],
        };
        let mid_masked = FactorUniverseMask {
            fingerprint: "n=3:h=fp-mid-masked".to_string(),
            days,
            axis,
            members: vec!["11".to_string(), "01".to_string(), "11".to_string()],
        };
        let all = universe_factor_run_real(anchor, "x = close; x", Some(all_days), None)
            .unwrap_or_else(|error| panic!("{anchor}: all-members run: {error:?}"));
        let mid = universe_factor_run_real(anchor, "x = close; x", Some(mid_masked), None)
            .unwrap_or_else(|error| panic!("{anchor}: mid-masked run: {error:?}"));
        // The mask fingerprint rides the record verbatim.
        assert_eq!(
            all.mask_fingerprint().as_deref(),
            Some("n=3:h=fp-all-members")
        );
        assert_eq!(
            mid.mask_fingerprint().as_deref(),
            Some("n=3:h=fp-mid-masked")
        );
        // Same union, different mask => different PanelVersion fingerprints.
        let universe_fp = |record: &FactorValueRecord| match &record.input_version().universe {
            Some(crate::records::StableUniverseVersion::ExplicitContract { fingerprint }) => {
                fingerprint.clone()
            }
            other => panic!("{anchor}: expected an explicit contract, got {other:?}"),
        };
        assert_ne!(universe_fp(&all), universe_fp(&mid));
    }

    struct RealMatrixFixture {
        record: MatrixScreenRecord,
        factor: FactorValueRecord,
        expected_close: Vec<f64>,
        expected_amount: Vec<f64>,
        expected_vwap: Vec<f64>,
        registry: alfars_data::DatasetRegistry,
    }

    fn real_matrix_screen_fixture(anchor: &str) -> RealMatrixFixture {
        let alfars_data::testkit::TushareDailyFixture {
            env: assembled,
            source,
            table: market_table,
            factor_table,
            symbols,
            window,
            calendar: _,
            as_of,
        } = alfars_data::testkit::tushare_daily_two_symbols_three_days(anchor);
        let mut env = LabDataEnv::new(assembled);
        {
            let (name, dataset) = &market_table;
            env.env
                .feed
                .sync(
                    &env.pool,
                    &source,
                    dataset,
                    SyncMode::FullBaseline,
                    Some(window),
                )
                .unwrap_or_else(|error| panic!("{anchor}: sync {name:?} failed: {error:?}"));
        }
        let start = Date::from_civil(2024, 6, 12).expect("valid real start");
        {
            let (name, dataset) = &factor_table;
            for end_day in [12, 13, 14] {
                let revision_window = DateRange::new(
                    start,
                    Date::from_civil(2024, 6, end_day).expect("valid real revision end"),
                )
                .expect("ordered real revision window");
                env.env
                    .feed
                    .sync(
                        &env.pool,
                        &source,
                        dataset,
                        SyncMode::FullBaseline,
                        Some(revision_window),
                    )
                    .unwrap_or_else(|error| {
                        panic!("{anchor}: revision sync {name:?} failed: {error:?}")
                    });
            }
        }

        let refs = FactorDataRefs {
            direction: Some("long".to_string()),
            universe: None,
            mask: None,
            selection: None,
            max_task_allocation_bytes: None,
            inputs: symbols
                .iter()
                .map(|symbol| FactorPoolInput {
                    pool: PoolRef {
                        dataset: factor_table.0.clone(),
                        instrument: symbol.clone(),
                        window: ("2024-06-12".to_string(), "2024-06-14".to_string()),
                        columns: vec!["close".to_string()],
                    },
                })
                .collect(),
        };
        let mut registry =
            FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
        let mut tags = FactorTagStore::new();
        let factor_artifact = run_factor_register(
            &[
                "x = close; x".to_string(),
                evidence_json(),
                "CN".to_string(),
                "[]".to_string(),
            ],
            &mut registry,
            &mut tags,
        )
        .unwrap_or_else(|error| panic!("{anchor}: factor register failed: {error:?}"));
        let clock = FrozenClock::new(Timestamp::from_micros(
            as_of
                .micros()
                .checked_add(1)
                .expect("real fixture as_of admits a successor instant"),
        ));
        let mut audit = AuditEngine::new(
            &clock,
            alfars_audit::SignerHandle::new(),
            StorageHandle::new(1),
        );
        let factor_run = run_factor_run(
            &[
                factor_artifact["factor:".len()..].to_string(),
                "x = close; x".to_string(),
                "CN".to_string(),
                serde_json::to_string(&refs).expect("pool refs serialize"),
            ],
            &registry,
            Some(&mut env),
            &mut audit,
            &TaskId::new(format!("{anchor}-factor")),
            test_research_ctx(&clock),
        )
        .unwrap_or_else(|error| panic!("{anchor}: FactorRun failed: {error:?}"));
        let factor = FactorValueRecord::decode(
            factor_run
                .strip_prefix("factorvalue:")
                .expect("FactorRun artifact prefix"),
            Some(&env.env.registry),
        )
        .unwrap_or_else(|error| panic!("{anchor}: factor V1 decode failed: {error:?}"));
        let weight_json = serde_json::json!({
            "schema_version": "matrix-weights.v1",
            "factor": &factor,
            "bins": 2,
        })
        .to_string();
        let market_request = serde_json::json!({
            "market": { "schema_version": "market-input-bindings.v1" }
        })
        .to_string();
        let zero_cost = serde_json::json!({
            "buy_fee": 0.0,
            "sell_fee": 0.0,
            "buy_slippage": 0.0,
            "sell_slippage": 0.0,
        })
        .to_string();
        let artifact = run_matrix_screen(
            &[
                weight_json,
                market_request,
                zero_cost,
                "Compound".to_string(),
                "1000000".to_string(),
                "0.000000000001".to_string(),
            ],
            &[],
            Some(&mut env),
            test_research_ctx(&clock),
        )
        .unwrap_or_else(|error| panic!("{anchor}: MatrixScreenRun failed: {error:?}"));
        let record = MatrixScreenRecord::decode(
            artifact
                .strip_prefix("matrixscreen:")
                .expect("MatrixScreen artifact prefix"),
            Some(&env.env.registry),
        )
        .unwrap_or_else(|error| panic!("{anchor}: matrix V1 decode failed: {error:?}"));

        let mut amount_by_symbol = std::collections::HashMap::new();
        let mut close_by_symbol = std::collections::HashMap::new();
        let mut vwap_by_symbol = std::collections::HashMap::new();
        for symbol in &record.instruments {
            let binding = env
                .env
                .market_input("CN", Frequency::D1)
                .unwrap_or_else(|error| panic!("{anchor}: market binding failed: {error:?}"));
            let dataset = env
                .env
                .registry
                .resolve(binding.dataset())
                .unwrap_or_else(|error| panic!("{anchor}: market dataset failed: {error:?}"));
            let slice = env
                .pool
                .slice(
                    &VisibilityCtx::Prod(alfars_core::time::ProdCtx),
                    &dataset,
                    alfars_data::storage::sources::stable_instrument_id(symbol),
                    window,
                    &[
                        FieldName::new("amount"),
                        FieldName::new("close"),
                        FieldName::new("vwap"),
                    ],
                )
                .unwrap_or_else(|error| panic!("{anchor}: amount slice failed: {error:?}"));
            let column = |name: &str| {
                slice
                    .columns
                    .iter()
                    .find(|(field, _)| field.as_str() == name)
                    .unwrap_or_else(|| panic!("{anchor}: {name} column is missing"))
                    .1
                    .clone()
            };
            amount_by_symbol.insert(symbol.clone(), column("amount"));
            close_by_symbol.insert(symbol.clone(), column("close"));
            vwap_by_symbol.insert(symbol.clone(), column("vwap"));
        }
        let mut expected_amount =
            Vec::with_capacity(record.market_panel.dates.len() * record.instruments.len());
        for row in 0..record.market_panel.dates.len() {
            for symbol in &record.instruments {
                expected_amount.push(amount_by_symbol[symbol][row]);
            }
        }
        let mut expected_close = Vec::with_capacity(expected_amount.len());
        for row in 0..record.market_panel.dates.len() {
            for symbol in &record.instruments {
                expected_close.push(close_by_symbol[symbol][row]);
            }
        }
        let mut expected_vwap = Vec::with_capacity(expected_amount.len());
        for row in 0..record.market_panel.dates.len() {
            for symbol in &record.instruments {
                expected_vwap.push(vwap_by_symbol[symbol][row]);
            }
        }
        let cells = record.market_panel.dates.len() * record.market_panel.instruments.len();
        let amount_channel = record
            .market_input_version
            .fields
            .iter()
            .position(|field| field == "amount")
            .expect("amount role is present");
        assert_eq!(
            record.market_panel.values[amount_channel * cells..(amount_channel + 1) * cells]
                .iter()
                .map(|value| value.expect("real amount is present").to_bits())
                .collect::<Vec<_>>(),
            expected_amount
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            "{anchor}: participation notional must remain raw canonical amount",
        );

        RealMatrixFixture {
            record,
            factor,
            expected_close,
            expected_amount,
            expected_vwap,
            registry: env.env.registry.clone(),
        }
    }

    #[test]
    fn matrix_screen_backward_adjusted_real_data() {
        let fixture = real_matrix_screen_fixture("matrix_screen_backward_adjusted_real_data");
        let record = &fixture.record;
        assert_eq!(record.market_roles.valuation, "close");
        assert_eq!(record.market_roles.execution, "vwap");
        assert_eq!(record.market_roles.participation_notional, "amount");
        assert_eq!(
            record.market_roles.price_basis,
            "research_backward_first_valid"
        );
        let cells = record.market_panel.dates.len() * record.market_panel.instruments.len();
        let close_channel = record
            .market_input_version
            .fields
            .iter()
            .position(|field| field == "close")
            .expect("close role is present");
        let vwap_channel = record
            .market_input_version
            .fields
            .iter()
            .position(|field| field == "vwap")
            .expect("vwap role is present");
        let instrument = record
            .instruments
            .iter()
            .position(|symbol| symbol == "000001.SZ")
            .expect("real ex-date instrument is present");
        let adjusted =
            &record.market_panel.values[close_channel * cells..(close_channel + 1) * cells];
        let adjusted_vwap =
            &record.market_panel.values[vwap_channel * cells..(vwap_channel + 1) * cells];
        let raw = &fixture.expected_close;
        assert_eq!(
            adjusted[instrument].expect("anchor close").to_bits(),
            raw[instrument].to_bits(),
            "first valid row is the backward-adjustment anchor",
        );
        assert!(
            (1..record.market_panel.dates.len()).any(|row| {
                let offset = row * record.market_panel.instruments.len() + instrument;
                adjusted[offset].expect("adjusted close").to_bits() != raw[offset].to_bits()
            }),
            "000001.SZ real ex-date window must change adjusted close after the anchor",
        );
        for offset in 0..cells {
            let adjusted_ratio = adjusted_vwap[offset].expect("adjusted vwap")
                / adjusted[offset].expect("adjusted close");
            let raw_ratio = fixture.expected_vwap[offset] / raw[offset];
            assert!(
                (adjusted_ratio - raw_ratio).abs() < 1e-12,
                "close and vwap must use the same real adjustment factor at offset {offset}",
            );
        }
    }

    #[test]
    fn matrix_participation_amount_basis_real_data() {
        let fixture = real_matrix_screen_fixture("matrix_participation_amount_basis_real_data");
        let record = &fixture.record;
        let diagnostics = record
            .diagnostics
            .as_ref()
            .expect("diagnostics are required");
        let hit = diagnostics
            .violations
            .iter()
            .find(|hit| hit.matrix == "layer:0" && hit.t == 1)
            .expect("tiny cap must flag the first executable layer trade after upstream lag");
        let layer = record.layer_weight_matrices[0]
            .to_panel_core()
            .expect("validated layer matrix");
        let instruments = record.market_panel.instruments.len();
        let expected = layer
            .channel_values(0)
            .expect("one layer channel")
            .iter()
            .skip(instruments)
            .take(instruments)
            .zip(fixture.expected_amount.iter().skip(instruments))
            .find_map(|(weight, amount)| {
                (weight.abs() > f64::EPSILON).then_some(weight.abs() * 1_000_000.0 / amount)
            })
            .expect("layer 0 has one real member");
        assert_eq!(hit.participation.to_bits(), expected.to_bits());
    }

    #[test]
    fn factor_screen_market_authority_independent_real_data() {
        let fixture =
            real_matrix_screen_fixture("factor_screen_market_authority_independent_real_data");
        let factor_datasets = fixture
            .record
            .factor_input_version
            .inputs
            .iter()
            .map(|input| input.version.dataset.as_str())
            .collect::<std::collections::BTreeSet<_>>();
        let market_datasets = fixture
            .record
            .market_input_version
            .inputs
            .iter()
            .map(|input| input.version.dataset.as_str())
            .collect::<std::collections::BTreeSet<_>>();
        assert!(factor_datasets.is_disjoint(&market_datasets));
        assert_eq!(market_datasets, ["stock_1d"].into_iter().collect(),);
    }

    #[test]
    fn panel_wire_roundtrip_real_data() {
        let fixture = real_matrix_screen_fixture("panel_wire_roundtrip_real_data");
        let core = fixture
            .factor
            .panel()
            .clone()
            .try_into_core()
            .expect("real factor panel wire must decode");
        assert_eq!(core.to_wire(), *fixture.factor.panel());
        let instruments = fixture.factor.instruments().len();
        assert!(
            fixture.factor.panel().missing[..instruments]
                .iter()
                .all(|reason| *reason == Some(MissingReason::Missing))
        );
        assert!(
            fixture.factor.panel().missing[instruments..]
                .iter()
                .all(Option::is_none)
        );
    }

    #[test]
    fn panel_version_wire_as_of_lineage_real_data() {
        let fixture = real_matrix_screen_fixture("panel_version_wire_as_of_lineage_real_data");
        let mut json = serde_json::to_value(&fixture.factor).expect("factor record serializes");
        let published = json["input_version"]["calendar"]["published_at_micros"]
            .as_u64()
            .expect("calendar publication timestamp");
        json["input_version"]["as_of_micros"] =
            serde_json::Value::from(published.saturating_sub(1));
        let encoded = serde_json::to_string(&json).expect("tampered record serializes");
        assert!(FactorValueRecord::decode(&encoded, Some(&fixture.registry)).is_err());
    }

    #[test]
    fn panel_version_wire_flat_predecessors_real_data() {
        let fixture = real_matrix_screen_fixture("panel_version_wire_flat_predecessors_real_data");
        for input in &fixture.factor.input_version().inputs {
            assert!(
                input.version.predecessors.len() >= 2,
                "three successive real windows must produce a flat predecessor chain",
            );
            assert!(
                input
                    .version
                    .predecessors
                    .windows(2)
                    .all(|pair| pair[0].created_at_micros >= pair[1].created_at_micros)
            );
        }
        let json = serde_json::to_value(fixture.factor.input_version())
            .expect("panel version wire serializes");
        assert!(json.to_string().contains("predecessors"));
        assert!(!json.to_string().contains("supersedes"));
    }

    #[test]
    fn panel_version_wire_universe_roundtrip_real_data() {
        let anchor = "panel_version_wire_universe_roundtrip_real_data";
        let alfars_data::testkit::TushareDailyFixture {
            mut env,
            source,
            table: _,
            factor_table,
            symbols,
            window,
            calendar,
            as_of,
        } = alfars_data::testkit::tushare_daily_two_symbols_three_days(anchor);
        let master = alfars_data::Master::new(&env.archive, &env.registry);
        let pool = env.pool(&master);
        {
            let (name, dataset) = &factor_table;
            env.feed
                .sync(
                    &pool,
                    &source,
                    dataset,
                    SyncMode::FullBaseline,
                    Some(window),
                )
                .unwrap_or_else(|error| panic!("{anchor}: sync {name:?} failed: {error:?}"));
        }
        let mut instruments = Vec::new();
        let inputs = symbols
            .iter()
            .map(|symbol| {
                let instrument = alfars_data::storage::sources::stable_instrument_id(symbol);
                instruments.push(instrument);
                PanelInput::new(factor_table.1, instrument, vec![FieldName::new("close")])
            })
            .collect::<Vec<_>>();
        instruments.sort();
        let spec = PanelSpec::try_new(
            &env.registry,
            &env.symbol_ids,
            "CN".to_string(),
            inputs,
            vec![FieldName::new("close")],
            window,
            as_of,
            Frequency::D1,
            Some(alfars_data::PoolContract {
                base: alfars_data::PoolBase::Explicit(instruments),
                include_delisted: false,
                permission_floor: alfars_data::Permission::Full,
                mask_fingerprint: None,
            }),
            alfars_data::Usage::Research,
            alfars_data::PanelPriceBasis::Raw,
        )
        .expect("real explicit-universe PanelSpec");
        let panel = pool
            .panel(
                &VisibilityCtx::Research(ResearchCtx::new(
                    ResearchCutoff::Instant(Timestamp::from_micros(
                        as_of
                            .micros()
                            .checked_add(1)
                            .expect("real fixture as_of admits a successor instant"),
                    )),
                    0,
                )),
                &calendar,
                &spec,
            )
            .expect("real explicit-universe Panel");
        let wire = StablePanelVersion::from_version(panel.version(), &env.registry)
            .expect("universe version wire");
        let decoded = wire
            .try_into_version(&panel.core().to_wire(), &env.registry)
            .expect("universe version roundtrip");
        assert_eq!(decoded, *panel.version());
        assert!(matches!(
            wire.universe,
            Some(crate::records::StableUniverseVersion::ExplicitContract { .. })
        ));
    }

    #[test]
    fn legacy_artifact_rejected() {
        let old_factor = serde_json::json!({
            "id": 1,
            "rows": [1],
            "instruments": [1],
            "values": [1.0],
            "missing": [null],
            "dataset": "retired",
            "data_version": "retired",
        })
        .to_string();
        assert!(FactorValueRecord::decode(&old_factor, None).is_err());
        let old_matrix = serde_json::json!({
            "nav": [[1, 1.0]],
            "returns": [0.0],
            "data_version": "retired",
            "exec_basis": "close",
        })
        .to_string();
        assert!(MatrixScreenRecord::decode(&old_matrix, None).is_err());
    }

    #[test]
    fn debt074_vwap_adjustment_applicability_real_data() {
        // The historical external applicability judgment remains recorded in
        // DEBT-074: this executable regression now uses the current real
        // Tushare source and the canonical Panel producer; missing data hard
        // fails through the shared fixture.
        matrix_screen_backward_adjusted_real_data();
    }

    #[test]
    fn matrix_screen_pool_ref_real_data() {
        matrix_screen_backward_adjusted_real_data();
    }

    /// cr-068: full real-data DiagRun chain fixture — FactorRun artifact +
    /// MatrixScreenRun artifact over the two-symbol three-day real fixture.
    struct DiagChainFixture {
        env: LabDataEnv,
        registry: FactorRegistry,
        clock: FrozenClock,
        factor_id: String,
        factor_artifact: String,
        matrix_artifact: String,
    }

    fn diag_chain_fixture(anchor: &str) -> DiagChainFixture {
        let alfars_data::testkit::TushareDailyFixture {
            env: assembled,
            source,
            table: market_table,
            factor_table,
            symbols,
            window,
            calendar: _,
            as_of,
        } = alfars_data::testkit::tushare_daily_two_symbols_three_days(anchor);
        let mut env = LabDataEnv::new(assembled);
        for (name, dataset) in [&market_table, &factor_table] {
            env.env
                .feed
                .sync(
                    &env.pool,
                    &source,
                    dataset,
                    SyncMode::FullBaseline,
                    Some(window),
                )
                .unwrap_or_else(|error| panic!("{anchor}: sync {name:?} failed: {error:?}"));
        }
        let refs = FactorDataRefs {
            direction: Some("long".to_string()),
            universe: None,
            mask: None,
            selection: None,
            max_task_allocation_bytes: None,
            inputs: symbols
                .iter()
                .map(|symbol| FactorPoolInput {
                    pool: PoolRef {
                        dataset: factor_table.0.clone(),
                        instrument: symbol.clone(),
                        window: ("2024-06-12".to_string(), "2024-06-14".to_string()),
                        columns: vec!["close".to_string()],
                    },
                })
                .collect(),
        };
        let mut registry =
            FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
        let mut tags = FactorTagStore::new();
        let factor_registered = run_factor_register(
            &[
                "x = close; x".to_string(),
                evidence_json(),
                "CN".to_string(),
                "[]".to_string(),
            ],
            &mut registry,
            &mut tags,
        )
        .unwrap_or_else(|error| panic!("{anchor}: factor register failed: {error:?}"));
        let factor_id = factor_registered["factor:".len()..].to_string();
        let clock = FrozenClock::new(Timestamp::from_micros(
            as_of
                .micros()
                .checked_add(1)
                .expect("real fixture as_of admits a successor instant"),
        ));
        let mut audit = AuditEngine::new(
            &clock,
            alfars_audit::SignerHandle::new(),
            StorageHandle::new(1),
        );
        let factor_artifact = run_factor_run(
            &[
                factor_id.clone(),
                "x = close; x".to_string(),
                "CN".to_string(),
                serde_json::to_string(&refs).expect("pool refs serialize"),
            ],
            &registry,
            Some(&mut env),
            &mut audit,
            &TaskId::new(format!("{anchor}-factor")),
            test_research_ctx(&clock),
        )
        .unwrap_or_else(|error| panic!("{anchor}: FactorRun failed: {error:?}"));
        let factor = FactorValueRecord::decode(
            factor_artifact
                .strip_prefix("factorvalue:")
                .expect("FactorRun artifact prefix"),
            Some(&env.env.registry),
        )
        .unwrap_or_else(|error| panic!("{anchor}: factor V1 decode failed: {error:?}"));
        let weight_json = serde_json::json!({
            "schema_version": "matrix-weights.v1",
            "factor": &factor,
            "bins": 2,
        })
        .to_string();
        let market_request = serde_json::json!({
            "market": { "schema_version": "market-input-bindings.v1" }
        })
        .to_string();
        let zero_cost = serde_json::json!({
            "buy_fee": 0.0,
            "sell_fee": 0.0,
            "buy_slippage": 0.0,
            "sell_slippage": 0.0,
        })
        .to_string();
        let matrix_artifact = run_matrix_screen(
            &[
                weight_json,
                market_request,
                zero_cost,
                "Compound".to_string(),
                "1000000".to_string(),
                "0.000000000001".to_string(),
            ],
            &[],
            Some(&mut env),
            test_research_ctx(&clock),
        )
        .unwrap_or_else(|error| panic!("{anchor}: MatrixScreenRun failed: {error:?}"));
        DiagChainFixture {
            env,
            registry,
            clock,
            factor_id,
            factor_artifact,
            matrix_artifact,
        }
    }

    #[test]
    fn diag_run_factor_panel_real_data_chain() {
        // cr-068 (I-19): DiagRun without a screen artifact — the factor
        // panel comes from the FactorRun dependency, the T+1 return panel is
        // assembled through the same [[data.market_inputs]] binding. The
        // report carries a real per-day IC series.
        let anchor = "diag_run_factor_panel_real_data_chain";
        let mut fixture = diag_chain_fixture(anchor);
        let artifact = run_diag(
            std::slice::from_ref(&fixture.factor_id),
            std::slice::from_ref(&fixture.factor_artifact),
            &fixture.registry,
            &fixture.clock,
            Some(&mut fixture.env),
            Some(test_research_ctx(&fixture.clock)),
        )
        .unwrap_or_else(|error| panic!("{anchor}: DiagRun failed: {error:?}"));
        let json = artifact
            .strip_prefix("diag:")
            .expect("diag artifact prefix");
        let v: serde_json::Value =
            serde_json::from_str(json).unwrap_or_else(|e| panic!("{anchor}: json: {e}"));
        assert!(v["ic"].is_f64(), "ic present: {json}");
        let series = v["ic_series"].as_array().expect("ic_series array");
        assert!(!series.is_empty(), "per-day IC series non-empty: {json}");
        assert!(
            v["sample_size"].as_u64().expect("sample_size") > 0,
            "real pairs measured"
        );
        assert!(
            v["screen"].is_null(),
            "IC-only report has no screen section"
        );
        // The retired flat-array envelope is rejected with a named error.
        let error = run_diag(
            &[
                fixture.factor_id.clone(),
                "[1.0, 2.0]".to_string(),
                "[0.1, 0.2]".to_string(),
            ],
            std::slice::from_ref(&fixture.factor_artifact),
            &fixture.registry,
            &fixture.clock,
            Some(&mut fixture.env),
            Some(test_research_ctx(&fixture.clock)),
        )
        .expect_err("retired flat-array envelope must be rejected");
        assert!(
            format!("{error:?}").contains("retired (cr-068"),
            "err = {error:?}"
        );
    }

    #[test]
    fn diag_run_screen_section_real_data_chain() {
        // cr-068 (I-20~I-22): DiagRun with the MatrixScreenRun dependency —
        // the screen section consumes the T1 product (layers passthrough),
        // the benchmark/excess/projections are measured, and the market
        // panel is the screen's own canonical binding (not re-assembled).
        let anchor = "diag_run_screen_section_real_data_chain";
        let mut fixture = diag_chain_fixture(anchor);
        let artifact = run_diag(
            std::slice::from_ref(&fixture.factor_id),
            &[
                fixture.factor_artifact.clone(),
                fixture.matrix_artifact.clone(),
            ],
            &fixture.registry,
            &fixture.clock,
            Some(&mut fixture.env),
            Some(test_research_ctx(&fixture.clock)),
        )
        .unwrap_or_else(|error| panic!("{anchor}: DiagRun failed: {error:?}"));
        let json = artifact
            .strip_prefix("diag:")
            .expect("diag artifact prefix");
        let v: serde_json::Value =
            serde_json::from_str(json).unwrap_or_else(|e| panic!("{anchor}: json: {e}"));
        assert!(v["ic"].is_f64(), "ic present: {json}");
        let screen = &v["screen"];
        assert!(screen.is_object(), "screen section present: {json}");
        assert_eq!(
            screen["layers"].as_array().expect("layers array").len(),
            2,
            "qcut(2) layers pass through"
        );
        assert!(
            screen["monotonicity"].is_f64(),
            "monotonicity measured: {json}"
        );
        assert!(
            screen["freeze_events"].is_array(),
            "freeze trail enumerable: {json}"
        );
        // Missing the FactorRun dependency is a named fail-closed error.
        let error = run_diag(
            std::slice::from_ref(&fixture.factor_id),
            &[],
            &fixture.registry,
            &fixture.clock,
            Some(&mut fixture.env),
            Some(test_research_ctx(&fixture.clock)),
        )
        .expect_err("missing FactorRun dependency must fail closed");
        assert!(
            format!("{error:?}").contains("FactorRun dependency"),
            "err = {error:?}"
        );
    }

    fn strict_factor_products_real_data_for_expression(
        include_prefilter: bool,
        expression_source: &str,
        final_holdout_indices: (usize, usize),
        expanding: bool,
        exchange: Option<bool>,
    ) -> (
        FactorValueRecord,
        crate::records::FactorBacktestRecord,
        alfars_diag::StrictFactorTestReport,
        alfars_diag::StrictFactorTestBinding,
        Option<MatrixScreenRecord>,
        alfars_data::DatasetRegistry,
        alfars_expr::legacy::factor_warehouse::FactorReleaseInput,
        OperatorRegistry,
    ) {
        strict_factor_products_real_data_source(
            include_prefilter,
            expression_source,
            final_holdout_indices,
            expanding,
            exchange,
            false,
        )
    }

    fn strict_factor_products_real_data_source(
        include_prefilter: bool,
        expression_source: &str,
        final_holdout_indices: (usize, usize),
        expanding: bool,
        exchange: Option<bool>,
        staged: bool,
    ) -> (
        FactorValueRecord,
        crate::records::FactorBacktestRecord,
        alfars_diag::StrictFactorTestReport,
        alfars_diag::StrictFactorTestBinding,
        Option<MatrixScreenRecord>,
        alfars_data::DatasetRegistry,
        alfars_expr::legacy::factor_warehouse::FactorReleaseInput,
        OperatorRegistry,
    ) {
        strict_factor_products_real_data_source_inner(
            include_prefilter,
            expression_source,
            final_holdout_indices,
            expanding,
            exchange,
            staged,
            false,
        )
    }

    fn strict_factor_products_real_data_source_inner(
        include_prefilter: bool,
        expression_source: &str,
        final_holdout_indices: (usize, usize),
        expanding: bool,
        exchange: Option<bool>,
        staged: bool,
        typed_parity: bool,
    ) -> (
        FactorValueRecord,
        crate::records::FactorBacktestRecord,
        alfars_diag::StrictFactorTestReport,
        alfars_diag::StrictFactorTestBinding,
        Option<MatrixScreenRecord>,
        alfars_data::DatasetRegistry,
        alfars_expr::legacy::factor_warehouse::FactorReleaseInput,
        OperatorRegistry,
    ) {
        let anchor = "factor_backtest_run_signed_t2_real_data";
        let (start, end, selected_symbols) = if staged {
            (
                Date::from_civil(2011, 1, 4).unwrap(),
                Date::from_civil(2011, 9, 2).unwrap(),
                vec![
                    "600631.SH",
                    "600827.SH",
                    "000001.SZ",
                    "600000.SH",
                    "600036.SH",
                    "601398.SH",
                ],
            )
        } else {
            match exchange {
                None => (
                    Date::from_civil(2024, 6, 3).unwrap(),
                    Date::from_civil(2024, 6, 21).unwrap(),
                    vec!["000001.SZ", "000002.SZ"],
                ),
                Some(false) => (
                    Date::from_civil(2014, 12, 8).unwrap(),
                    Date::from_civil(2015, 1, 27).unwrap(),
                    vec![
                        "000562.SZ",
                        "000166.SZ",
                        "000001.SZ",
                        "600000.SH",
                        "600036.SH",
                        "601398.SH",
                    ],
                ),
                Some(true) => (
                    Date::from_civil(2015, 4, 1).unwrap(),
                    Date::from_civil(2015, 12, 31).unwrap(),
                    vec![
                        "000024.SZ",
                        "001979.SZ",
                        "000001.SZ",
                        "600000.SH",
                        "600036.SH",
                        "601398.SH",
                    ],
                ),
            }
        };
        let alfars_data::testkit::TushareDailyFixture {
            env: assembled,
            source,
            table: market_table,
            factor_table,
            symbols,
            window,
            calendar,
            as_of,
        } = alfars_data::testkit::tushare_daily_symbols_window(
            anchor,
            start,
            end,
            None,
            &selected_symbols,
        );
        let dates = calendar.semantics().trading_days_in(window);
        assert!(dates.len() >= 11, "{anchor}: chronological axis too short");
        let mut env = LabDataEnv::new(assembled);
        let synced_window = DateRange::new(
            start,
            if exchange.is_some() {
                end
            } else {
                Date::from_civil(2024, 6, 25).expect("valid label tail end")
            },
        )
        .expect("ordered sync window");
        for (name, dataset) in [&market_table, &factor_table] {
            env.env
                .feed
                .sync(
                    &env.pool,
                    &source,
                    dataset,
                    SyncMode::FullBaseline,
                    Some(synced_window),
                )
                .unwrap_or_else(|error| panic!("{anchor}: sync {name:?}: {error:?}"));
        }
        let day = |value: Date| value.as_naive().format("%Y-%m-%d").to_string();
        let mask_days = dates
            .iter()
            .map(|date| day(date.date()))
            .collect::<Vec<_>>();
        let mask_members = if exchange.is_some() {
            // This test's explicit universe consists of names with an actual
            // close observation. In particular, do not declare an unlisted
            // merger successor a historical member before it has data.
            let mut axis = symbols
                .iter()
                .map(|s| alfars_data::storage::sources::stable_instrument_id(s))
                .collect::<Vec<_>>();
            axis.sort();
            let visibility = alfars_core::time::ResearchCtx::new(
                alfars_core::time::ResearchCutoff::Instant(as_of),
                1,
            );
            let observed = factor_market_role(
                &mut env,
                &calendar,
                visibility,
                &dates,
                &axis,
                "close",
                PanelPriceBasis::Raw,
                None,
                "test-observed-close-membership",
                64 * 1024 * 1024,
            )
            .unwrap();
            let raw = observed.core.channel_values(0).unwrap();
            (0..dates.len())
                .map(|t| {
                    symbols
                        .iter()
                        .map(|s| {
                            let i = axis
                                .binary_search(
                                    &alfars_data::storage::sources::stable_instrument_id(s),
                                )
                                .unwrap();
                            if raw[t * axis.len() + i].is_finite() {
                                '1'
                            } else {
                                '0'
                            }
                        })
                        .collect()
                })
                .collect()
        } else {
            vec!["1".repeat(symbols.len()); mask_days.len()]
        };
        let mask_payload = serde_json::to_vec(&(&mask_days, &symbols, &mask_members))
            .expect("explicit participation payload");
        let mask_fingerprint = format!("{:x}", sha2::Sha256::digest(&mask_payload));
        let refs = FactorDataRefs {
            direction: Some("long".into()),
            universe: None,
            mask: Some(FactorUniverseMask {
                fingerprint: mask_fingerprint.clone(),
                days: mask_days,
                axis: symbols.clone(),
                members: mask_members,
            }),
            selection: None,
            max_task_allocation_bytes: None,
            inputs: symbols
                .iter()
                .map(|symbol| FactorPoolInput {
                    pool: PoolRef {
                        dataset: factor_table.0.clone(),
                        instrument: symbol.clone(),
                        window: (day(start), day(end)),
                        columns: vec!["close".into()],
                    },
                })
                .collect(),
        };
        let mut registry =
            FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
        let operators = OperatorRegistry::platform();
        let expression = alfars_expr::parse_checked_program(expression_source, &operators)
            .expect("stable factor expression")
            .into_normalized();
        let contract = FactorContract {
            id: alfars_contracts::domain_ids::expr::FactorId::unassigned(),
            output_freq: expression.output_freq(),
            operator_refs: expression.operators(),
            expression,
            market_params: MarketParamsDecl {
                markets: vec![MarketParams {
                    market: "CN".into(),
                    params: Vec::new(),
                    version: "cn-equity-daily".into(),
                }],
            },
            coverage: CoverageDecl {
                covered_range: None,
                min_coverage: 0.0,
                expected_missing_ratio: 0.0,
                changes_watch: true,
            },
            premise: PremiseDecl {
                premises: Vec::new(),
            },
            dependencies: Vec::new(),
            cs_pipeline: None,
        };
        let definition =
            alfars_expr::legacy::factor_warehouse::FactorDefinition::derive(&contract, &operators)
                .expect("stable factor definition");
        let release_universe = PoolContract {
            base: PoolBase::Explicit(
                symbols
                    .iter()
                    .map(|symbol| alfars_data::storage::sources::stable_instrument_id(symbol))
                    .collect(),
            ),
            include_delisted: false,
            permission_floor: Permission::Full,
            mask_fingerprint: Some(mask_fingerprint),
        };
        let release = alfars_expr::legacy::factor_warehouse::FactorRelease::derive(
            &definition,
            &contract,
            alfars_expr::legacy::factor_warehouse::UniverseSelectionDecl::from_explicit_selection(
                &env.pool
                    .resolve_explicit_selection(&release_universe)
                    .expect("Data-owned explicit-universe selection"),
            )
            .expect("stable explicit-universe declaration"),
            alfars_contracts::domain_ids::expr::FactorDirection::Long,
            Vec::new(),
            GateEvidence {
                definition_doc: "Phase One immutable owner input".into(),
                inspection_report: "strict factor report".into(),
                code_id: alfars_core::provenance::git_hash().into(),
                dependency_data: vec![DatasetHandle::new(1)],
                version: "phase-one-owner-1".into(),
                author: "alfars".into(),
            },
            1,
            None,
            None,
        )
        .expect("stable factor release");
        let stable_input = alfars_expr::legacy::factor_warehouse::FactorReleaseInput {
            contract,
            definition,
            release,
        };
        let factor_id = registry
            .reserve_stable(stable_input.clone(), &operators)
            .expect("stable identity reservation")
            .as_u64()
            .to_string();
        let clock = FrozenClock::new(Timestamp::from_micros(
            as_of.micros().checked_add(1).expect("successor instant"),
        ));
        let mut audit = AuditEngine::new(
            &clock,
            alfars_audit::SignerHandle::new(),
            StorageHandle::new(1),
        );
        let factor_artifact = run_factor_run(
            &[
                factor_id.clone(),
                expression_source.to_string(),
                "CN".into(),
                serde_json::to_string(&refs).expect("refs encode"),
            ],
            &registry,
            Some(&mut env),
            &mut audit,
            &TaskId::new(format!("{anchor}-factor")),
            test_research_ctx(&clock),
        )
        .expect("FactorRun");
        let factor = FactorValueRecord::decode(
            factor_artifact
                .strip_prefix("factorvalue:")
                .expect("prefix"),
            Some(&env.env.registry),
        )
        .expect("factor decode");
        let range = |a: usize, b: usize| FactorDateRange {
            start: dates[a],
            end: dates[b],
        };
        let share_exchange = exchange.map(|_| {
            let config = alfars_data::load_config(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(if staged {
                    "assets/rules/share-exchange/catalog-v2.toml"
                } else {
                    "assets/rules/share-exchange/catalog.toml"
                }),
            )
            .unwrap();
            alfars_data::assemble(&config)
                .unwrap()
                .share_exchange_snapshot(
                    if staged {
                        "cn_public_share_exchange_v2"
                    } else {
                        "cn_public_share_exchange_v1"
                    },
                    &research_share_exchange_query(test_research_ctx(&clock))
                        .unwrap()
                        .1,
                    16 * 1024 * 1024,
                )
                .unwrap()
        });
        let spec = FactorBacktestSpec {
            schema_version: if staged {
                "factor-backtest-spec.v3"
            } else if share_exchange.is_some() {
                "factor-backtest-spec.v2"
            } else {
                "factor-backtest-spec.v1"
            }
            .into(),
            share_exchange,
            expected_factor_id: factor_id,
            expected_base_factor_key: registry
                .get(&registry.resolve_u64(factor.id()).expect("reserved id"))
                .expect("contract")
                .expression
                .key()
                .0,
            expected_market: "CN".into(),
            expected_direction: FactorDirection::Long,
            bins: 2,
            engine: super::super::records::FactorBacktestEngine::CpuSerialT2,
            exposure: alfars_executor::legacy::serial_matrix::SerialExposureDecl::SignedFactor {
                caliber: alfars_executor::legacy::serial_matrix::FixedBooksizeAdditive {
                    booksize: 1_000_000.0,
                },
                participation_caliber:
                    alfars_executor::legacy::serial_matrix::ParticipationCaliber::ResearchAdjustedNotionalOverRawCnyAmount,
            },
            lag: alfars_executor::legacy::serial_matrix::FactorLag::OneSession,
            order_execution_model: alfars_executor::legacy::serial_matrix::OrderExecutionModel {
                benchmark: alfars_executor::legacy::serial_matrix::ExecutionBenchmark::CanonicalDailyVwap,
                sizing: alfars_executor::legacy::serial_matrix::SizingPolicy::ContinuousSizing,
            },
            trading_constraints: alfars_executor::legacy::serial_matrix::TradingConstraints::strict_factor(),
            schedule: alfars_executor::RebalanceSchedule::Daily,
            formation_policy:
                alfars_expr::legacy::qcut::FactorFormationPolicy::LeadingUnavailablePrefixThenFail,
            price_coordinate:
                super::super::records::FactorResearchPriceCoordinate::BackwardAdjustedFirstValid,
            cost_profile: alfars_executor::FactorCostProfile::AlphaBaseline,
            capacity_booksize: 1_000_000.0,
            participation_cap: 0.05,
            max_task_allocation_bytes: 1_000_000_000,
            evaluation_plan: super::super::records::ChronologicalEvaluationPlan {
                folds: if expanding {
                    vec![
                        super::super::records::ChronologicalFold {
                            train: range(0, 1),
                            validation: range(4, 5),
                        },
                        super::super::records::ChronologicalFold {
                            train: range(0, 5),
                            validation: range(6, 7),
                        },
                    ]
                } else {
                    vec![super::super::records::ChronologicalFold {
                        train: range(0, 1),
                        validation: range(4, 5),
                    }]
                },
                final_holdout: range(final_holdout_indices.0, final_holdout_indices.1),
            },
        };
        let artifact = run_factor_backtest(
            &[serde_json::to_string(&spec).expect("spec encode")],
            std::slice::from_ref(&factor_artifact),
            &registry,
            Some(&mut env),
            test_research_ctx(&clock),
        )
        .unwrap_or_else(|error| panic!("{anchor}: {error:?}"));
        let record =
            FactorBacktestRecord::decode(artifact.strip_prefix("factorbacktest:").expect("prefix"))
                .expect("record decode");
        if typed_parity {
            let typed = assemble_factor_backtest_record(
                &[serde_json::to_string(&spec).expect("spec encode")],
                std::slice::from_ref(&factor_artifact),
                &registry,
                Some(&mut env),
                test_research_ctx(&clock),
            )
            .expect("typed T2 assembly");
            typed.verify_owner_integrity().expect("typed T2 owner");
            assert_eq!(typed, record);
            assert_eq!(
                typed.encode().unwrap(),
                artifact.strip_prefix("factorbacktest:").unwrap(),
            );
            typed.assert_legacy_fingerprint_equivalence();
            assert_eq!(
                typed.state.payload_fingerprint,
                typed.state.legacy_payload_fingerprint_for_test().unwrap(),
            );
            assert_eq!(
                typed.result.annualization.payload_fingerprint,
                typed
                    .result
                    .annualization
                    .legacy_payload_fingerprint_for_test()
                    .unwrap(),
            );
            assert_eq!(
                typed.qcut_labels.payload_fingerprint,
                typed
                    .qcut_labels
                    .legacy_payload_fingerprint_for_test()
                    .unwrap(),
            );
            assert_eq!(
                typed.long_short_weights.payload_fingerprint,
                typed
                    .long_short_weights
                    .legacy_payload_fingerprint_for_test()
                    .unwrap(),
            );
            let label_budget = typed
                .resource_plan
                .allocations
                .iter()
                .find(|allocation| allocation.stage == FactorAllocationStage::PositionReturnPanel)
                .unwrap()
                .allocation_budget_bytes;
            let label_source = assemble_factor_label_source(
                &mut env,
                &factor,
                label_budget,
                test_research_ctx(&clock),
            )
            .unwrap();
            assert_eq!(
                label_source.payload_fingerprint,
                label_source.legacy_payload_fingerprint_for_test().unwrap(),
            );
        }
        assert_eq!(
            record.result.semantics_version,
            if staged {
                "serial-signed-factor-share-exchange.v2"
            } else if exchange.is_some() {
                "serial-signed-factor-share-exchange.v1"
            } else {
                "serial-signed-factor.v1"
            }
        );
        assert!(record.evaluation.within_run_non_overlap);
        for (pnl, ret) in record.result.net_pnl.iter().zip(&record.result.returns) {
            assert_eq!(
                (*pnl / record.return_caliber.booksize).to_bits(),
                ret.to_bits()
            );
        }
        let mut tampered = record.clone();
        tampered.result.returns[2] += 1.0e-6;
        assert!(tampered.encode().is_err());

        let matrix = if include_prefilter {
            let weight_json = serde_json::json!({
                "schema_version": "matrix-weights.v1",
                "factor": &factor,
                "bins": record.config.bins,
            })
            .to_string();
            let market_request = serde_json::json!({
                "market": { "schema_version": "market-input-bindings.v1" }
            })
            .to_string();
            let costs = serde_json::to_string(&record.config.cost_profile.resolve())
                .expect("T1 costs encode");
            let matrix_artifact = run_matrix_screen(
                &[
                    weight_json,
                    market_request,
                    costs,
                    "Additive".into(),
                    "1000000".into(),
                    "0.05".into(),
                ],
                std::slice::from_ref(&artifact),
                Some(&mut env),
                test_research_ctx(&clock),
            )
            .expect("shared T1 screen");
            let matrix_record = MatrixScreenRecord::decode(
                matrix_artifact
                    .strip_prefix("matrixscreen:")
                    .expect("matrix prefix"),
                Some(&env.env.registry),
            )
            .expect("matrix decode");
            let mut foreign = matrix_record.clone();
            foreign
                .weight_provenance
                .factor_instance
                .push_str("-foreign");
            for matrix in foreign
                .layer_weight_matrices
                .iter_mut()
                .chain(std::iter::once(&mut foreign.long_short_weight_matrix))
            {
                matrix.factor_fingerprint.push_str("-foreign");
                matrix.payload_fingerprint = matrix
                    .computed_payload_fingerprint()
                    .expect("foreign matrix fingerprint");
            }
            foreign.long_short_weight_fingerprint =
                foreign.long_short_weight_matrix.payload_fingerprint.clone();
            foreign.deterministic_fingerprint = foreign
                .computed_fingerprint()
                .expect("foreign screen fingerprint");
            let foreign_artifact = format!(
                "matrixscreen:{}",
                serde_json::to_string(&foreign).expect("foreign screen encode")
            );
            let foreign_result = run_diag(
                &[record.factor_id.clone(), "1".into()],
                &[factor_artifact.clone(), artifact.clone(), foreign_artifact],
                &registry,
                &clock,
                Some(&mut env),
                Some(test_research_ctx(&clock)),
            );
            assert!(
                foreign_result.is_err(),
                "Diag must reject a self-consistent prefilter from another factor instance"
            );
            Some((matrix_record, matrix_artifact))
        } else {
            None
        };
        let mut diag_dependencies = vec![factor_artifact, artifact];
        if let Some((_, matrix_artifact)) = &matrix {
            diag_dependencies.push(matrix_artifact.clone());
        }
        let diag_artifact = run_diag(
            &[record.factor_id.clone(), "1".into()],
            &diag_dependencies,
            &registry,
            &clock,
            Some(&mut env),
            Some(test_research_ctx(&clock)),
        )
        .unwrap_or_else(|error| panic!("{anchor}: strict DiagRun: {error:?}"));
        let output = alfars_diag::StrictFactorTestOutput::decode(
            diag_artifact.strip_prefix("diag:").expect("diag prefix"),
        )
        .expect("strict factor output decode");
        let report = output.report;
        let binding = output.binding;
        if typed_parity {
            assert_eq!(
                report.deterministic_fingerprint,
                report.legacy_fingerprint_for_test().unwrap(),
            );
            println!(
                "NAMED_T2_HASH_PARITY source={exchange:?} staged={staged} record={} strict_report={}",
                record.deterministic_fingerprint, report.deterministic_fingerprint,
            );
        }
        assert_eq!(report.format_version, 1);
        assert_eq!(report.semantics, "strict-signed-factor-test");
        assert!(matches!(
            report.multiple_testing,
            alfars_diag::EvidenceState::NotEvaluated {
                owner: alfars_diag::EvidenceOwner::Warehouse,
                ..
            }
        ));
        assert!(matches!(
            report.economics,
            alfars_diag::EvidenceState::Evaluated { .. }
        ));
        (
            factor,
            record,
            report,
            binding,
            matrix.map(|(record, _)| record),
            env.env.registry.clone(),
            stable_input,
            operators,
        )
    }

    #[test]
    fn named_mine_bounded_t2_real() {
        for (exchange, staged) in [(None, false), (Some(false), false), (Some(false), true)] {
            let (_, record, _, _, _, _, _, _) = strict_factor_products_real_data_source_inner(
                false,
                "x = close; x",
                (8, 12),
                false,
                exchange,
                staged,
                true,
            );
            assert!(record.stable_release_id.is_some());
            assert!(record.stable_evaluation_id.is_some());
            record.assert_legacy_fingerprint_equivalence();
            // The same genuine financial observations exercise the legacy
            // omission shape; optional identity fields are not market data.
            let mut legacy_binding = record;
            legacy_binding.stable_release_id = None;
            legacy_binding.stable_evaluation_id = None;
            legacy_binding.deterministic_fingerprint =
                legacy_binding.computed_fingerprint().unwrap();
            legacy_binding.verify_owner_integrity().unwrap();
            legacy_binding.assert_legacy_fingerprint_equivalence();
        }
    }

    #[test]
    fn on_demand_chunk_ranges_cover_window() {
        let days: Vec<Date> = (0..45).map(|i| Date::from_days(19_000 + i)).collect();
        let whole = DateRange::new(days[0], *days.last().unwrap()).unwrap();
        let chunks = chunk_trading_days(&days, 20, whole);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].start, days[0]);
        assert_eq!(chunks[0].end, days[19]);
        assert_eq!(chunks[1].start, days[20]);
        assert_eq!(chunks[1].end, days[39]);
        assert_eq!(chunks[2].start, days[40]);
        assert_eq!(chunks[2].end, days[44]);
        assert_eq!(chunk_trading_days(&days[..7], 20, whole), vec![whole]);
        assert_eq!(chunk_trading_days(&[], 20, whole), vec![whole]);
    }

    #[test]
    fn data_stage_charge_and_daily_listing_are_planned_and_rejected() {
        let cap = 8_000_000_000_u64;
        let data_bytes = 6_000_000_000_u64;
        let base = factor_allocation_plan(300, 323, cap).unwrap();
        let charged =
            factor_allocation_plan_with_code_history(300, 323, data_bytes, cap, None, None)
                .unwrap();
        assert_eq!(
            charged.existing_peak_bytes,
            base.existing_peak_bytes + data_bytes,
            "Data/Pool retention is charged into existing_peak_bytes"
        );
        let state = |plan: &FactorBacktestResourcePlan| {
            plan.allocations
                .iter()
                .find(|allocation| allocation.stage == FactorAllocationStage::DailyTradableState)
                .unwrap()
                .requested_capacity_bytes
        };
        let listing_bytes = 73_000_000_u64;
        let mut adjusted = charged.clone();
        add_daily_state_listing_bytes(&mut adjusted, listing_bytes).unwrap();
        assert_eq!(
            state(&adjusted),
            state(&charged) + listing_bytes,
            "the fixed stock_basic listing bound funds the daily state stage"
        );
        assert_eq!(
            adjusted.planned_peak_bytes,
            charged.planned_peak_bytes + listing_bytes
        );
        let mut too_large = charged.clone();
        let err = add_daily_state_listing_bytes(&mut too_large, cap).unwrap_err();
        assert!(
            matches!(err, LabError::ResourceLimit { .. }) && format!("{err:?}").contains("listing"),
            "an unfunded listing fails closed before execution: {err:?}"
        );
        let err =
            factor_allocation_plan_with_code_history(300, 323, cap, cap, None, None).unwrap_err();
        assert!(
            matches!(err, LabError::ResourceLimit { .. }),
            "a Data charge at the cap must be rejected: {err:?}"
        );
    }

    #[test]
    fn factor_backtest_retained_input_cap_join() {
        for source in [None, Some(false)] {
            let (_, mut record, _, _, _, _, _, _) = strict_factor_products_real_data_for_expression(
                false,
                "x = close; x",
                (8, 12),
                false,
                source,
            );
            let cap = record.config.max_task_allocation_bytes;
            let original = record.resource_plan.clone();
            // The assembled plan now charges the retained Data/Pool peak into
            // `existing_peak_bytes` and the fixed stock_basic listing bound
            // into the daily tradable-state stage. Rebuild that same assembly
            // from its two extracted charges so the retained-input join below
            // is compared against the actual accounting, not the legacy
            // D*N-only plan.
            let dates = record.dates.len();
            let instruments = record.instruments.len();
            let context = record.factor_input_version.security_code_history.as_ref();
            let bare = factor_allocation_plan_with_code_history(
                dates,
                instruments,
                0,
                cap,
                record.config.share_exchange.as_ref(),
                context,
            )
            .unwrap();
            let data_peak = original
                .existing_peak_bytes
                .checked_sub(bare.existing_peak_bytes)
                .expect("Data peak is charged into existing_peak_bytes");
            let state_stage = |plan: &FactorBacktestResourcePlan| {
                plan.allocations
                    .iter()
                    .find(|allocation| {
                        allocation.stage == FactorAllocationStage::DailyTradableState
                    })
                    .unwrap()
                    .requested_capacity_bytes
            };
            let listing = state_stage(&original)
                .checked_sub(state_stage(&bare))
                .expect("listing bound is charged into the daily state stage");
            let mut expected = factor_allocation_plan_with_code_history(
                dates,
                instruments,
                data_peak,
                cap,
                record.config.share_exchange.as_ref(),
                context,
            )
            .unwrap();
            add_daily_state_listing_bytes(&mut expected, listing).unwrap();
            assert_eq!(
                original, expected,
                "assembly charges exactly the retained Data peak plus the fixed listing bound"
            );
            let retained = 1024;
            record.resource_plan = factor_allocation_plan_with_code_history(
                dates,
                instruments,
                data_peak + retained,
                cap,
                record.config.share_exchange.as_ref(),
                context,
            )
            .unwrap();
            add_daily_state_listing_bytes(&mut record.resource_plan, listing).unwrap();
            assert_eq!(record.resource_plan.max_task_allocation_bytes, cap);
            assert_eq!(
                record.resource_plan.planned_peak_bytes,
                original.planned_peak_bytes + retained
            );
            assert_eq!(record.resource_plan.new_peak_bytes, original.new_peak_bytes);
            for (old, new) in original
                .allocations
                .iter()
                .zip(&record.resource_plan.allocations)
            {
                assert_eq!(old.allocation_budget_bytes, new.allocation_budget_bytes);
                assert_eq!(
                    new.retained_before_bytes,
                    old.retained_before_bytes + retained
                );
            }
            record.deterministic_fingerprint = record.computed_fingerprint().unwrap();
            assert_eq!(
                FactorBacktestRecord::decode(&record.encode().unwrap()).unwrap(),
                record
            );
            assert!(
                factor_allocation_plan_with_code_history(
                    dates,
                    instruments,
                    data_peak + retained,
                    record.resource_plan.planned_peak_bytes - 1,
                    record.config.share_exchange.as_ref(),
                    context,
                )
                .is_err()
            );
        }
    }

    #[test]
    fn factor_backtest_staged_share_exchange_reopen() {
        let (_, record, _, _, _, _, _, _) = strict_factor_products_real_data_source(
            false,
            "x = close; x",
            (8, 12),
            false,
            Some(false),
            true,
        );
        assert_eq!(record.format_version, 3);
        assert_eq!(record.config.schema_version, "factor-backtest-spec.v3");
        let source = record.config.share_exchange.as_ref().unwrap();
        assert_eq!(source.schema_version(), 2);
        assert_eq!(
            record.resource_plan.accounting_version,
            "factor-backtest-memory.v2"
        );
        assert_eq!(
            FactorBacktestRecord::decode(&record.encode().unwrap()).unwrap(),
            record
        );
        let evidence = record.result.share_exchange.as_ref().unwrap();
        assert_eq!(&evidence.source, source);
        assert_eq!(evidence.resolutions.len(), 1);
        assert!(evidence.resolutions[0].release_terms.is_some());
        let mut wrong = record.clone();
        wrong.format_version = 2;
        assert!(wrong.encode().is_err());
        let mut wrong = record;
        wrong.config.schema_version = "factor-backtest-spec.v2".into();
        assert!(wrong.encode().is_err());
    }

    #[test]
    fn factor_backtest_share_exchange_cutoff_boundary() {
        let config = alfars_data::load_config(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("assets/rules/share-exchange/catalog.toml"),
        )
        .unwrap();
        let env = alfars_data::assemble(&config).unwrap();
        let source = env
            .share_exchange_snapshot(
                "cn_public_share_exchange_v1",
                &VisibilityCtx::Research(ResearchCtx::new(
                    ResearchCutoff::Instant(Timestamp::from_micros(1_800_000_000_000_000)),
                    7,
                )),
                16 * 1024 * 1024,
            )
            .unwrap();
        let publication = source.terms()[0].visible_from;
        for delta in [0, 1] {
            let ctx = ResearchCtx::new(
                ResearchCutoff::Instant(Timestamp::from_micros(publication.micros() + delta)),
                7,
            );
            let (as_of, visibility) = research_share_exchange_query(ctx).unwrap();
            assert_eq!(as_of, research_panel_query(ctx).unwrap().0);
            let VisibilityCtx::Research(bound) = visibility else {
                unreachable!()
            };
            assert_eq!(bound.generation(), ctx.generation());
            let observed = env
                .share_exchange_snapshot(
                    "cn_public_share_exchange_v1",
                    &visibility,
                    16 * 1024 * 1024,
                )
                .unwrap();
            assert_eq!(observed.run_cutoff(), as_of);
            assert_eq!(observed.terms().len(), delta as usize);
        }
    }

    #[test]
    fn factor_backtest_share_exchange_real() {
        for merchants in [false, true] {
            let (_, record, _, binding, _, _, _, _) =
                strict_factor_products_real_data_for_expression(
                    false,
                    "x = close; x",
                    (8, 12),
                    false,
                    Some(merchants),
                );
            let f = alfars_data::legacy::research::share_scale_testkit::fixture(merchants, false);
            let market = SerialMarketInputs {
                close: f.close,
                execution_price: f.execution.clone(),
                sizing_price: f.execution,
                raw_amount: f.amount,
            };
            let config = &record.config;
            let signed_view = to_executor_weight_view(&record.long_short_weights).unwrap();
            let qcut_label_ref = to_executor_qcut_label_id(&record.qcut_labels.as_id());
            let qcut_provenance =
                to_executor_qcut_provenance(&record.qcut_labels, &qcut_label_ref).unwrap();
            let direct = alfars_executor::legacy::serial_matrix::run_serial_matrix_share_exchange(
                &market,
                &signed_view,
                &record.weight_execution,
                &qcut_provenance,
                &f.state,
                &f.annualization,
                &config.order_execution_model,
                &config.trading_constraints,
                &config.schedule,
                config.cost_profile,
                &config.exposure,
                config.capacity_booksize,
                config.participation_cap,
                record.result.max_task_allocation_bytes,
                &f.source,
                &f.scale,
            )
            .unwrap();
            assert_eq!(record.result.net_pnl, direct.net_pnl);
            assert_eq!(record.result.returns, direct.returns);
            assert_eq!(
                record
                    .result
                    .share_exchange
                    .as_ref()
                    .unwrap()
                    .resolutions
                    .len(),
                1
            );
            assert_eq!(record.format_version, 2);
            assert_eq!(
                binding.test_declaration_fingerprint,
                config.test_declaration_fingerprint().unwrap()
            );
            assert!(record.resource_plan.planned_peak_bytes <= config.max_task_allocation_bytes);
        }
    }

    #[test]
    fn factor_backtest_share_exchange_reopen() {
        let (_, record, _, _, _, _, _, _) = strict_factor_products_real_data_for_expression(
            false,
            "x = close; x",
            (8, 12),
            false,
            Some(false),
        );
        let encoded = record.encode().unwrap();
        assert_eq!(FactorBacktestRecord::decode(&encoded).unwrap(), record);
        let mut changed = record.clone();
        changed.config.share_exchange = None;
        changed.config.schema_version = "factor-backtest-spec.v1".into();
        assert!(changed.computed_fingerprint().is_ok());
        changed.deterministic_fingerprint = changed.computed_fingerprint().unwrap();
        assert!(changed.verify_owner_integrity().is_err());
        let mut changed = record.clone();
        changed.format_version = 1;
        changed.deterministic_fingerprint = changed.computed_fingerprint().unwrap();
        assert!(changed.verify_owner_integrity().is_err());
        let no_source = strict_factor_products_real_data_inner(false).1;
        let wire = serde_json::to_value(&no_source.config).unwrap();
        assert!(wire.get("share_exchange").is_none());
        let old_spec: FactorBacktestSpec = serde_json::from_value(wire).unwrap();
        assert_eq!(old_spec, no_source.config);
        assert_eq!(
            old_spec.test_declaration_fingerprint().unwrap(),
            no_source.test_declaration_fingerprint
        );
        let full_cap = record.resource_plan.planned_peak_bytes;
        // The assembled plan additionally charges the retained Data/Pool peak
        // and the fixed stock_basic listing bound, so the pure executor plan
        // is smaller. Exercise the retained-input join's own cap edge.
        let pure = factor_allocation_plan_with_source(
            record.dates.len(),
            record.instruments.len(),
            0,
            full_cap,
            record.config.share_exchange.as_ref(),
        )
        .unwrap();
        let pure_peak = pure.planned_peak_bytes;
        assert!(
            factor_allocation_plan_with_source(
                record.dates.len(),
                record.instruments.len(),
                0,
                pure_peak - 1,
                record.config.share_exchange.as_ref()
            )
            .is_err()
        );
        let generous = factor_allocation_plan_with_source(
            record.dates.len(),
            record.instruments.len(),
            1024,
            record.resource_plan.max_task_allocation_bytes,
            record.config.share_exchange.as_ref(),
        )
        .unwrap();
        let exact = generous.planned_peak_bytes;
        let with_retained = factor_allocation_plan_with_source(
            record.dates.len(),
            record.instruments.len(),
            1024,
            exact,
            record.config.share_exchange.as_ref(),
        )
        .unwrap();
        assert_eq!(with_retained.planned_peak_bytes, exact);
        assert_eq!(with_retained.allocations, generous.allocations);
        assert!(exact >= pure_peak + 1024);
        assert!(
            factor_allocation_plan_with_source(
                record.dates.len(),
                record.instruments.len(),
                1024,
                exact - 1,
                record.config.share_exchange.as_ref(),
            )
            .is_err()
        );
    }

    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn factor_library_onboarding_source_identity() {
        let (factor, backtest, report, binding, _, registry, release, operators) =
            strict_factor_products_real_data_for_expression(
                false,
                "x = close; x",
                (8, 12),
                false,
                Some(false),
            );
        let directory = tempfile::tempdir().unwrap();
        let config = alfars_persistence::FactorWarehouseConfig {
            format_version: alfars_persistence::WAREHOUSE_FORMAT_VERSION,
            research_namespace: "share-exchange-restart".into(),
            root: directory.path().to_path_buf(),
            max_artifact_bytes: 32 * 1024 * 1024,
            max_inline_metadata_bytes: 256 * 1024,
            max_batch_metadata_bytes: 1024 * 1024,
            max_batch_metadata_rows: 256,
            max_batch_candidates: 32,
            max_query_rows: 64,
            orphan_grace_micros: 1,
        };
        let store = alfars_persistence::FactorWarehouseStore::open(&config).unwrap();
        store.initialize().unwrap();
        let context = alfars_persistence::ArtifactWriteContext {
            attempted_at_micros: 20,
            code_git_hash: "working-tree".into(),
        };
        let owner = crate::factor_warehouse::prepare_phase_one_artifacts(
            &release,
            &operators,
            &serde_json::to_string(&factor).unwrap(),
            &registry,
            &backtest.encode().unwrap(),
            &report.encode().unwrap(),
            &binding.encode_canonical().unwrap(),
            &store,
            &context,
        )
        .unwrap();
        let candidate = alfars_expr::legacy::factor_warehouse::FactorCandidate::derive(
            release.release.id.clone(),
            "source-aware real factor",
            ["source-aware".to_owned()],
        )
        .unwrap();
        let key = alfars_warehouse::WarehouseForeignId::parse("a".repeat(64)).unwrap();
        let definition_id = release.definition.id.as_str();
        crate::factor_warehouse::checkpoint_phase_one(
            &store,
            &key,
            definition_id,
            &candidate,
            &owner,
            &context,
        )
        .unwrap();
        let reopened_store = alfars_persistence::FactorWarehouseStore::open(&config).unwrap();
        let reopened = crate::factor_warehouse::reopen_checkpoint_phase_one(
            &reopened_store,
            &key,
            &operators,
            512 * 1024 * 1024,
        )
        .unwrap();
        assert_eq!(reopened.candidate, candidate);
        assert_eq!(
            reopened
                .owner
                .shared_strict_binding()
                .test_declaration_fingerprint,
            backtest.test_declaration_fingerprint
        );
        assert_eq!(
            reopened.owner.backtest_artifact_id,
            owner.backtest_artifact_id
        );
        let replay = crate::factor_warehouse::checkpoint_phase_one(
            &reopened_store,
            &key,
            definition_id,
            &candidate,
            &reopened.owner,
            &context,
        )
        .unwrap();
        assert_eq!(
            replay.deterministic_fingerprint,
            reopened_store
                .checkpoint(&key)
                .unwrap()
                .unwrap()
                .deterministic_fingerprint
        );
        let mut old_spec = backtest.config.clone();
        old_spec.share_exchange = None;
        old_spec.schema_version = "factor-backtest-spec.v1".into();
        assert_ne!(
            old_spec.test_declaration_fingerprint().unwrap(),
            binding.test_declaration_fingerprint
        );
    }

    fn strict_factor_products_real_data_inner(
        include_prefilter: bool,
    ) -> (
        FactorValueRecord,
        crate::records::FactorBacktestRecord,
        alfars_diag::StrictFactorTestReport,
        alfars_diag::StrictFactorTestBinding,
        Option<MatrixScreenRecord>,
        alfars_data::DatasetRegistry,
        alfars_expr::legacy::factor_warehouse::FactorReleaseInput,
        OperatorRegistry,
    ) {
        strict_factor_products_real_data_for_expression(
            include_prefilter,
            "x = close; x",
            (8, 12),
            false,
            None,
        )
    }

    fn strict_factor_products_real_data() -> (
        crate::records::FactorBacktestRecord,
        alfars_diag::StrictFactorTestReport,
    ) {
        let (_, record, report, _, _, _, _, _) = strict_factor_products_real_data_inner(false);
        (record, report)
    }

    #[test]
    fn factor_library_onboarding_strict_allocation_preflight_real_data() {
        let (_, record, _, _, _, _, _, _) = strict_factor_products_real_data_inner(false);
        let dates = record.dates.len();
        let instruments = record.instruments.len();
        let max = record.resource_plan.max_task_allocation_bytes;
        // The assembled plan charges the retained Data/Pool peak into
        // `existing_peak_bytes` and the fixed stock_basic listing bound into
        // the daily state stage. Rebuild that charge to compare the executor
        // formulas against the same accounting.
        let bare = factor_allocation_plan_with_retained_inputs(dates, instruments, 0, max).unwrap();
        let data_peak = record
            .resource_plan
            .existing_peak_bytes
            .checked_sub(bare.existing_peak_bytes)
            .expect("Data peak is charged into existing_peak_bytes");
        let state_stage = |plan: &FactorBacktestResourcePlan| {
            plan.allocations
                .iter()
                .find(|allocation| allocation.stage == FactorAllocationStage::DailyTradableState)
                .unwrap()
                .requested_capacity_bytes
        };
        let listing = state_stage(&record.resource_plan)
            .checked_sub(state_stage(&bare))
            .expect("listing bound is charged into the daily state stage");
        let original = &record.resource_plan;
        let mut expected =
            factor_allocation_plan_with_retained_inputs(dates, instruments, data_peak, max)
                .unwrap();
        add_daily_state_listing_bytes(&mut expected, listing).unwrap();
        assert_eq!(expected, *original);
        // Vary only the allocation grant. Dates, instruments and stage budgets
        // come from the genuine strict factor fixture, not invented market rows.
        let retained = original.existing_peak_bytes;
        let mut generous = factor_allocation_plan_with_retained_inputs(
            dates,
            instruments,
            retained,
            original.max_task_allocation_bytes,
        )
        .unwrap();
        let pure_exact = generous.planned_peak_bytes;
        add_daily_state_listing_bytes(&mut generous, listing).unwrap();
        let exact = generous.planned_peak_bytes;
        let mut planned =
            factor_allocation_plan_with_retained_inputs(dates, instruments, retained, exact)
                .unwrap();
        add_daily_state_listing_bytes(&mut planned, listing).unwrap();
        assert_eq!(planned.max_task_allocation_bytes, exact);
        assert_eq!(planned.planned_peak_bytes, exact);
        assert_eq!(planned.allocations, generous.allocations);
        assert_eq!(
            planned.existing_peak_bytes,
            original.existing_peak_bytes + retained
        );
        assert!(planned.new_peak_bytes >= original.new_peak_bytes);
        let mut live = planned.existing_peak_bytes;
        for (actual, previous) in planned.allocations.iter().zip(&original.allocations) {
            assert_eq!(actual.stage, previous.stage);
            if matches!(
                actual.stage,
                FactorAllocationStage::ClosePanel
                    | FactorAllocationStage::ExecutionPanel
                    | FactorAllocationStage::RawAmountPanel
                    | FactorAllocationStage::PositionReturnPanel
                    | FactorAllocationStage::DailyTradableState
            ) {
                assert!(actual.allocation_budget_bytes >= previous.allocation_budget_bytes);
            } else {
                assert_eq!(
                    actual.allocation_budget_bytes,
                    previous.allocation_budget_bytes
                );
            }
            assert_eq!(actual.retained_before_bytes, live);
            live = live.checked_add(actual.allocation_budget_bytes).unwrap();
            assert_eq!(actual.live_after_bytes, live);
        }
        assert_eq!(live, exact);
        for cap in [pure_exact - 1, retained, retained - 1] {
            assert!(matches!(
                factor_allocation_plan_with_retained_inputs(dates, instruments, retained, cap),
                Err(LabError::ResourceLimit { .. })
            ));
        }
        assert!(matches!(
            factor_allocation_plan_with_retained_inputs(usize::MAX, instruments, 0, u64::MAX),
            Err(LabError::ResourceLimit { .. })
        ));
    }

    #[test]
    fn factor_library_onboarding_expanding_chronology_real_data() {
        let (_, record, report, _, _, _, _, _) = strict_factor_products_real_data_for_expression(
            false,
            "x = close; x",
            (8, 12),
            true,
            None,
        );
        record.verify_owner_integrity().unwrap();
        let mut previous_preimage = record.clone();
        previous_preimage.deterministic_fingerprint.clear();
        assert_eq!(
            record.computed_fingerprint().unwrap(),
            format!(
                "{:x}",
                sha2::Sha256::digest(serde_json::to_vec(&previous_preimage).unwrap())
            )
        );
        drop(previous_preimage);
        let reopened = FactorBacktestRecord::decode(&record.encode().unwrap()).unwrap();
        assert_eq!(reopened, record);
        let alfars_diag::EvidenceState::Evaluated { value: chronology } = &report.chronology else {
            panic!("chronology must be evaluated");
        };
        assert_eq!(chronology.folds.len(), 2);
        assert!(chronology.leakage_free);
        assert_eq!(
            record.evaluation.folds[1].train.factor_range.start,
            record.dates[0]
        );
        assert_eq!(
            record.evaluation.folds[1].train.factor_range.end,
            record.dates[5]
        );
        assert_eq!(record.evaluation.final_holdout.last_series_index, 12);
        let plan = &record.config.evaluation_plan;
        for case in 0..6 {
            let mut invalid = plan.clone();
            match case {
                0 => invalid.folds[1].train.end = invalid.folds[1].validation.start,
                1 => invalid.folds[1].validation.start = invalid.folds[0].validation.end,
                2 => invalid.folds.swap(0, 1),
                3 => invalid.folds[1].train.end = record.dates[0],
                4 => invalid.final_holdout.start = invalid.folds[1].validation.end,
                5 => invalid.final_holdout.end = record.dates[7],
                _ => unreachable!(),
            }
            assert!(!invalid.is_ordered(), "invalid chronology case {case}");
        }
        let mut off_axis = record.clone();
        off_axis.evaluation.folds[1].train.first_series_index = 1;
        assert!(off_axis.encode().is_err());
        // A valid but different declaration must not bless the old realized ranges.
        let mut mismatched = record.clone();
        mismatched.config.evaluation_plan.folds[1].train.start = record.dates[1];
        mismatched.test_declaration_fingerprint =
            mismatched.config.test_declaration_fingerprint().unwrap();
        mismatched.deterministic_fingerprint = mismatched.computed_fingerprint().unwrap();
        assert!(mismatched.encode().is_err());
    }

    #[test]
    fn factor_warehouse_holdout_range_index_date_same_row_exact() {
        let (_, _, report, _, _, _, _, _) = strict_factor_products_real_data_inner(false);
        let alfars_diag::EvidenceState::Evaluated { value: chronology } = &report.chronology else {
            panic!("chronology must be evaluated");
        };
        let alfars_diag::EvidenceState::Evaluated { value: rank_ic } = &report.rank_ic else {
            panic!("RankIC must be evaluated");
        };
        let holdout = &chronology.final_holdout;
        assert_eq!(holdout.factor_range, holdout.economic_range);
        assert_eq!(
            rank_ic.series[holdout.first_series_index].date,
            holdout.factor_range.0
        );
        assert_eq!(
            rank_ic.series[holdout.last_series_index].date,
            holdout.factor_range.1
        );
    }

    #[test]
    fn factor_warehouse_holdout_test_declaration_from_binding_only() {
        let (_, backtest, report, binding, _, _, _, _) =
            strict_factor_products_real_data_inner(false);
        assert_eq!(
            binding.strict_report_fingerprint,
            report.deterministic_fingerprint
        );
        assert_eq!(
            binding.test_declaration_fingerprint,
            alfars_diag::BacktestEvidence::test_declaration_fingerprint(&backtest)
        );
        binding.validate().expect("binding owner validation");
    }

    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn factor_warehouse_w2_family_alias_owner_complete() {
        factor_warehouse_real_owner_flow(false);
    }

    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn factor_library_onboarding_streamed_warehouse_roundtrip() {
        factor_warehouse_real_owner_flow(true);
    }

    #[cfg(any(target_os = "linux", windows))]
    fn factor_warehouse_real_owner_flow(streamed: bool) {
        use alfars_diag::{
            FactorCohort, FactorEffectCaliber, FactorFamily, FactorFamilyAlias, FactorFamilyPolicy,
            FalseDiscoveryRateMethod, PeerSimilarityInput, SimilarityInput,
            W2CohortResourcePlanInput, W2PolicyResourcePlanInput,
            W2PotentialCandidateResourceInput,
        };
        use alfars_expr::legacy::factor_warehouse::FactorCandidate;

        let (factor, backtest, report, binding, _, data_registry, release, operators) =
            strict_factor_products_real_data_inner(false);
        let (
            peer_factor,
            peer_backtest,
            peer_report,
            peer_binding,
            _,
            peer_data_registry,
            peer_release,
            peer_operators,
        ) = strict_factor_products_real_data_for_expression(
            false,
            "x = close; x + x",
            (6, 7),
            false,
            None,
        );
        let directory = tempfile::tempdir().expect("W2 warehouse root");
        let config = alfars_persistence::FactorWarehouseConfig {
            format_version: alfars_persistence::WAREHOUSE_FORMAT_VERSION,
            research_namespace: "w2-real-owner-flow".into(),
            root: directory.path().to_path_buf(),
            max_artifact_bytes: 32 * 1024 * 1024,
            max_inline_metadata_bytes: 256 * 1024,
            max_batch_metadata_bytes: 1024 * 1024,
            max_batch_metadata_rows: 256,
            max_batch_candidates: 32,
            max_query_rows: 64,
            orphan_grace_micros: 1,
        };
        let store =
            alfars_persistence::FactorWarehouseStore::open(&config).expect("open W2 warehouse");
        store.initialize().expect("initialize W2 warehouse");
        let context = alfars_persistence::ArtifactWriteContext {
            attempted_at_micros: 20,
            code_git_hash: "working-tree".into(),
        };
        let factor_json = serde_json::to_string(&factor).expect("factor owner encode");
        let backtest_json = backtest.encode().expect("backtest owner encode");
        let report_json = report.encode().expect("report owner encode");
        let binding_bytes = binding.encode_canonical().expect("binding owner encode");
        assert_eq!(
            binding_bytes,
            alfars_core::codec::wire::canonical_wire(&binding)
                .expect("streaming binding codec preserves canonical bytes")
        );
        let phase_one = crate::factor_warehouse::prepare_phase_one_artifacts(
            &release,
            &operators,
            &factor_json,
            &data_registry,
            &backtest_json,
            &report_json,
            &binding_bytes,
            &store,
            &context,
        )
        .expect("prepare Phase One owners for W2");
        let phase_one = if streamed {
            let strict_output = alfars_diag::StrictFactorTestOutput {
                report: report.clone(),
                binding: binding.clone(),
            };
            let strict_json = strict_output.encode().expect("real strict task payload");
            assert!(
                factor_json.contains("null"),
                "real lagged input carries missing cells"
            );
            assert!(
                backtest_json.contains(":0") || backtest_json.contains(",0"),
                "real backtest carries zero-valued entries"
            );
            let retained =
                (factor_json.capacity() + backtest_json.capacity() + strict_json.capacity()) as u64;
            let required = super::super::factor_warehouse::phase_one_packaging_allocation(
                [&factor_json, &backtest_json, &strict_json],
                retained,
                u64::MAX,
            )
            .unwrap();
            let mut writes = 0;
            let mut prepare = |encoder: &dyn alfars_persistence::CanonicalArtifactEncoder| {
                writes += 1;
                store.put_artifact(encoder, &context)
            };
            assert!(matches!(
                super::super::factor_warehouse::prepare_phase_one_task_artifacts(
                    &release,
                    &operators,
                    &factor_json,
                    &data_registry,
                    &backtest_json,
                    &strict_json,
                    Some((retained, required - 1)),
                    &mut prepare,
                ),
                Err(LabError::ResourceLimit { .. }),
            ));
            assert_eq!(
                writes, 0,
                "reject before any warehouse artifact preparation"
            );
            let bounded = super::super::factor_warehouse::prepare_phase_one_task_artifacts(
                &release,
                &operators,
                &factor_json,
                &data_registry,
                &backtest_json,
                &strict_json,
                Some((retained, required)),
                &mut |encoder| store.put_artifact(encoder, &context),
            )
            .expect("exact packaging grant admits authentic owners");
            assert_eq!(bounded.similarity_value(), phase_one.similarity_value());
            assert_eq!(bounded.value_manifest, phase_one.value_manifest);
            assert_eq!(bounded.performance_snapshot, phase_one.performance_snapshot);
            assert_eq!(
                bounded.shared_strict_report(),
                phase_one.shared_strict_report()
            );
            assert_eq!(
                bounded.shared_strict_binding(),
                phase_one.shared_strict_binding()
            );
            assert_eq!(
                (
                    &bounded.release_input_artifact_id,
                    &bounded.factor_value_artifact_id,
                    &bounded.backtest_artifact_id,
                    &bounded.strict_report_artifact_id,
                    &bounded.strict_binding_artifact_id
                ),
                (
                    &phase_one.release_input_artifact_id,
                    &phase_one.factor_value_artifact_id,
                    &phase_one.backtest_artifact_id,
                    &phase_one.strict_report_artifact_id,
                    &phase_one.strict_binding_artifact_id
                ),
            );
            assert_eq!(
                bounded
                    .artifacts
                    .iter()
                    .map(|a| a.manifest())
                    .collect::<Vec<_>>(),
                phase_one
                    .artifacts
                    .iter()
                    .map(|a| a.manifest())
                    .collect::<Vec<_>>()
            );
            println!(
                "PHASE_ONE_PACKAGING required_bytes={required} retained_payload_bytes={retained}"
            );
            bounded
        } else {
            phase_one
        };
        let phase_one_alias = crate::factor_warehouse::prepare_phase_one_artifacts(
            &release,
            &operators,
            &factor_json,
            &data_registry,
            &backtest_json,
            &report_json,
            &binding_bytes,
            &store,
            &context,
        )
        .expect("prepare identical Phase One owner capability for exact alias");
        let peer_phase_one = crate::factor_warehouse::prepare_phase_one_artifacts(
            &peer_release,
            &peer_operators,
            &serde_json::to_string(&peer_factor).expect("peer factor owner encode"),
            &peer_data_registry,
            &peer_backtest.encode().expect("peer backtest owner encode"),
            &peer_report.encode().expect("peer report owner encode"),
            &peer_binding
                .encode_canonical()
                .expect("peer binding owner encode"),
            &store,
            &context,
        )
        .expect("prepare distinct peer Phase One owners");

        let research_scope_id = release
            .research_scope_id(&operators)
            .expect("owner-valid research scope");
        let family = FactorFamily::derive(
            store.config().research_namespace.clone(),
            research_scope_id.clone(),
            report.label_caliber,
            FactorEffectCaliber::PositiveMeanHoldoutRankIc,
        )
        .expect("derive W2 family");
        assert_eq!(
            peer_release
                .research_scope_id(&peer_operators)
                .expect("peer research scope"),
            research_scope_id,
            "expression changes inside one market/universe remain in one research scope"
        );
        let family_alias = FactorFamilyAlias::derive(
            family.id.clone(),
            "real-close-family",
            "real Tushare W2 integration family",
            "alfars-test",
            21,
        )
        .expect("derive family alias");
        let policy = FactorFamilyPolicy::initial(
            family.id.clone(),
            FalseDiscoveryRateMethod::BenjaminiHochberg,
            0.99,
            1.0e-12,
            0.51,
        )
        .expect("derive initial family policy");
        let first_date = factor.dates().first().expect("factor start").date();
        let last_date = factor.dates().last().expect("factor end").date();
        let reference_window = DateRange::new(first_date, last_date).expect("ordered W2 window");
        let peer_candidate = FactorCandidate::derive(
            peer_release.release.id.clone(),
            "real-distinct-peer-candidate",
            ["real-data".to_string(), "peer".to_string()],
        )
        .expect("derive distinct peer candidate");
        let peer_cohort = FactorCohort::freeze(
            &family,
            &policy,
            vec![peer_candidate.id.clone()],
            peer_binding.test_declaration_fingerprint.clone(),
            peer_report.cutoff_fingerprint.clone(),
            peer_report.generation,
            1,
            21,
            "w2-real-peer-submission",
            peer_binding.deterministic_fingerprint.clone(),
        )
        .expect("freeze distinct peer cohort");
        if streamed {
            assert!(matches!(
                store.committed_view(),
                Err(alfars_persistence::PersistenceError::NotFound)
            ));
            assert!(
                super::super::factor_onboarding::onboarding_publication_id(&store, &peer_cohort.id)
                    .expect("an unpublished namespace has no cohort publication")
                    .is_none()
            );
            let reopened = alfars_persistence::FactorWarehouseStore::open(&config)
                .expect("reopen unpublished warehouse");
            assert!(
                super::super::factor_onboarding::onboarding_publication_id(
                    &reopened,
                    &peer_cohort.id
                )
                .expect("fresh-store lookup preserves empty publication")
                .is_none()
            );
        }
        let peer_value = peer_phase_one.similarity_value().clone();
        let peer_candidates = [W2PotentialCandidateResourceInput {
            candidate: &peer_candidate,
            release: &peer_release,
            value_content_id: &peer_value.value_content_id,
            report: &peer_report,
            binding: &peer_binding,
            value: &peer_value,
        }];
        let peer_plan_input = W2CohortResourcePlanInput {
            family: &family,
            family_alias: &family_alias,
            policy: &policy,
            cohort: &peer_cohort,
            ordered_potential_candidates: &peer_candidates,
            prior_attempts: &[],
            prior_links: &[],
            prior_out_of_sample_entries: &[],
            potential_peers: &[],
            reference_window,
            inference_declaration: &peer_report.inference.declaration,
            max_task_allocation_bytes: 256 * 1024 * 1024,
            code_git_hash: "working-tree",
        };
        let peer_prepared = crate::factor_warehouse::prepare_w2_cohort_run(
            &peer_plan_input,
            std::slice::from_ref(&peer_phase_one),
            &store,
            &context,
        )
        .expect("prepare distinct committed peer run");
        let prior_attempts = peer_prepared.cohort_output.new_attempts.clone();
        let prior_links = peer_prepared.cohort_output.finalized_links.clone();
        let prior_oos = peer_prepared.cohort_output.out_of_sample_entries.clone();
        let mut admission_registry = FactorRegistry::new(&DependencyGraph::new(), &operators);
        let peer_published = if streamed {
            admission_registry
                .reserve_stable(peer_release.clone(), &peer_operators)
                .expect("reserve genuine peer for committed admission");
            crate::factor_warehouse::publish_and_apply_w3_cohort_run(
                peer_prepared,
                vec![peer_phase_one],
                &peer_plan_input,
                &store,
                &context,
                &mut admission_registry,
                crate::factor_warehouse::ReplayedW3DecisionHistory {
                    factor_events: Vec::new(),
                    family_events: Vec::new(),
                    candidate_aliases: Vec::new(),
                },
                "alfars-test",
                "real peer before resumable finalization",
            )
        } else {
            crate::factor_warehouse::publish_pre_admission_w2_cohort_run(
                peer_prepared,
                vec![peer_phase_one],
                &peer_plan_input,
                &store,
                &context,
            )
        }
        .expect("publish distinct peer owners before dependent cohort");
        if streamed {
            assert_eq!(
                super::super::factor_onboarding::onboarding_publication_id(&store, &peer_cohort.id)
                    .expect("genuine committed cohort lookup"),
                Some(peer_published.warehouse_batch_id.clone())
            );
        }
        crate::factor_warehouse::replay_committed_w2_cohort_run(
            &store,
            &peer_published.run_artifact_id,
        )
        .expect("distinct peer run replays before downstream use");
        let planned_peers = [PeerSimilarityInput {
            release_id: peer_release.release.id.clone(),
            value: peer_value.clone(),
        }];
        let candidate = FactorCandidate::derive(
            release.release.id.clone(),
            "real-close-candidate",
            ["real-data".to_string()],
        )
        .expect("derive stable candidate");
        let alias_candidate = FactorCandidate::derive(
            release.release.id.clone(),
            "real-close-candidate-alias",
            ["real-data".to_string(), "alias".to_string()],
        )
        .expect("derive exact-alias candidate");
        let ordered_candidates = if candidate.id < alias_candidate.id {
            [&candidate, &alias_candidate]
        } else {
            [&alias_candidate, &candidate]
        };
        let cohort = FactorCohort::freeze(
            &family,
            &policy,
            ordered_candidates
                .iter()
                .map(|candidate| candidate.id.clone())
                .collect(),
            binding.test_declaration_fingerprint.clone(),
            report.cutoff_fingerprint.clone(),
            report.generation,
            if streamed { 2 } else { 1 },
            22,
            "w2-real-submission",
            binding.deterministic_fingerprint.clone(),
        )
        .expect("freeze W2 cohort");
        let phase_one_bundles = if candidate.id < alias_candidate.id {
            vec![phase_one, phase_one_alias]
        } else {
            vec![phase_one_alias, phase_one]
        };
        let values = phase_one_bundles
            .iter()
            .map(|bundle| bundle.similarity_value().clone())
            .collect::<Vec<_>>();
        let mut forged_value = values[0].clone();
        let forged_cell = forged_value
            .values
            .iter_mut()
            .find(|value| value.is_some())
            .expect("real factor has an observed cell");
        *forged_cell = forged_cell.map(|value| value + 1.0e-6);
        let potential_candidates = ordered_candidates
            .iter()
            .zip(values.iter())
            .map(|(candidate, value)| W2PotentialCandidateResourceInput {
                candidate,
                release: &release,
                value_content_id: &value.value_content_id,
                report: &report,
                binding: &binding,
                value,
            })
            .collect::<Vec<_>>();
        let forged_values = [forged_value, values[1].clone()];
        let forged_candidates = ordered_candidates
            .iter()
            .zip(forged_values.iter())
            .map(|(candidate, value)| W2PotentialCandidateResourceInput {
                candidate,
                release: &release,
                value_content_id: &value.value_content_id,
                report: &report,
                binding: &binding,
                value,
            })
            .collect::<Vec<_>>();
        let forged_input = W2CohortResourcePlanInput {
            family: &family,
            family_alias: &family_alias,
            policy: &policy,
            cohort: &cohort,
            ordered_potential_candidates: &forged_candidates,
            prior_attempts: &prior_attempts,
            prior_links: &prior_links,
            prior_out_of_sample_entries: &prior_oos,
            potential_peers: &planned_peers,
            reference_window,
            inference_declaration: &report.inference.declaration,
            max_task_allocation_bytes: 256 * 1024 * 1024,
            code_git_hash: "working-tree",
        };
        let preflight_rejection = W2CohortResourcePlanInput {
            family: &family,
            family_alias: &family_alias,
            policy: &policy,
            cohort: &cohort,
            ordered_potential_candidates: &forged_candidates,
            prior_attempts: &prior_attempts,
            prior_links: &prior_links,
            prior_out_of_sample_entries: &prior_oos,
            potential_peers: &planned_peers,
            reference_window,
            inference_declaration: &report.inference.declaration,
            max_task_allocation_bytes: 4096,
            code_git_hash: "working-tree",
        };
        assert!(matches!(
            crate::factor_warehouse::prepare_w2_cohort_run(
                &preflight_rejection,
                &phase_one_bundles,
                &store,
                &context,
            ),
            Err(crate::LabError::ResourceLimit { .. })
        ));
        assert!(
            crate::factor_warehouse::prepare_w2_cohort_run(
                &forged_input,
                &phase_one_bundles,
                &store,
                &context,
            )
            .is_err(),
            "a self-consistent caller panel cannot replace the Phase One owner projection"
        );
        let plan_input = W2CohortResourcePlanInput {
            family: &family,
            family_alias: &family_alias,
            policy: &policy,
            cohort: &cohort,
            ordered_potential_candidates: &potential_candidates,
            prior_attempts: &prior_attempts,
            prior_links: &prior_links,
            prior_out_of_sample_entries: &prior_oos,
            potential_peers: &planned_peers,
            reference_window,
            inference_declaration: &report.inference.declaration,
            max_task_allocation_bytes: 256 * 1024 * 1024,
            code_git_hash: "working-tree",
        };
        alfars_diag::factor_library_onboarding_streamed_cohort_parity(&plan_input);
        crate::factor_warehouse::factor_library_onboarding_real_checkpoint_restart(
            &store,
            &plan_input,
            &phase_one_bundles,
            &operators,
            &context,
            streamed.then_some(&mut admission_registry),
        );
        if streamed {
            return;
        }
        let sizing_plan = alfars_diag::plan_w2_cohort_resources(&plan_input)
            .expect("derive direct Diag sizing plan");
        let exact_cohort_cap = sizing_plan
            .stages
            .iter()
            .map(|stage| stage.planned_peak_bytes)
            .max()
            .expect("non-empty cohort stage roster");
        let exact_plan_input = W2CohortResourcePlanInput {
            max_task_allocation_bytes: exact_cohort_cap,
            ..plan_input
        };
        let direct_plan = alfars_diag::plan_w2_cohort_resources(&exact_plan_input)
            .expect("exact-cap Diag cohort resource plan");
        assert_eq!(direct_plan.max_task_allocation_bytes, exact_cohort_cap);
        let below_exact_plan_input = W2CohortResourcePlanInput {
            max_task_allocation_bytes: exact_cohort_cap - 1,
            ..plan_input
        };
        assert!(matches!(
            alfars_diag::plan_w2_cohort_resources(&below_exact_plan_input),
            Err(alfars_diag::DiagError::ResourceLimit)
        ));
        let mut tampered_peer = planned_peers[0].clone();
        let tampered_peer_cell = tampered_peer
            .value
            .values
            .iter_mut()
            .find(|value| value.is_some())
            .expect("peer has an observed real-data cell");
        *tampered_peer_cell = tampered_peer_cell.map(|value| value + 1.0e-6);
        let tampered_peers = [tampered_peer];
        let tampered_peer_input = W2CohortResourcePlanInput {
            potential_peers: &tampered_peers,
            ..plan_input
        };
        assert!(
            crate::factor_warehouse::prepare_w2_cohort_run(
                &tampered_peer_input,
                &phase_one_bundles,
                &store,
                &context,
            )
            .is_err(),
            "changed peer cells with retained owner ids/fingerprint must reject"
        );
        let missing_peers = [PeerSimilarityInput {
            release_id: alfars_contracts::domain_ids::expr::FactorReleaseId::parse(format!(
                "{:x}",
                sha2::Sha256::digest(b"missing-peer-release")
            ))
            .expect("missing release id"),
            value: planned_peers[0].value.clone(),
        }];
        let missing_peer_input = W2CohortResourcePlanInput {
            potential_peers: &missing_peers,
            ..plan_input
        };
        assert!(
            crate::factor_warehouse::prepare_w2_cohort_run(
                &missing_peer_input,
                &phase_one_bundles,
                &store,
                &context,
            )
            .is_err(),
            "a peer without committed Phase One endpoints must reject before statistics"
        );
        let execute_through_cohort = || {
            let mut execution = std::sync::Arc::new(direct_plan.clone())
                .begin_execution()
                .expect("begin direct Diag execution");
            execution
                .bind_cohort_owner_inputs(&family, &family_alias, &policy, &cohort)
                .expect("bind direct cohort owners");
            let mut completions = Vec::new();
            for (ordinal, potential) in potential_candidates.iter().enumerate() {
                if direct_plan
                    .requires_holdout(ordinal, &potential.candidate.id)
                    .expect("direct candidate disposition")
                {
                    completions.push(
                        alfars_diag::derive_holdout_attempt(
                            &mut execution,
                            alfars_diag::HoldoutAttemptInput {
                                candidate: potential.candidate.clone(),
                                value: potential.value.clone(),
                                report: potential.report,
                                binding: potential.binding.clone(),
                            },
                        )
                        .expect("direct holdout")
                        .completion,
                    );
                } else {
                    execution
                        .skip_exact_alias_holdout(&potential.candidate.id)
                        .expect("direct exact-alias holdout skip");
                }
            }
            let output = alfars_diag::test_factor_cohort(
                &mut execution,
                alfars_diag::CohortTestInput {
                    family: family.clone(),
                    policy: policy.clone(),
                    cohort: cohort.clone(),
                    holdout_completions: completions,
                    prior_attempts: prior_attempts.clone(),
                    prior_links: prior_links.clone(),
                    prior_out_of_sample_entries: prior_oos.clone(),
                },
            )
            .expect("direct cohort statistics");
            (execution, output)
        };
        let (mut foreign_build_execution, foreign_build_output) = execute_through_cohort();
        assert!(
            alfars_diag::measure_factor_similarity(
                &mut foreign_build_execution,
                SimilarityInput {
                    family: family.clone(),
                    cohort: cohort.clone(),
                    multiple_testing: foreign_build_output.multiple_testing,
                    candidates: foreign_build_output.selected_similarity_candidates,
                    peers: Vec::new(),
                    reference_window,
                    inference_declaration: report.inference.declaration.clone(),
                    code_git_hash: "foreign-unplanned-build".into(),
                },
            )
            .is_err()
        );
        let (mut missing_candidate_execution, missing_candidate_output) = execute_through_cohort();
        assert!(
            alfars_diag::measure_factor_similarity(
                &mut missing_candidate_execution,
                SimilarityInput {
                    family: family.clone(),
                    cohort: cohort.clone(),
                    multiple_testing: missing_candidate_output.multiple_testing,
                    candidates: Vec::new(),
                    peers: Vec::new(),
                    reference_window,
                    inference_declaration: report.inference.declaration.clone(),
                    code_git_hash: "working-tree".into(),
                },
            )
            .is_err()
        );
        let (mut extra_peer_execution, extra_peer_output) = execute_through_cohort();
        assert!(
            alfars_diag::measure_factor_similarity(
                &mut extra_peer_execution,
                SimilarityInput {
                    family: family.clone(),
                    cohort: cohort.clone(),
                    multiple_testing: extra_peer_output.multiple_testing,
                    candidates: extra_peer_output.selected_similarity_candidates,
                    peers: vec![
                        planned_peers[0].clone(),
                        PeerSimilarityInput {
                            release_id: release.release.id.clone(),
                            value: values[0].clone(),
                        },
                    ],
                    reference_window,
                    inference_declaration: report.inference.declaration.clone(),
                    code_git_hash: "working-tree".into(),
                },
            )
            .is_err()
        );
        let prepared = crate::factor_warehouse::prepare_w2_cohort_run(
            &exact_plan_input,
            &phase_one_bundles,
            &store,
            &context,
        )
        .expect("prepare complete W2 real-data flow");
        let prepared_retry = crate::factor_warehouse::prepare_w2_cohort_run(
            &exact_plan_input,
            &phase_one_bundles,
            &store,
            &context,
        )
        .expect("prepare identical lost-ack retry");
        assert_eq!(prepared.plan.family_alias_id, family_alias.id);
        assert_eq!(
            prepared.plan.family_alias_fingerprint,
            family_alias.deterministic_fingerprint
        );
        assert_eq!(prepared.plan.alias_declarations.len(), 1);
        let holdout_decisions = ordered_candidates
            .iter()
            .enumerate()
            .map(|(ordinal, candidate)| {
                prepared
                    .plan
                    .requires_holdout(ordinal, &candidate.id)
                    .expect("candidate has one planned holdout disposition")
            })
            .collect::<Vec<_>>();
        assert_eq!(
            holdout_decisions
                .iter()
                .filter(|required| **required)
                .count(),
            1
        );
        assert_eq!(prepared.cohort_output.new_attempts.len(), 1);
        assert_eq!(prepared.cohort_output.finalized_links.len(), 2);
        assert_eq!(prepared.cohort_output.out_of_sample_entries.len(), 1);
        assert_eq!(
            prepared
                .cohort_output
                .finalized_links
                .iter()
                .filter(|link| link.exact_alias_basis.is_some())
                .count(),
            1
        );
        assert!(
            prepared
                .cohort_output
                .finalized_links
                .iter()
                .all(|link| link.attempt_id == prepared.cohort_output.new_attempts[0].id)
        );
        assert!(
            prepared
                .cohort_output
                .finalized_links
                .iter()
                .all(|link| link.out_of_sample_entry_id
                    == prepared.cohort_output.out_of_sample_entries[0].id)
        );
        assert_eq!(
            prepared.cohort_output.selected_similarity_candidates.len(),
            1
        );
        let alfars_diag::EvidenceState::Evaluated { value: rank_ic } = &report.rank_ic else {
            panic!("real strict report has evaluated RankIC");
        };
        let alfars_diag::EvidenceState::Evaluated { value: chronology } = &report.chronology else {
            panic!("real strict report has evaluated chronology");
        };
        let holdout = &chronology.final_holdout;
        let expected_measured_dates = rank_ic.series
            [holdout.first_series_index..=holdout.last_series_index]
            .iter()
            .filter_map(|point| {
                matches!(point.state, alfars_diag::DatedRankIcState::Measured { .. })
                    .then_some(point.date)
            })
            .collect::<Vec<_>>();
        assert_eq!(
            prepared.cohort_output.new_attempts[0]
                .label_observation_image
                .ordered_dates,
            expected_measured_dates
        );
        assert!(prepared.artifacts.len() >= 10);
        assert!(
            prepared
                .artifacts
                .iter()
                .all(|artifact| artifact.owner_id.len() == 64)
        );
        let mut mutated_prepared = prepared_retry;
        mutated_prepared.artifacts.swap(0, 1);
        assert!(
            crate::factor_warehouse::publish_pre_admission_w2_cohort_run(
                mutated_prepared,
                Vec::new(),
                &exact_plan_input,
                &store,
                &context,
            )
            .is_err(),
            "mutating the prepared artifact vector must reject before publication"
        );
        let prepared_retry = crate::factor_warehouse::prepare_w2_cohort_run(
            &exact_plan_input,
            &phase_one_bundles,
            &store,
            &context,
        )
        .expect("reprepare identical lost-ack retry after mutation probe");
        let expected_run_id = prepared.run_id.clone();
        let expected_run_artifact_id = prepared.run_artifact_id.clone();
        let published = crate::factor_warehouse::publish_pre_admission_w2_cohort_run(
            prepared,
            phase_one_bundles,
            &exact_plan_input,
            &store,
            &context,
        )
        .expect("publish W2 owners and Phase One inputs atomically");
        assert_eq!(published.run_id, expected_run_id);
        assert_eq!(published.run_artifact_id, expected_run_artifact_id);
        let retry = crate::factor_warehouse::publish_pre_admission_w2_cohort_run(
            prepared_retry,
            Vec::new(),
            &exact_plan_input,
            &store,
            &context,
        )
        .expect("identical W2 lost-ack retry is idempotent");
        assert_eq!(retry.run_id, published.run_id);
        assert_eq!(retry.run_artifact_id, published.run_artifact_id);
        drop(store);
        let reopened =
            alfars_persistence::FactorWarehouseStore::open(&config).expect("reopen W2 warehouse");
        reopened.initialize().expect("reinitialize W2 warehouse");
        let replayed = crate::factor_warehouse::replay_committed_w2_cohort_run(
            &reopened,
            &published.run_artifact_id,
        )
        .expect("replay complete W2 run after restart");
        assert_eq!(replayed.run.id.as_str(), published.run_id);
        assert_eq!(replayed.plan.family_alias_id, family_alias.id);
        assert_eq!(replayed.attempts.len(), 1);
        assert_eq!(replayed.links.len(), 2);
        assert_eq!(replayed.out_of_sample_entries.len(), 1);
        let measurement = replayed
            .similarity
            .as_ref()
            .expect("selected representative emits a measurement owner");
        assert_eq!(measurement.cohort_id, cohort.id);
        let decision_rows = reopened
            .rows(&alfars_persistence::WarehouseQuery {
                entity_kind: Some(alfars_persistence::WarehouseEntityKind::DecisionEvent),
                entity_id: None,
                subject_id: None,
                family_id: None,
                cohort_id: None,
                after: None,
                limit: 64,
            })
            .expect("query pre-admission decisions");
        assert!(decision_rows.rows.is_empty());
        let cohort_edges = reopened
            .rows(&alfars_persistence::WarehouseQuery {
                entity_kind: Some(alfars_persistence::WarehouseEntityKind::DependencyEdge),
                entity_id: None,
                subject_id: Some(cohort.id.as_str().to_string()),
                family_id: None,
                cohort_id: None,
                after: None,
                limit: 64,
            })
            .expect("query cohort dependency edges");
        assert!(cohort_edges.rows.iter().any(|row| {
            serde_json::from_slice::<alfars_persistence::WarehouseDependencyEdge>(&row.payload)
                .is_ok_and(|edge| {
                    edge.owner_edge_kind == "similarity-measurement-depends-on-cohort"
                })
        }));

        let alias_only_candidate = FactorCandidate::derive(
            release.release.id.clone(),
            "real-close-candidate-later-alias",
            ["real-data".to_string(), "later-alias".to_string()],
        )
        .expect("derive later alias-only candidate");
        let alias_only_cohort = FactorCohort::freeze(
            &family,
            &policy,
            vec![alias_only_candidate.id.clone()],
            binding.test_declaration_fingerprint.clone(),
            report.cutoff_fingerprint.clone(),
            report.generation,
            2,
            23,
            "w2-real-alias-only-submission",
            binding.deterministic_fingerprint.clone(),
        )
        .expect("freeze alias-only W2 cohort");
        let alias_only_owner = crate::factor_warehouse::prepare_phase_one_artifacts(
            &release,
            &operators,
            &factor_json,
            &data_registry,
            &backtest_json,
            &report_json,
            &binding_bytes,
            &reopened,
            &context,
        )
        .expect("prepare committed Phase One owner for alias-only cohort");
        let alias_only_value = alias_only_owner.similarity_value().clone();
        let alias_only_potential = [W2PotentialCandidateResourceInput {
            candidate: &alias_only_candidate,
            release: &release,
            value_content_id: &alias_only_value.value_content_id,
            report: &report,
            binding: &binding,
            value: &alias_only_value,
        }];
        let mut alias_only_prior_attempts = replayed.attempts.clone();
        alias_only_prior_attempts.sort_by(|left, right| left.id.cmp(&right.id));
        let mut alias_only_prior_links = replayed.links.clone();
        alias_only_prior_links.sort_by(|left, right| left.id.cmp(&right.id));
        let mut alias_only_prior_oos = replayed.out_of_sample_entries.clone();
        alias_only_prior_oos.sort_by(|left, right| left.id.cmp(&right.id));
        let alias_only_input = W2CohortResourcePlanInput {
            family: &family,
            family_alias: &family_alias,
            policy: &policy,
            cohort: &alias_only_cohort,
            ordered_potential_candidates: &alias_only_potential,
            prior_attempts: &alias_only_prior_attempts,
            prior_links: &alias_only_prior_links,
            prior_out_of_sample_entries: &alias_only_prior_oos,
            potential_peers: &[],
            reference_window,
            inference_declaration: &report.inference.declaration,
            max_task_allocation_bytes: 256 * 1024 * 1024,
            code_git_hash: "working-tree",
        };
        let prepared_alias_only = crate::factor_warehouse::prepare_w2_cohort_run(
            &alias_only_input,
            std::slice::from_ref(&alias_only_owner),
            &reopened,
            &context,
        )
        .expect("prepare alias-only cohort");
        assert_eq!(prepared_alias_only.plan.alias_declarations.len(), 1);
        assert!(
            !prepared_alias_only
                .plan
                .requires_holdout(0, &alias_only_candidate.id)
                .expect("alias-only candidate disposition")
        );
        assert!(prepared_alias_only.cohort_output.new_attempts.is_empty());
        assert!(
            prepared_alias_only
                .cohort_output
                .out_of_sample_entries
                .is_empty()
        );
        assert_eq!(prepared_alias_only.cohort_output.finalized_links.len(), 1);
        assert!(
            prepared_alias_only.cohort_output.finalized_links[0]
                .exact_alias_basis
                .is_some()
        );
        assert!(prepared_alias_only.similarity.is_none());
        let published_alias_only = crate::factor_warehouse::publish_pre_admission_w2_cohort_run(
            prepared_alias_only,
            vec![alias_only_owner],
            &alias_only_input,
            &reopened,
            &context,
        )
        .expect("publish alias-only cohort");
        let replayed_alias_only = crate::factor_warehouse::replay_committed_w2_cohort_run(
            &reopened,
            &published_alias_only.run_artifact_id,
        )
        .expect("replay alias-only cohort after publication");
        assert!(replayed_alias_only.attempts.is_empty());
        assert!(replayed_alias_only.out_of_sample_entries.is_empty());
        assert_eq!(replayed_alias_only.links.len(), 1);
        assert!(replayed_alias_only.similarity.is_none());

        let revised_policy = FactorFamilyPolicy::revise(
            &policy,
            FalseDiscoveryRateMethod::BenjaminiYekutieli,
            0.5,
            policy.minimum_effect,
            policy.desired_power,
            true,
        )
        .expect("derive conservative policy revision");
        let policy_input = W2PolicyResourcePlanInput {
            family: &family,
            family_alias: &family_alias,
            prior_policy: &policy,
            revised_policy: &revised_policy,
            prior_attempts: &replayed.attempts,
            prior_out_of_sample_entries: &replayed.out_of_sample_entries,
            max_task_allocation_bytes: 256 * 1024 * 1024,
            code_git_hash: "working-tree",
        };
        let prepared_policy =
            crate::factor_warehouse::prepare_w2_policy_run(&policy_input, &reopened, &context)
                .expect("prepare cohort-free policy revision");
        let prepared_policy_retry =
            crate::factor_warehouse::prepare_w2_policy_run(&policy_input, &reopened, &context)
                .expect("prepare identical policy lost-ack retry");
        assert_eq!(prepared_policy.plan.family_alias_id, family_alias.id);
        assert!(prepared_policy.plan.candidate_bounds.is_empty());
        let published_policy = crate::factor_warehouse::publish_pre_admission_w2_policy_run(
            prepared_policy,
            &policy_input,
            &reopened,
            &context,
        )
        .expect("publish cohort-free policy revision");
        let policy_retry = crate::factor_warehouse::publish_pre_admission_w2_policy_run(
            prepared_policy_retry,
            &policy_input,
            &reopened,
            &context,
        )
        .expect("identical policy lost-ack retry is idempotent");
        assert_eq!(policy_retry.run_id, published_policy.run_id);
        assert_eq!(
            policy_retry.run_artifact_id,
            published_policy.run_artifact_id
        );
        drop(reopened);
        let reopened = alfars_persistence::FactorWarehouseStore::open(&config)
            .expect("reopen W2 warehouse after policy revision");
        reopened
            .initialize()
            .expect("reinitialize W2 warehouse after policy revision");
        let replayed_policy = crate::factor_warehouse::replay_committed_w2_policy_run(
            &reopened,
            &published_policy.run_artifact_id,
        )
        .expect("replay policy revision after restart");
        assert_eq!(replayed_policy.run.id.as_str(), published_policy.run_id);
        assert_eq!(replayed_policy.prior_policy.id, policy.id);
        assert_eq!(replayed_policy.revised_policy.id, revised_policy.id);
        assert_eq!(
            replayed_policy.multiple_testing.policy_id,
            revised_policy.id
        );

        let original_alias_row = reopened
            .rows(&alfars_persistence::WarehouseQuery {
                entity_kind: Some(alfars_persistence::WarehouseEntityKind::FamilyAlias),
                entity_id: Some(family_alias.id.as_str().to_string()),
                subject_id: None,
                family_id: None,
                cohort_id: None,
                after: None,
                limit: 2,
            })
            .expect("read original family alias")
            .rows
            .into_iter()
            .next()
            .expect("original alias row");
        let later_alias = FactorFamilyAlias::derive(
            family.id.clone(),
            "real-close-family-renamed",
            "later append-only display alias",
            "alfars-test",
            24,
        )
        .expect("derive later family alias");
        let final_policy = FactorFamilyPolicy::revise(
            &revised_policy,
            FalseDiscoveryRateMethod::BenjaminiYekutieli,
            0.25,
            revised_policy.minimum_effect,
            revised_policy.desired_power,
            true,
        )
        .expect("derive final policy revision");
        let later_input = W2PolicyResourcePlanInput {
            family: &family,
            family_alias: &later_alias,
            prior_policy: &revised_policy,
            revised_policy: &final_policy,
            prior_attempts: &replayed.attempts,
            prior_out_of_sample_entries: &replayed.out_of_sample_entries,
            max_task_allocation_bytes: 256 * 1024 * 1024,
            code_git_hash: "working-tree",
        };
        let prepared_later =
            crate::factor_warehouse::prepare_w2_policy_run(&later_input, &reopened, &context)
                .expect("prepare later alias policy run");
        let wrong_alias_prepared =
            crate::factor_warehouse::prepare_w2_policy_run(&later_input, &reopened, &context)
                .expect("prepare later alias substitution probe");
        let wrong_alias_input = W2PolicyResourcePlanInput {
            family: &family,
            family_alias: &family_alias,
            prior_policy: &revised_policy,
            revised_policy: &final_policy,
            prior_attempts: &replayed.attempts,
            prior_out_of_sample_entries: &replayed.out_of_sample_entries,
            max_task_allocation_bytes: 256 * 1024 * 1024,
            code_git_hash: "working-tree",
        };
        assert!(
            crate::factor_warehouse::publish_pre_admission_w2_policy_run(
                wrong_alias_prepared,
                &wrong_alias_input,
                &reopened,
                &context,
            )
            .is_err(),
            "a prepared later alias cannot be substituted with the former current alias"
        );
        let published_later = crate::factor_warehouse::publish_pre_admission_w2_policy_run(
            prepared_later,
            &later_input,
            &reopened,
            &context,
        )
        .expect("publish later append-only family alias");
        let original_alias_after = reopened
            .rows(&alfars_persistence::WarehouseQuery {
                entity_kind: Some(alfars_persistence::WarehouseEntityKind::FamilyAlias),
                entity_id: Some(family_alias.id.as_str().to_string()),
                subject_id: None,
                family_id: None,
                cohort_id: None,
                after: None,
                limit: 2,
            })
            .expect("reread original family alias")
            .rows
            .into_iter()
            .next()
            .expect("original alias remains reachable");
        assert_eq!(original_alias_after, original_alias_row);
        let replayed_later = crate::factor_warehouse::replay_committed_w2_policy_run(
            &reopened,
            &published_later.run_artifact_id,
        )
        .expect("replay later alias policy run");
        assert_eq!(replayed_later.family_alias, later_alias);
        assert_eq!(replayed_later.revised_policy, final_policy);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn factor_warehouse_w2_pre_admission_projection_zero_decisions() {
        factor_warehouse_w2_family_alias_owner_complete();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn factor_warehouse_similarity_measurement_cohort_edge_restart_exact() {
        factor_warehouse_w2_family_alias_owner_complete();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn factor_warehouse_w2_resource_plan_cohort_policy_restart_exact() {
        factor_warehouse_w2_family_alias_owner_complete();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn factor_warehouse_w2_run_record_instance_complete() {
        factor_warehouse_w2_family_alias_owner_complete();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn factor_warehouse_alias_plan_before_holdout_exact() {
        factor_warehouse_w2_family_alias_owner_complete();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn factor_warehouse_selected_similarity_representative_alias_exact() {
        factor_warehouse_w2_family_alias_owner_complete();
    }

    #[cfg(target_os = "linux")]
    fn phase_one_immutable_ingestion_anchor() {
        let (factor, backtest, report, binding, _, data_registry, release, operators) =
            strict_factor_products_real_data_inner(false);
        let directory = tempfile::tempdir().expect("warehouse root");
        let config = alfars_persistence::FactorWarehouseConfig {
            format_version: alfars_persistence::WAREHOUSE_FORMAT_VERSION,
            research_namespace: "w1-real-owner-ingestion".into(),
            root: directory.path().to_path_buf(),
            max_artifact_bytes: 32 * 1024 * 1024,
            max_inline_metadata_bytes: 256 * 1024,
            max_batch_metadata_bytes: 1024 * 1024,
            max_batch_metadata_rows: 256,
            max_batch_candidates: 32,
            max_query_rows: 64,
            orphan_grace_micros: 1,
        };
        let store =
            alfars_persistence::FactorWarehouseStore::open(&config).expect("open local warehouse");
        store.initialize().expect("initialize local warehouse");
        let factor_json = serde_json::to_string(&factor).expect("factor owner encode");
        let backtest_json = backtest.encode().expect("backtest owner encode");
        let report_json = report.encode().expect("report owner encode");
        let binding_bytes = binding.encode_canonical().expect("binding owner encode");
        let first_context = alfars_persistence::ArtifactWriteContext {
            attempted_at_micros: 1,
            code_git_hash: "working-tree".into(),
        };
        let first = crate::factor_warehouse::prepare_phase_one_artifacts(
            &release,
            &operators,
            &factor_json,
            &data_registry,
            &backtest_json,
            &report_json,
            &binding_bytes,
            &store,
            &first_context,
        )
        .expect("prepare owner-valid Phase One payloads");
        assert_eq!(first.artifacts.len(), 7);
        assert_eq!(
            first.value_manifest.factor_value_artifact_id.as_str(),
            first.factor_value_artifact_id
        );
        assert_eq!(
            first.performance_snapshot.backtest_artifact_id.as_str(),
            first.backtest_artifact_id
        );
        assert_eq!(
            first
                .performance_snapshot
                .strict_report_artifact_id
                .as_str(),
            first.strict_report_artifact_id
        );
        assert_eq!(
            first
                .performance_snapshot
                .strict_binding_artifact_id
                .as_str(),
            first.strict_binding_artifact_id
        );
        assert!(matches!(
            store.open_artifact(&first.value_manifest.factor_value_artifact_id),
            Err(alfars_persistence::PersistenceError::NotFound)
        ));

        let family =
            alfars_warehouse::WarehouseForeignId::parse(report.deterministic_fingerprint.clone())
                .expect("family test id");
        let publication_context = alfars_persistence::ArtifactWriteContext {
            attempted_at_micros: 4,
            code_git_hash: "working-tree".into(),
        };
        let head = store
            .claim_namespace(&family, &publication_context)
            .expect("claim real owner namespace");
        let cohort_id = report.deterministic_fingerprint.clone();
        let row = |kind: alfars_persistence::WarehouseEntityKind,
                   entity_id: String,
                   subject_id: String,
                   semantic_version: &str,
                   payload: Vec<u8>,
                   source_fingerprint: String|
         -> alfars_persistence::WarehouseRow {
            alfars_persistence::WarehouseRow::draft(
                store.config().research_namespace.clone(),
                kind,
                entity_id,
                subject_id,
                Some(family.as_str().to_string()),
                Some(cohort_id.clone()),
                0,
                semantic_version,
                payload,
                source_fingerprint,
                &publication_context,
            )
            .expect("phase-one metadata row")
        };
        let definition_bytes = release
            .definition
            .encode_canonical()
            .expect("definition owner encode");
        let release_bytes = release.encode_canonical().expect("release owner encode");
        let mut rows = vec![
            row(
                alfars_persistence::WarehouseEntityKind::Definition,
                release.definition.id.as_str().to_string(),
                release.definition.id.as_str().to_string(),
                "factor-definition-1",
                definition_bytes,
                release.definition.id.as_str().to_string(),
            ),
            row(
                alfars_persistence::WarehouseEntityKind::Release,
                release.release.id.as_str().to_string(),
                release.release.id.as_str().to_string(),
                "factor-release-input-1",
                release_bytes,
                release.release.id.as_str().to_string(),
            ),
            row(
                alfars_persistence::WarehouseEntityKind::ValueManifest,
                first.value_manifest.id.as_str().to_string(),
                release.release.id.as_str().to_string(),
                "factor-value-manifest-1",
                alfars_persistence::WarehousePayloadRef::from_manifest(
                    first.artifacts[5].manifest(),
                    first.value_manifest.id.as_str(),
                )
                .expect("value manifest ref")
                .encode_canonical()
                .expect("value manifest ref encode"),
                first.value_manifest.id.as_str().to_string(),
            ),
            row(
                alfars_persistence::WarehouseEntityKind::PerformanceSnapshot,
                first.performance_snapshot.id.as_str().to_string(),
                release.release.id.as_str().to_string(),
                "performance-snapshot-2",
                alfars_persistence::WarehousePayloadRef::from_manifest(
                    first.artifacts[6].manifest(),
                    first.performance_snapshot.id.as_str(),
                )
                .expect("performance snapshot ref")
                .encode_canonical()
                .expect("performance snapshot ref encode"),
                first.performance_snapshot.id.as_str().to_string(),
            ),
        ];
        for artifact in &first.artifacts {
            rows.push(
                alfars_persistence::WarehouseRow::draft(
                    store.config().research_namespace.clone(),
                    alfars_persistence::WarehouseEntityKind::ArtifactCommit,
                    artifact.id().as_str().to_string(),
                    release.release.id.as_str().to_string(),
                    Some(family.as_str().to_string()),
                    Some(cohort_id.clone()),
                    0,
                    artifact.manifest().semantic_version.clone(),
                    serde_json::to_vec(artifact.manifest()).expect("artifact manifest encode"),
                    artifact.manifest().source_fingerprint.clone(),
                    &publication_context,
                )
                .expect("artifact commit row"),
            );
        }
        let batch = alfars_persistence::WarehouseBatchDraft::assemble(
            &store.config().research_namespace,
            alfars_persistence::WarehouseBatchTrigger::Cohort,
            family.clone(),
            head.batch_id.clone(),
            head.deterministic_fingerprint.clone(),
            rows,
            store.config().max_batch_metadata_rows,
            store.config().max_batch_metadata_bytes,
        )
        .expect("phase-one owner batch");
        let projection =
            crate::factor_warehouse::prepare_pre_admission_family_projection(&batch, &head)
                .expect("prepare owner-complete pre-admission projection");
        let prepared_batch = store
            .prepare_batch(batch, projection, &first.artifacts, &publication_context)
            .expect("prepare owner batch");
        store
            .publish_batch(&prepared_batch)
            .expect("publish owner batch atomically");
        let published_batch_id = store
            .committed_view()
            .expect("published owner view")
            .head()
            .batch_id
            .clone()
            .expect("published batch id");

        let expected_owner_payloads = [
            release.encode_canonical().expect("release bytes"),
            factor_json.as_bytes().to_vec(),
            backtest_json.as_bytes().to_vec(),
            report_json.as_bytes().to_vec(),
            binding_bytes.clone(),
            serde_json::to_vec(&first.value_manifest).expect("value manifest bytes"),
            serde_json::to_vec(&first.performance_snapshot).expect("performance snapshot bytes"),
        ];
        for (artifact, expected) in first.artifacts.iter().zip(expected_owner_payloads) {
            let mut reader = store
                .open_artifact(artifact.id())
                .expect("head-reachable owner artifact");
            let mut actual = Vec::new();
            std::io::Read::read_to_end(&mut reader, &mut actual).expect("stream owner artifact");
            assert_eq!(actual, expected);
        }

        let reopened = alfars_persistence::FactorWarehouseStore::open(&config)
            .expect("reopen local warehouse");
        reopened.initialize().expect("reinitialize local warehouse");
        let reopened_view = reopened
            .committed_view()
            .expect("reopened head and predecessor chain validate");
        assert_eq!(
            reopened_view.head().batch_id.as_ref(),
            Some(&published_batch_id),
            "restart must expose the exact published owner batch"
        );
        let reopened_ids = [
            (
                &first.artifacts[0],
                release.encode_canonical().expect("release bytes"),
            ),
            (&first.artifacts[1], factor_json.as_bytes().to_vec()),
            (&first.artifacts[2], backtest_json.as_bytes().to_vec()),
            (&first.artifacts[3], report_json.as_bytes().to_vec()),
            (&first.artifacts[4], binding_bytes.clone()),
        ];
        let mut reopened_payloads = Vec::with_capacity(reopened_ids.len());
        for (artifact, expected) in reopened_ids {
            let mut reader = reopened
                .open_artifact(artifact.id())
                .expect("restart opens the head-reachable owner artifact");
            let mut actual = Vec::new();
            std::io::Read::read_to_end(&mut reader, &mut actual)
                .expect("restart streams owner artifact");
            assert_eq!(actual, expected, "restart owner bytes must be exact");
            reopened_payloads.push(actual);
        }
        let reopened_release = crate::factor_warehouse::replay_committed_release(
            &reopened,
            first.artifacts[0].id(),
            &operators,
        )
        .expect("restart owner-decodes FactorReleaseInput");
        assert_eq!(reopened_release.release().id, release.release.id);
        let reopened_factor = FactorValueRecord::decode(
            std::str::from_utf8(&reopened_payloads[1]).expect("factor UTF-8"),
            Some(&data_registry),
        )
        .expect("restart owner-decodes FactorValueRecord");
        let reopened_backtest = FactorBacktestRecord::decode(
            std::str::from_utf8(&reopened_payloads[2]).expect("backtest UTF-8"),
        )
        .expect("restart owner-decodes FactorBacktestRecord");
        let reopened_report = alfars_diag::StrictFactorTestReport::decode(
            std::str::from_utf8(&reopened_payloads[3]).expect("report UTF-8"),
        )
        .expect("restart owner-decodes StrictFactorTestReport");
        let reopened_binding =
            alfars_diag::StrictFactorTestBinding::decode_canonical(&reopened_payloads[4])
                .expect("restart owner-decodes StrictFactorTestBinding");
        assert_eq!(reopened_factor, factor);
        assert_eq!(reopened_backtest, backtest);
        assert_eq!(reopened_report, report);
        assert_eq!(reopened_binding, binding);
        let second_context = alfars_persistence::ArtifactWriteContext {
            attempted_at_micros: 2,
            code_git_hash: "another-process-build".into(),
        };
        let second = crate::factor_warehouse::prepare_phase_one_artifacts(
            &release,
            &operators,
            &factor_json,
            &data_registry,
            &backtest_json,
            &report_json,
            &binding_bytes,
            &reopened,
            &second_context,
        )
        .expect("restart re-encodes owner payloads without process memory");
        assert_eq!(
            [
                first.release_input_artifact_id,
                first.factor_value_artifact_id,
                first.backtest_artifact_id,
                first.strict_report_artifact_id,
                first.strict_binding_artifact_id,
            ],
            [
                second.release_input_artifact_id,
                second.factor_value_artifact_id,
                second.backtest_artifact_id,
                second.strict_report_artifact_id,
                second.strict_binding_artifact_id,
            ]
        );
        assert_eq!(first.value_manifest, second.value_manifest);
        assert_eq!(first.performance_snapshot, second.performance_snapshot);

        let mut tampered: serde_json::Value =
            serde_json::from_str(&factor_json).expect("factor JSON value");
        tampered["provenance"]["deterministic_fingerprint"] =
            serde_json::Value::String("0".repeat(64));
        let tampered_json = serde_json::to_string(&tampered).expect("tampered owner encode");
        assert!(
            crate::factor_warehouse::prepare_phase_one_artifacts(
                &release,
                &operators,
                &tampered_json,
                &data_registry,
                &backtest_json,
                &report_json,
                &binding_bytes,
                &reopened,
                &alfars_persistence::ArtifactWriteContext {
                    attempted_at_micros: 3,
                    code_git_hash: "tamper-attempt".into(),
                },
            )
            .is_err()
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn factor_warehouse_ingestion_owner_payload_no_rerun() {
        phase_one_immutable_ingestion_anchor();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn factor_warehouse_strict_binding_restart_owner_exact() {
        phase_one_immutable_ingestion_anchor();
    }

    #[test]
    fn factor_warehouse_strict_binding_foreign_label_rejected() {
        let (_, _, _, mut binding, _, _, _, _) = strict_factor_products_real_data_inner(false);
        binding.label.source_payload_fingerprint = "f".repeat(64);
        assert!(
            binding.validate().is_err(),
            "a foreign label cannot be substituted under an existing binding"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn factor_warehouse_performance_binding_owner_format2_exact() {
        phase_one_immutable_ingestion_anchor();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn factor_warehouse_phase_one_artifact_ingestion_no_rerun() {
        phase_one_immutable_ingestion_anchor();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn factor_warehouse_parquet_owner_payload_restart_real_data() {
        phase_one_immutable_ingestion_anchor();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn factor_warehouse_committed_release_replay_only_after_reachability() {
        phase_one_immutable_ingestion_anchor();
    }

    #[test]
    fn factor_backtest_run_signed_t2_real_data() {
        let _ = strict_factor_products_real_data();
    }

    #[test]
    fn factor_backtest_nested_tamper_rejected() {
        let (record, _) = strict_factor_products_real_data();
        let mut tampered = record;
        tampered.result.net_pnl[2] += 1.0;
        tampered.deterministic_fingerprint = tampered
            .computed_fingerprint()
            .expect("outer fingerprint can be recomputed");
        assert!(tampered.encode().is_err());
    }

    #[test]
    fn factor_backtest_config_result_financial_binding() {
        let (record, _) = strict_factor_products_real_data();
        let mut tampered = record;
        tampered.config.participation_cap *= 0.5;
        tampered.deterministic_fingerprint = tampered
            .computed_fingerprint()
            .expect("outer fingerprint can be recomputed");
        assert!(tampered.encode().is_err());
    }

    #[test]
    fn factor_backtest_alpha_baseline_cost_profile_fixed() {
        let costs = alfars_executor::FactorCostProfile::AlphaBaseline.resolve();
        assert_eq!(costs.buy_fee.to_bits(), 0.0005_f64.to_bits());
        assert_eq!(costs.sell_fee.to_bits(), 0.0015_f64.to_bits());
        assert_eq!(costs.buy_slippage.to_bits(), 0.001_f64.to_bits());
        assert_eq!(costs.sell_slippage.to_bits(), 0.001_f64.to_bits());
        let (record, _) = strict_factor_products_real_data();
        assert_eq!(
            record.config.cost_profile,
            alfars_executor::FactorCostProfile::AlphaBaseline
        );
        record
            .verify_owner_integrity()
            .expect("fixed profile is bound to the serial result");
    }

    #[test]
    fn factor_backtest_run_owner_and_dependency_wired() {
        let (record, report) = strict_factor_products_real_data();
        assert_eq!(record.config.engine, FactorBacktestEngine::CpuSerialT2);
        assert_eq!(
            report.backtest_fingerprint,
            record.deterministic_fingerprint
        );
        record
            .verify_owner_integrity()
            .expect("Lab-owned envelope joins owner artifacts");
    }

    #[test]
    fn factor_backtest_resource_limit_preallocation() {
        let (record, _) = strict_factor_products_real_data();
        let plan = &record.resource_plan;
        assert!(plan.planned_peak_bytes <= plan.max_task_allocation_bytes);
        assert_eq!(plan.allocations.len(), 9);
        assert!(plan.allocations.iter().all(|row| {
            row.requested_capacity_bytes > 0
                && row.requested_capacity_bytes == row.allocation_budget_bytes
                && row.live_after_bytes <= plan.max_task_allocation_bytes
        }));
        assert!(matches!(
            factor_allocation_plan(record.dates.len(), record.instruments.len(), 1),
            Err(LabError::ResourceLimit { .. })
        ));
        assert!(matches!(
            alfars_expr::legacy::qcut::signed_top_bottom_weights(&record.qcut_labels, 1),
            Err(alfars_expr::FactorError::ResourceLimit { .. })
        ));
    }

    #[test]
    fn factor_backtest_weights_lagged_exactly_once() {
        let (record, _) = strict_factor_products_real_data();
        assert_eq!(
            record.weight_execution.provenance.lag,
            alfars_executor::legacy::serial_matrix::FactorLag::OneSession
        );
        assert_eq!(
            record.weight_execution.row_states[0],
            alfars_executor::legacy::serial_matrix::WeightRowState::NoExecution(
                alfars_executor::legacy::serial_matrix::NoExecutionReason::UpstreamLag
            )
        );
        assert!(
            record.long_short_weights.weights[..record.instruments.len()]
                .iter()
                .all(|weight| *weight == 0.0)
        );
    }

    #[test]
    fn factor_backtest_no_downstream_lag_symbols() {
        let (record, _) = strict_factor_products_real_data();
        let expr_matrix = alfars_expr::legacy::qcut::factor_weight_matrix(
            &record.qcut_labels,
            alfars_expr::legacy::qcut::FactorWeightSubject::LongShort,
            u64::MAX,
        )
        .expect("Expr long-short matrix");
        assert_eq!(record.long_short_weights, expr_matrix);
        assert_eq!(
            record.weight_execution.provenance.signed_panel_fingerprint,
            expr_matrix.payload_fingerprint
        );
    }

    #[test]
    fn t1_t2_shared_long_short_weight_fingerprint() {
        let (_, record, report, _, screen, _, _, _) = strict_factor_products_real_data_inner(true);
        let screen = screen.expect("combined graph publishes T1 prefilter");
        assert_eq!(
            screen.long_short_weight_matrix.payload_fingerprint,
            record.long_short_weights.payload_fingerprint
        );
        assert_eq!(screen.long_short_weight_matrix, record.long_short_weights);
        assert_eq!(
            screen.long_short_weight_matrix.qcut_label_fingerprint,
            record.qcut_labels.payload_fingerprint
        );
        assert_eq!(
            report.prefilter_fingerprint.as_deref(),
            Some(screen.deterministic_fingerprint.as_str())
        );
    }

    #[test]
    fn phase_one_source_names_have_no_version_suffix() {
        let sources = [
            include_str!("../data/factor_state.rs"),
            include_str!("../diag/factor_evidence.rs"),
            include_str!("../executor/serial_matrix.rs"),
            include_str!("../expr/qcut.rs"),
            include_str!("records.rs"),
            include_str!("scheduler.rs"),
            include_str!("../../alfars-py/src/lib.rs"),
            include_str!("../../alfars-py/src/conversions.rs"),
            include_str!("../../alfars-py/src/diag.rs"),
            include_str!("../../alfars-py/src/factor.rs"),
            include_str!("../../alfars-py/src/factor_warehouse.rs"),
            include_str!("../../alfars-py/src/lab.rs"),
        ];
        let grandfathered = [
            // Literal names used only by negative retirement anchors.
            "FactorEconomicInputV1",
            "FactorEconomicEvidenceV1",
            "FactorPrefilterEvidenceV1",
            "StrictFactorTestReportV1",
        ];
        let versioned =
            regex::Regex::new(r"\b[A-Za-z_][A-Za-z0-9_]*V[0-9]+\b").expect("source-name regex");
        let versioned_declaration = regex::Regex::new(
            r"\b(?:fn|struct|enum|type|const)\s+[A-Za-z_][A-Za-z0-9_]*_v[0-9]+\b",
        )
        .expect("source-declaration regex");
        for source in sources {
            for found in versioned.find_iter(source).map(|hit| hit.as_str()) {
                assert!(
                    grandfathered.contains(&found),
                    "Phase-One source identifier retains a format suffix: {found}"
                );
            }
            assert!(
                !versioned_declaration.is_match(source),
                "Phase-One source declaration retains a lowercase version suffix"
            );
        }
    }

    #[test]
    fn factor_backtest_record_roundtrip_complete() {
        let (record, _) = strict_factor_products_real_data();
        let encoded = record.encode().expect("record encode");
        let decoded = FactorBacktestRecord::decode(&encoded).expect("record decode");
        assert_eq!(decoded, record);
        decoded
            .verify_owner_integrity()
            .expect("all nested owner joins validate");
    }

    #[test]
    fn factor_backtest_record_tamper_rejected() {
        let (mut record, _) = strict_factor_products_real_data();
        record.long_short_weights.weights[record.instruments.len()] += 1.0e-6;
        record.deterministic_fingerprint = record.computed_fingerprint().expect("outer hash");
        assert!(
            record.encode().is_err(),
            "nested payload cannot be blessed by the outer hash"
        );
    }

    #[test]
    fn factor_backtest_owner_identity_and_input_joins_reject_tamper() {
        let (record, _) = strict_factor_products_real_data();
        let rehash_record = |record: &mut FactorBacktestRecord| {
            record.deterministic_fingerprint = record
                .computed_fingerprint()
                .expect("outer record fingerprint");
        };
        let rehash_result = |record: &mut FactorBacktestRecord| {
            record.result.payload_fingerprint = record
                .result
                .computed_payload_fingerprint()
                .expect("serial result fingerprint");
            rehash_record(record);
        };

        for noncanonical in ["0", "01"] {
            let mut tampered = record.clone();
            tampered.factor_id = noncanonical.into();
            tampered.config.expected_factor_id = noncanonical.into();
            rehash_record(&mut tampered);
            assert!(
                tampered.encode().is_err(),
                "noncanonical factor id {noncanonical:?} must reject"
            );
        }

        let mut factor_key = record.clone();
        factor_key
            .config
            .expected_base_factor_key
            .push_str("-foreign");
        rehash_record(&mut factor_key);
        assert!(factor_key.encode().is_err());

        let mut qcut_identity = record.clone();
        qcut_identity
            .qcut_labels
            .factor_instance
            .push_str("-foreign");
        qcut_identity.qcut_labels.payload_fingerprint = qcut_identity
            .qcut_labels
            .computed_payload_fingerprint()
            .expect("qcut carrier fingerprint");
        rehash_record(&mut qcut_identity);
        assert!(qcut_identity.encode().is_err());

        let mut signed_input = record.clone();
        signed_input
            .result
            .input_versions
            .signed_weights
            .factor_instance
            .push_str("-foreign");
        signed_input.result.input_versions.fingerprint = signed_input
            .result
            .input_versions
            .computed_fingerprint()
            .expect("input-version fingerprint");
        rehash_result(&mut signed_input);
        assert!(signed_input.encode().is_err());

        let mut state_input = record.clone();
        state_input
            .result
            .input_versions
            .state_payload_fingerprint
            .push_str("-foreign");
        state_input.result.input_versions.fingerprint = state_input
            .result
            .input_versions
            .computed_fingerprint()
            .expect("input-version fingerprint");
        rehash_result(&mut state_input);
        assert!(state_input.encode().is_err());

        let mut measurement = record.clone();
        measurement.result.measurement.measured[0] = true;
        measurement.result.measurement.exclusion[0] = None;
        measurement.result.measurement.payload_fingerprint = measurement
            .result
            .measurement
            .computed_payload_fingerprint()
            .expect("measurement fingerprint");
        rehash_result(&mut measurement);
        assert!(measurement.encode().is_err());

        let mut annualization = record.clone();
        annualization.result.annualization.periods_per_year += 1.0;
        rehash_result(&mut annualization);
        assert!(annualization.encode().is_err());

        let mut calendar_join = record.clone();
        calendar_join
            .result
            .input_versions
            .close
            .calendar
            .content_fingerprint
            .push_str("-foreign");
        calendar_join.result.input_versions.fingerprint = calendar_join
            .result
            .input_versions
            .computed_fingerprint()
            .expect("input-version fingerprint");
        rehash_result(&mut calendar_join);
        assert!(calendar_join.encode().is_err());
    }

    #[test]
    fn factor_backtest_config_fixed_declarations() {
        let (record, _) = strict_factor_products_real_data();
        let config = &record.config;
        assert_eq!(config.engine, FactorBacktestEngine::CpuSerialT2);
        assert_eq!(config.lag, FactorLag::OneSession);
        assert_eq!(config.schedule, alfars_executor::RebalanceSchedule::Daily);
        assert_eq!(
            config.cost_profile,
            alfars_executor::FactorCostProfile::AlphaBaseline
        );
        assert_eq!(
            config.order_execution_model.benchmark,
            alfars_executor::legacy::serial_matrix::ExecutionBenchmark::CanonicalDailyVwap
        );
        config.validate().expect("closed strict declaration");

        let fixed = config
            .test_declaration_fingerprint()
            .expect("fixed test declaration");
        let mut another_candidate = config.clone();
        another_candidate.expected_factor_id = "2".to_string();
        another_candidate.expected_base_factor_key = "another-factor-key".to_string();
        another_candidate.expected_direction = FactorDirection::Reverse;
        assert_eq!(
            fixed,
            another_candidate
                .test_declaration_fingerprint()
                .expect("candidate-independent test declaration")
        );
        another_candidate.bins += 1;
        assert_ne!(
            fixed,
            another_candidate
                .test_declaration_fingerprint()
                .expect("methodology-changing test declaration")
        );
    }

    #[test]
    fn factor_backtest_cpu_no_fallback() {
        let (record, _) = strict_factor_products_real_data();
        assert_eq!(record.config.engine, FactorBacktestEngine::CpuSerialT2);
        let mut unsupported = record.config.clone();
        unsupported.engine = FactorBacktestEngine::CpuSerialT2;
        unsupported
            .validate()
            .expect("the only inhabited engine is CPU serial T2");
        let encoded = serde_json::to_string(&record.config).expect("config encode");
        assert!(!encoded.contains("Gpu"));
        assert!(!encoded.contains("MatrixScreen"));
    }

    #[test]
    fn factor_backtest_chronological_ranges_and_global_replay() {
        let (record, _) = strict_factor_products_real_data();
        assert!(record.evaluation.within_run_non_overlap);
        let mut ranges = record
            .evaluation
            .folds
            .iter()
            .flat_map(|fold| [&fold.train, &fold.validation])
            .collect::<Vec<_>>();
        ranges.push(&record.evaluation.final_holdout);
        assert!(
            ranges
                .windows(2)
                .all(|pair| pair[0].last_series_index < pair[1].first_series_index)
        );
        for range in ranges {
            let replay = alfars_executor::legacy::serial_matrix::summarize_additive_range(
                &record.result,
                DateRange::new(
                    range.factor_range.start.date(),
                    range.factor_range.end.date(),
                )
                .expect("ordered range"),
            );
            assert!(replay.is_ok());
        }
    }

    #[test]
    fn factor_backtest_idempotent_and_isolated() {
        let (first, _) = strict_factor_products_real_data();
        let encoded = first.encode().expect("first encode");
        let second = FactorBacktestRecord::decode(&encoded).expect("isolated decode");
        assert_eq!(
            first.deterministic_fingerprint,
            second.deterministic_fingerprint
        );
        assert_eq!(
            first.result.payload_fingerprint,
            second.result.payload_fingerprint
        );
    }

    #[test]
    fn factor_backtest_t1_prefilter_noncontrolling() {
        let (_, report) = strict_factor_products_real_data();
        assert!(report.prefilter_fingerprint.is_none());
        assert!(matches!(
            report.completion,
            alfars_diag::FactorEvidenceCompletion::Complete
        ));
    }

    #[test]
    fn factor_backtest_executor_result_lossless() {
        let (record, _) = strict_factor_products_real_data();
        record
            .result
            .validate_integrity()
            .expect("Executor carrier validates");
        assert_eq!(record.result.dates, record.dates);
        assert_eq!(record.result.instruments, record.instruments);
        assert_eq!(
            record.result.qcut_label_ref,
            to_executor_qcut_label_id(&record.qcut_labels.as_id())
        );
    }

    #[test]
    fn factor_test_config_first_graph_constructible() {
        let factor = TaskId::new("factor");
        let backtest = TaskId::new("factor-backtest");
        let diag = TaskId::new("factor-test");
        let graph = TaskGraph {
            tasks: vec![
                TaskSpec {
                    id: factor.clone(),
                    kind: TaskKind::FactorRun,
                    inputs: vec![],
                    outputs: vec![],
                    retry: no_retry(),
                    depends_on: vec![],
                },
                TaskSpec {
                    id: backtest.clone(),
                    kind: TaskKind::FactorBacktestRun,
                    inputs: vec![],
                    outputs: vec![],
                    retry: no_retry(),
                    depends_on: vec![factor.clone()],
                },
                TaskSpec {
                    id: diag.clone(),
                    kind: TaskKind::DiagRun,
                    inputs: vec![],
                    outputs: vec![],
                    retry: no_retry(),
                    depends_on: vec![factor.clone(), backtest.clone()],
                },
            ],
            edges: vec![
                (factor.clone(), backtest.clone()),
                (factor, diag.clone()),
                (backtest, diag),
            ],
            version: "strict-factor-test.v1".into(),
            concurrency_rules: vec![],
        };
        assert_eq!(
            graph
                .tasks
                .iter()
                .filter(|task| task.kind == TaskKind::FactorBacktestRun)
                .count(),
            1
        );
        assert_eq!(
            graph.tasks.last().map(|task| task.kind),
            Some(TaskKind::DiagRun)
        );
    }

    #[test]
    fn matrix_screen_dependency_form_parity() {
        let factor = TaskId::new("factor");
        let matrix = TaskSpec {
            id: TaskId::new("prefilter"),
            kind: TaskKind::MatrixScreenRun,
            inputs: vec![],
            outputs: vec![],
            retry: no_retry(),
            depends_on: vec![factor.clone()],
        };
        let strict = TaskSpec {
            id: TaskId::new("strict"),
            kind: TaskKind::FactorBacktestRun,
            inputs: vec![],
            outputs: vec![],
            retry: no_retry(),
            depends_on: vec![factor],
        };
        assert_eq!(matrix.depends_on, strict.depends_on);
        assert_ne!(matrix.kind, strict.kind);
    }

    #[test]
    fn factor_backtest_qcut_labels_and_signed_provenance_lossless() {
        let (record, _) = strict_factor_products_real_data();
        let label_ref = to_executor_qcut_label_id(&record.qcut_labels.as_id());
        assert_eq!(label_ref, record.weight_execution.provenance.qcut_label_ref);
        assert_eq!(label_ref, record.result.qcut_label_ref);
        assert_eq!(
            record.factor_instance,
            record.weight_execution.provenance.factor_instance
        );
    }

    #[test]
    fn factor_backtest_leading_formation_off_by_one() {
        let (record, _) = strict_factor_products_real_data();
        let first_active = record
            .weight_execution
            .row_states
            .iter()
            .position(|state| {
                matches!(
                    state,
                    alfars_executor::legacy::serial_matrix::WeightRowState::Active
                )
            })
            .expect("active row");
        assert!(first_active >= 1);
        assert!(
            record.weight_execution.row_states[..first_active]
                .iter()
                .all(|state| {
                    matches!(
                        state,
                        alfars_executor::legacy::serial_matrix::WeightRowState::NoExecution(_)
                    )
                })
        );
        assert!(
            record.weight_execution.row_states[first_active..]
                .iter()
                .all(|state| matches!(
                    state,
                    alfars_executor::legacy::serial_matrix::WeightRowState::Active
                ))
        );
    }

    #[test]
    fn factor_backtest_terminal_sources_fixed_unavailable() {
        let (record, _) = strict_factor_products_real_data();
        assert!(matches!(
            record.state.mandatory_exit_source,
            alfars_data::legacy::research::TerminalEvidenceSource::Unavailable {
                reason: alfars_data::legacy::research::TerminalEvidenceUnavailableReason::NotRegisteredForRun
            }
        ));
        assert!(matches!(
            record.state.terminal_recovery_source,
            alfars_data::legacy::research::TerminalEvidenceSource::Unavailable {
                reason: alfars_data::legacy::research::TerminalEvidenceUnavailableReason::NotRegisteredForRun
            }
        ));
        assert_eq!(
            record.config.trading_constraints.delisting,
            alfars_executor::legacy::serial_matrix::DelistingPolicy::FailClosedLivePosition
        );
        assert!(record.state.delisting_evidence.is_empty());
        assert!(record.result.terminal_pnl.iter().all(|value| *value == 0.0));
        assert!(
            record
                .result
                .terminal_position_adjustment
                .quantities
                .iter()
                .all(|value| *value == 0.0)
        );
        assert!(record.result.delisting_resolutions.is_empty());
        assert!(record.state.cells.iter().all(|cell| {
            cell.market != Some(alfars_data::legacy::research::MarketTradableState::Delisted)
        }));

        let assert_fixed_unavailable_reject =
            |result: &alfars_executor::legacy::serial_matrix::SerialFactorResult| {
                let error = result
                    .validate_integrity()
                    .expect_err("fixed-unavailable terminal tamper must reject");
                assert!(
                    format!("{error:?}").contains("fixed-unavailable terminal carriers"),
                    "unexpected error: {error:?}"
                );
            };

        let mut pnl_tamper = record.result.clone();
        pnl_tamper.terminal_pnl[0] = 1.0;
        pnl_tamper.payload_fingerprint = pnl_tamper
            .computed_payload_fingerprint()
            .expect("re-fingerprint terminal-PnL tamper");
        assert_fixed_unavailable_reject(&pnl_tamper);

        let mut adjustment_tamper = record.result.clone();
        adjustment_tamper.terminal_position_adjustment.quantities[0] = 1.0;
        adjustment_tamper
            .terminal_position_adjustment
            .payload_fingerprint = adjustment_tamper
            .terminal_position_adjustment
            .computed_payload_fingerprint()
            .expect("re-fingerprint terminal-position tamper");
        adjustment_tamper.payload_fingerprint = adjustment_tamper
            .computed_payload_fingerprint()
            .expect("re-fingerprint result after terminal-position tamper");
        assert_fixed_unavailable_reject(&adjustment_tamper);

        let mut resolution_tamper = record.result.clone();
        resolution_tamper
            .delisting_resolutions
            .push(alfars_executor::legacy::serial_matrix::DelistingResolution {
                date: resolution_tamper.dates[0],
                instrument: resolution_tamper.instruments[0],
                evidence_fingerprint: "forged-terminal-evidence".into(),
                kind: alfars_executor::legacy::serial_matrix::DelistingResolutionKind::ExecutedMandatoryExit {
                    prior_position: 1.0,
                    liquidation_delta: -1.0,
                    raw_execution_price: 1.0,
                    research_execution_price: 1.0,
                    adjustment_lineage_fingerprint: "forged-adjustment-lineage".into(),
                },
            });
        resolution_tamper.payload_fingerprint = resolution_tamper
            .computed_payload_fingerprint()
            .expect("re-fingerprint terminal-resolution tamper");
        assert_fixed_unavailable_reject(&resolution_tamper);
    }

    #[test]
    fn factor_backtest_explicit_peak_budget_and_data_subbudget() {
        let (record, _) = strict_factor_products_real_data();
        assert_eq!(
            record.config.max_task_allocation_bytes,
            record.resource_plan.max_task_allocation_bytes
        );
        let serial = record
            .resource_plan
            .allocations
            .iter()
            .find(|row| row.stage == FactorAllocationStage::SerialMatrix)
            .expect("serial allocation row");
        assert_eq!(
            record.result.max_task_allocation_bytes,
            serial.allocation_budget_bytes
        );
        assert!(
            record
                .resource_plan
                .allocations
                .iter()
                .all(|row| row.live_after_bytes <= record.config.max_task_allocation_bytes)
        );
    }

    #[test]
    #[ignore = "explicit full-market multi-year memory measurement; run alone on the target CPU host"]
    fn factor_backtest_full_market_multiyear_real_resource_measurement() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let configured = std::env::var_os("ALFARS_PYTHON").map(std::path::PathBuf::from);
        let local = root.join(".venv/bin/python");
        let python = configured.unwrap_or_else(|| {
            assert!(
                local.is_file(),
                "resource measurement requires ALFARS_PYTHON or .venv/bin/python"
            );
            local
        });
        let output = std::process::Command::new(python)
            .current_dir(&root)
            .args([
                "-m",
                "pytest",
                "-q",
                "-s",
                "tests/factor_backtest_resource_measurement.py::test_factor_backtest_full_market_multiyear_real_resource_measurement",
            ])
            .output()
            .expect("launch real full-market multi-year resource measurement");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        print!("{stdout}");
        assert!(
            output.status.success()
                && stdout.contains("B14_RESOURCE_MEASUREMENT")
                && stdout.contains("1 passed"),
            "real pipeline resource measurement failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
    }

    #[test]
    fn factor_backtest_c12_basis_lineage_matrix() {
        let (record, _) = strict_factor_products_real_data();
        assert_eq!(
            record.config.price_coordinate,
            FactorResearchPriceCoordinate::BackwardAdjustedFirstValid
        );
        assert!(matches!(
            record.result.input_versions.close.price_basis,
            alfars_data::legacy::research::StablePriceBasis::BackwardAdjusted { .. }
        ));
        assert!(matches!(
            record.result.input_versions.execution_price.price_basis,
            alfars_data::legacy::research::StablePriceBasis::BackwardAdjusted { .. }
        ));
        assert_eq!(
            record.result.input_versions.raw_amount.price_basis,
            alfars_data::legacy::research::StablePriceBasis::Raw
        );
    }

    #[test]
    fn factor_backtest_suspension_mark_resume_gap_once() {
        let result = alfars_executor::legacy::serial_matrix::serial_matrix_signed_factor(
            &[0.0, 0.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
            &[
                alfars_executor::legacy::serial_matrix::WeightRowState::NoExecution(
                    alfars_executor::legacy::serial_matrix::NoExecutionReason::UpstreamLag,
                ),
                alfars_executor::legacy::serial_matrix::WeightRowState::Active,
                alfars_executor::legacy::serial_matrix::WeightRowState::Active,
                alfars_executor::legacy::serial_matrix::WeightRowState::Active,
            ],
            &[10.0, 10.0, 10.0, 10.0, f64::NAN, 10.0, 12.0, 10.0],
            &[10.0, 10.0, 10.0, 10.0, f64::NAN, 10.0, 12.0, 10.0],
            &[
                alfars_executor::TradableState::Normal,
                alfars_executor::TradableState::Normal,
                alfars_executor::TradableState::Normal,
                alfars_executor::TradableState::Normal,
                alfars_executor::TradableState::Suspended,
                alfars_executor::TradableState::Normal,
                alfars_executor::TradableState::Normal,
                alfars_executor::TradableState::Normal,
            ],
            4,
            2,
            &alfars_executor::MatrixCostDecl {
                buy_fee: 0.0,
                sell_fee: 0.0,
                buy_slippage: 0.0,
                sell_slippage: 0.0,
            },
            alfars_executor::legacy::serial_matrix::FixedBooksizeAdditive { booksize: 1.0 },
        )
        .expect("suspension/resumption recurrence");
        assert_eq!(result.holding_pnl[2], 0.0);
        assert!((result.holding_pnl[3] - 0.2).abs() < 1.0e-12);
    }

    #[test]
    fn factor_backtest_public_carriers_compile() {
        fn assert_serde<T: serde::Serialize + for<'de> serde::Deserialize<'de>>() {}
        assert_serde::<FactorBacktestSpec>();
        assert_serde::<FactorBacktestRecord>();
        assert_serde::<FactorBacktestResourcePlan>();
    }

    #[test]
    fn factor_backtest_legacy_shapes_absent() {
        let (record, _) = strict_factor_products_real_data();
        let encoded = record.encode().expect("record encode");
        for retired in [
            "MatrixScreenRun",
            "GpuFactorBacktest",
            "CompoundFactorReturn",
        ] {
            assert!(!encoded.contains(retired));
        }
        let mut value = serde_json::to_value(&record.config).expect("config value");
        value
            .as_object_mut()
            .expect("object")
            .insert("warmup".into(), serde_json::json!(0));
        assert!(serde_json::from_value::<FactorBacktestSpec>(value).is_err());
    }

    #[test]
    fn factor_backtest_task_report_catalog() {
        let (record, _) = strict_factor_products_real_data();
        assert_eq!(
            serde_json::to_string(&TaskKind::FactorBacktestRun).expect("kind"),
            "\"FactorBacktestRun\""
        );
        let report = crate::Report::FactorBacktest(record.clone());
        let crate::Report::FactorBacktest(decoded) = report else {
            panic!("wrong report variant")
        };
        assert_eq!(
            decoded.deterministic_fingerprint,
            record.deterministic_fingerprint
        );
    }

    #[test]
    fn factor_backtest_artifact_dispatch_roundtrip() {
        let (record, _) = strict_factor_products_real_data();
        let artifact = format!("factorbacktest:{}", record.encode().expect("encode"));
        let decoded = FactorBacktestRecord::decode(
            artifact
                .strip_prefix("factorbacktest:")
                .expect("dispatch prefix"),
        )
        .expect("dispatch decode");
        assert_eq!(decoded, record);
    }

    #[test]
    fn serial_matrix_signed_additive_report_metrics_handcalc() {
        let (record, _) = strict_factor_products_real_data();
        let measured = record
            .result
            .measurement
            .measured
            .iter()
            .enumerate()
            .filter_map(|(index, measured)| measured.then_some(index))
            .collect::<Vec<_>>();
        let cumulative = measured
            .iter()
            .map(|index| record.result.returns[*index])
            .sum::<f64>();
        let alfars_executor::legacy::serial_matrix::AdditiveMetric::Measured {
            value,
            observation_count,
        } = record.result.performance.cumulative_return
        else {
            panic!("cumulative additive return must be measured")
        };
        assert_eq!(value.to_bits(), cumulative.to_bits());
        assert_eq!(observation_count, measured.len());
        assert_eq!(
            record
                .result
                .normalized_wealth
                .last()
                .copied()
                .expect("wealth"),
            1.0 + record.result.returns.iter().sum::<f64>()
        );
    }

    #[test]
    fn serial_matrix_additive_range_summary_matches_owner() {
        let (record, _) = strict_factor_products_real_data();
        let holdout = &record.evaluation.final_holdout;
        let replay = alfars_executor::summarize_additive_range(
            &record.result,
            DateRange::new(
                holdout.economic_range.start.date(),
                holdout.economic_range.end.date(),
            )
            .expect("ordered holdout"),
        )
        .expect("Executor range summary");
        assert_eq!(replay, holdout.economic);
    }

    #[test]
    fn serial_matrix_signed_missing_declarations_fail_closed() {
        let (mut record, _) = strict_factor_products_real_data();
        record.config.max_task_allocation_bytes = 0;
        record.deterministic_fingerprint = record.computed_fingerprint().expect("outer hash");
        assert!(record.encode().is_err());
    }

    #[test]
    fn serial_matrix_one_execution_model_only() {
        let (record, _) = strict_factor_products_real_data();
        assert_eq!(
            record.config.order_execution_model,
            alfars_executor::legacy::serial_matrix::OrderExecutionModel {
                benchmark:
                    alfars_executor::legacy::serial_matrix::ExecutionBenchmark::CanonicalDailyVwap,
                sizing: alfars_executor::legacy::serial_matrix::SizingPolicy::ContinuousSizing,
            }
        );
        let encoded = serde_json::to_value(&record.config).expect("config value");
        assert_eq!(encoded.get("order_execution_model").map(|_| 1), Some(1));
        assert!(encoded.get("benchmark").is_none());
        assert!(encoded.get("sizing").is_none());
    }

    #[test]
    fn serial_matrix_canonical_daily_vwap_model_only() {
        let (record, _) = strict_factor_products_real_data();
        assert_eq!(
            record.config.order_execution_model.benchmark,
            alfars_executor::legacy::serial_matrix::ExecutionBenchmark::CanonicalDailyVwap
        );
        let mut invalid = record.config.clone();
        invalid.order_execution_model.benchmark =
            alfars_executor::legacy::serial_matrix::ExecutionBenchmark::Close;
        assert!(invalid.validate().is_err());
    }

    #[test]
    fn serial_matrix_signed_research_caliber_self_describing() {
        let (record, _) = strict_factor_products_real_data();
        assert_eq!(record.return_caliber, record.result.caliber);
        assert_eq!(
            record.return_caliber.booksize.to_bits(),
            1_000_000.0_f64.to_bits()
        );
        assert_eq!(
            record.result.denominator_flag,
            alfars_executor::legacy::serial_matrix::DenominatorFlag::FixedBooksizeValidated
        );
        assert_eq!(record.result.semantics_version, "serial-signed-factor.v1");
    }

    #[test]
    fn serial_matrix_checked_size_preflight() {
        let (mut record, _) = strict_factor_products_real_data();
        record.result.returns.pop();
        record.result.payload_fingerprint = record
            .result
            .computed_payload_fingerprint()
            .expect("outer result hash");
        assert!(record.result.validate_integrity().is_err());
    }

    #[test]
    fn serial_matrix_task_allocation_limit_required() {
        let (mut record, _) = strict_factor_products_real_data();
        record.result.max_task_allocation_bytes = 0;
        record.result.payload_fingerprint = record
            .result
            .computed_payload_fingerprint()
            .expect("outer result hash");
        assert!(record.result.validate_integrity().is_err());
    }

    #[test]
    fn serial_matrix_versioned_input_lineage_preflight() {
        let (mut record, _) = strict_factor_products_real_data();
        record
            .result
            .validate_integrity()
            .expect("versioned inputs validate");
        record
            .result
            .input_versions
            .state_payload_fingerprint
            .push_str("-tampered");
        record.result.payload_fingerprint = record
            .result
            .computed_payload_fingerprint()
            .expect("outer result hash");
        assert!(record.result.validate_integrity().is_err());
    }

    #[test]
    fn serial_matrix_adjusted_market_raw_state_amount_role_preflight() {
        let (record, _) = strict_factor_products_real_data();
        assert!(matches!(
            record.result.input_versions.close.price_basis,
            alfars_data::legacy::research::StablePriceBasis::BackwardAdjusted { .. }
        ));
        assert!(matches!(
            record.result.input_versions.execution_price.price_basis,
            alfars_data::legacy::research::StablePriceBasis::BackwardAdjusted { .. }
        ));
        assert_eq!(
            record.result.input_versions.raw_amount.price_basis,
            alfars_data::legacy::research::StablePriceBasis::Raw
        );
        assert_eq!(
            record.state.input_version.price_basis,
            alfars_data::legacy::research::StablePriceBasis::Raw
        );
    }

    #[test]
    fn serial_matrix_annualizer_calendar_binding() {
        let (record, _) = strict_factor_products_real_data();
        assert_eq!(
            record.result.annualization.schema_version,
            "calendar-annualization.v1"
        );
        assert_eq!(record.result.annualization.frequency_code, "1d");
        assert!(record.result.annualization.periods_per_year > 0.0);
        assert_eq!(
            record.result.performance.periods_per_year.to_bits(),
            record.result.annualization.periods_per_year.to_bits()
        );
        assert_eq!(
            record.result.annualization.calendar.content_fingerprint,
            record
                .result
                .input_versions
                .close
                .calendar
                .content_fingerprint
        );
    }

    #[test]
    fn serial_matrix_result_carrier_shape_rejects() {
        let (mut record, _) = strict_factor_products_real_data();
        record.result.ending_position.quantities.pop();
        record.result.ending_position.payload_fingerprint.clear();
        record.result.payload_fingerprint = record
            .result
            .computed_payload_fingerprint()
            .expect("outer result hash");
        assert!(record.result.validate_integrity().is_err());
    }

    #[test]
    fn serial_matrix_signed_execution_trace_reconciles() {
        let (record, _) = strict_factor_products_real_data();
        let n = record.instruments.len();
        for t in 0..record.dates.len() {
            for i in 0..n {
                let cell = t * n + i;
                let previous = if t == 0 {
                    0.0
                } else {
                    record.result.ending_position.quantities[(t - 1) * n + i]
                };
                let expected = previous
                    + record.result.executed_delta.quantities[cell]
                    + record.result.terminal_position_adjustment.quantities[cell];
                assert_eq!(
                    expected.to_bits(),
                    record.result.ending_position.quantities[cell].to_bits()
                );
            }
        }
    }

    #[test]
    fn serial_matrix_signed_execution_trace_tamper_rejected() {
        let (record, _) = strict_factor_products_real_data();

        let mut delta_tamper = record.result.clone();
        let traded = delta_tamper
            .executed_delta
            .quantities
            .iter()
            .position(|value| *value != 0.0)
            .expect("strict fixture contains a trade");
        delta_tamper.executed_delta.quantities[traded] += 1.0;
        delta_tamper.executed_delta.payload_fingerprint = delta_tamper
            .executed_delta
            .computed_payload_fingerprint()
            .expect("re-fingerprint executed delta");
        delta_tamper.payload_fingerprint = delta_tamper
            .computed_payload_fingerprint()
            .expect("re-fingerprint delta-tampered result");
        assert!(delta_tamper.validate_integrity().is_err());

        let mut position_tamper = record.result.clone();
        position_tamper.ending_position.quantities[traded] += 1.0;
        position_tamper.ending_position.payload_fingerprint = position_tamper
            .ending_position
            .computed_payload_fingerprint()
            .expect("re-fingerprint ending position");
        position_tamper.payload_fingerprint = position_tamper
            .computed_payload_fingerprint()
            .expect("re-fingerprint position-tampered result");
        assert!(position_tamper.validate_integrity().is_err());

        let mut valuation_tamper = record.result.clone();
        let held = valuation_tamper
            .ending_position
            .quantities
            .iter()
            .position(|value| *value != 0.0)
            .expect("strict fixture contains a holding");
        valuation_tamper.valuation_marks.prices[held] = None;
        valuation_tamper.valuation_marks.payload_fingerprint = valuation_tamper
            .valuation_marks
            .computed_payload_fingerprint()
            .expect("re-fingerprint valuation marks");
        valuation_tamper.payload_fingerprint = valuation_tamper
            .computed_payload_fingerprint()
            .expect("re-fingerprint valuation-tampered result");
        assert!(valuation_tamper.validate_integrity().is_err());
    }

    #[test]
    fn serial_matrix_signed_report_turnover_from_executed_notional() {
        let (record, _) = strict_factor_products_real_data();
        let n = record.instruments.len();
        for t in 0..record.dates.len() {
            let expected = (0..n)
                .map(|i| {
                    let cell = t * n + i;
                    let price = record.result.executed_delta.execution_prices[cell].unwrap_or(0.0);
                    (record.result.executed_delta.quantities[cell] * price).abs()
                })
                .sum::<f64>()
                / record.return_caliber.booksize;
            assert!((record.result.executed_turnover[t] - expected).abs() < 1.0e-12);
        }
    }

    #[test]
    fn serial_matrix_qcut_weight_provenance_roundtrip() {
        let (record, _) = strict_factor_products_real_data();
        let encoded = serde_json::to_string(&record.weight_execution).expect("weights encode");
        let decoded: alfars_executor::legacy::serial_matrix::FactorWeightExecution =
            serde_json::from_str(&encoded).expect("weights decode");
        assert_eq!(decoded, record.weight_execution);
        assert_eq!(
            decoded.provenance.qcut_label_ref,
            to_executor_qcut_label_id(&record.qcut_labels.as_id())
        );
    }

    #[test]
    fn factor_backtest_qcut_label_single_owner_roundtrip() {
        let (record, _) = strict_factor_products_real_data();
        let encoded = record.encode().expect("record encode");
        assert_eq!(encoded.matches("\"labels\":").count(), 1);
        assert!(encoded.matches("qcut_label_ref").count() >= 2);
        assert_eq!(
            FactorBacktestRecord::decode(&encoded)
                .expect("record decode")
                .qcut_labels,
            record.qcut_labels
        );
    }

    #[test]
    fn serial_matrix_valuation_mark_shape_and_lineage() {
        let (record, _) = strict_factor_products_real_data();
        let cells = record.dates.len() * record.instruments.len();
        assert_eq!(record.result.valuation_marks.prices.len(), cells);
        assert_eq!(record.result.valuation_marks.kinds.len(), cells);
        assert_eq!(record.result.valuation_marks.source_dates.len(), cells);
        assert_eq!(
            record
                .result
                .valuation_marks
                .panel_version_fingerprints
                .len(),
            cells
        );
        assert_eq!(
            record
                .result
                .valuation_marks
                .adjustment_lineage_fingerprints
                .len(),
            cells
        );
        record
            .result
            .validate_integrity()
            .expect("valuation lineage validates");
    }

    #[test]
    fn tradable_state_real_tushare_exact_axis() {
        let (record, _) = strict_factor_products_real_data();
        record
            .state
            .validate_axes()
            .expect("real Tushare tradable-state axes");
        assert_eq!(record.state.dates, record.dates);
        assert_eq!(record.state.instruments, record.instruments);
        assert_eq!(
            record.state.cells.len(),
            record.dates.len() * record.instruments.len()
        );
        assert!(!record.state.payload_fingerprint.is_empty());
        assert!(record.state.cells.iter().all(|cell| {
            cell.market.is_some()
                || cell.participation
                    == alfars_data::legacy::research::ParticipationState::OutsideParticipation
        }));
    }

    #[test]
    fn factor_test_report_wire_roundtrip_complete() {
        let (_, report) = strict_factor_products_real_data();
        let encoded = report.encode().expect("strict report encode");
        let decoded =
            alfars_diag::StrictFactorTestReport::decode(&encoded).expect("strict report decode");
        assert_eq!(decoded, report);
    }

    #[test]
    fn factor_test_report_compact_shape() {
        let (record, report) = strict_factor_products_real_data();
        assert_eq!(report.format_version, 1);
        assert_eq!(report.semantics, "strict-signed-factor-test");
        assert_eq!(
            report.backtest_fingerprint,
            record.deterministic_fingerprint
        );
        let encoded = report.encode().expect("compact report encode");
        assert!(encoded.len() < record.encode().expect("backtest encode").len());
    }

    #[test]
    fn factor_test_report_unknown_format_rejected() {
        let (_, report) = strict_factor_products_real_data();
        let mut value = serde_json::to_value(report).expect("report value");
        value["format_version"] = serde_json::json!(2);
        let encoded = serde_json::to_string(&value).expect("report json");
        assert!(alfars_diag::StrictFactorTestReport::decode(&encoded).is_err());
    }

    #[test]
    fn factor_test_completion_fail_closed() {
        let (_, mut report) = strict_factor_products_real_data();
        report.economics = alfars_diag::EvidenceState::NotEvaluated {
            reason: alfars_diag::EvidenceNotEvaluatedReason::MissingRequiredEvidence,
            owner: alfars_diag::EvidenceOwner::Diag,
        };
        report.deterministic_fingerprint = report
            .computed_fingerprint()
            .expect("recompute outer fingerprint");
        assert!(report.validate().is_err());
    }

    #[test]
    fn factor_test_report_fingerprint_isolated() {
        let (_, report) = strict_factor_products_real_data();
        let mut tampered = report.clone();
        tampered.backtest_fingerprint.push_str("-tampered");
        assert!(tampered.validate().is_err());
    }

    #[test]
    fn factor_test_backtest_fingerprint_join() {
        let (record, report) = strict_factor_products_real_data();
        assert_eq!(
            report.backtest_fingerprint,
            record.deterministic_fingerprint
        );
        report.validate().expect("joined compact report validates");
    }

    #[test]
    fn factor_test_runtime_evidence_is_not_serialized() {
        let (record, report) = strict_factor_products_real_data();
        let alfars_diag::EvidenceState::Evaluated { ref value } = report.economics else {
            panic!("economic evidence must be evaluated");
        };
        assert_eq!(
            report.backtest_fingerprint,
            record.deterministic_fingerprint
        );
        assert_eq!(
            value.booksize.to_bits(),
            record.return_caliber.booksize.to_bits()
        );
        let encoded = report.encode().expect("compact report encode");
        assert!(!encoded.contains("signed_weights"));
        assert!(!encoded.contains("execution_prices"));
        assert!(!encoded.contains("position_adjustment"));
    }

    #[test]
    fn factor_test_no_economic_json_payload() {
        let (_, report) = strict_factor_products_real_data();
        let value = serde_json::to_value(report).expect("compact report value");
        assert!(value.get("economic").is_none());
        assert!(value.get("economics").is_some());
        assert!(value.get("result").is_none());
        assert!(value.get("state").is_none());
    }

    #[test]
    fn factor_test_no_mirror_type_tree() {
        let (_, report) = strict_factor_products_real_data();
        let encoded = report.encode().expect("compact report encode");
        for retired in [
            "FactorEconomicInputV1",
            "FactorEconomicEvidenceV1",
            "FactorPrefilterEvidenceV1",
            "StrictFactorTestReportV1",
        ] {
            assert!(!encoded.contains(retired));
        }
    }

    #[test]
    fn factor_test_prefilter_fingerprint_noncontrolling() {
        let (_, report) = strict_factor_products_real_data();
        assert!(report.prefilter_fingerprint.is_none());
        assert!(matches!(
            report.completion,
            alfars_diag::FactorEvidenceCompletion::Complete
        ));
    }

    #[test]
    fn factor_test_required_stages_measured() {
        let (_, report) = strict_factor_products_real_data();
        assert!(matches!(
            report.coverage,
            alfars_diag::EvidenceState::Evaluated { .. }
        ));
        assert!(matches!(
            report.rank_ic,
            alfars_diag::EvidenceState::Evaluated { .. }
        ));
        assert!(matches!(
            report.layers,
            alfars_diag::EvidenceState::Evaluated { .. }
        ));
        assert!(matches!(
            report.chronology,
            alfars_diag::EvidenceState::Evaluated { .. }
        ));
        assert!(matches!(
            report.sensitivity,
            alfars_diag::EvidenceState::NotApplicable { .. }
        ));
    }

    #[test]
    fn factor_test_multiple_testing_absent_before_warehouse() {
        let (_, report) = strict_factor_products_real_data();
        assert!(matches!(
            report.multiple_testing,
            alfars_diag::EvidenceState::NotEvaluated {
                owner: alfars_diag::EvidenceOwner::Warehouse,
                ..
            }
        ));
        assert!(matches!(
            report.admission,
            alfars_diag::EvidenceState::NotEvaluated {
                owner: alfars_diag::EvidenceOwner::Warehouse,
                ..
            }
        ));
    }

    #[test]
    fn factor_label_evidence_owner_derivation() {
        let (_, report) = strict_factor_products_real_data();
        assert_eq!(report.label_input_version.fields, ["close", "prev_close"]);
        assert_eq!(
            report.label_input_version.dates,
            report.factor_input_version.dates
        );
        assert_eq!(
            report.label_caliber,
            alfars_diag::LabelCaliber::SameDateCloseOverExRightPrevClose
        );
        let alfars_diag::EvidenceState::Evaluated { value: coverage } = report.coverage else {
            panic!("coverage must be evaluated")
        };
        assert!(!coverage.label_missing.iter().any(|(reason, count)| {
            *reason == alfars_diag::LabelMissingReason::ReturnSessionUnavailable && *count > 0
        }));
    }

    #[test]
    fn factor_test_label_alignment_no_lookahead() {
        let (_, report) = strict_factor_products_real_data();
        let alfars_diag::EvidenceState::Evaluated { value: rank_ic } = report.rank_ic else {
            panic!("RankIC must be evaluated")
        };
        assert_eq!(
            rank_ic.series.len(),
            report.factor_input_version.dates.len()
        );
        assert!(matches!(
            rank_ic.series.first().map(|point| &point.state),
            Some(alfars_diag::DatedRankIcState::Unmeasured { .. })
        ));
        assert!(matches!(
            rank_ic.series.last().map(|point| &point.state),
            Some(alfars_diag::DatedRankIcState::Measured { .. })
        ));
        assert_eq!(
            rank_ic.observation_count,
            rank_ic
                .series
                .iter()
                .filter(|point| matches!(
                    &point.state,
                    alfars_diag::DatedRankIcState::Measured { .. }
                ))
                .count()
        );
    }

    #[test]
    fn factor_test_cumulative_rank_ic_external_recompute() {
        let (_, report) = strict_factor_products_real_data();
        let alfars_diag::EvidenceState::Evaluated { value: rank_ic } = report.rank_ic else {
            panic!("RankIC must be evaluated")
        };
        let mut cumulative = 0.0_f64;
        let expected = rank_ic
            .series
            .iter()
            .filter_map(|point| {
                let alfars_diag::DatedRankIcState::Measured { value } = &point.state else {
                    return None;
                };
                cumulative += *value;
                Some((point.date, cumulative))
            })
            .collect::<Vec<_>>();
        assert_eq!(expected.len(), rank_ic.cumulative_series.len());
        for ((date, value), stored) in expected.iter().zip(&rank_ic.cumulative_series) {
            assert_eq!(*date, stored.date);
            assert_eq!(value.to_bits(), stored.value.to_bits());
        }
    }

    #[test]
    fn factor_test_chronology_one_session_image() {
        let (record, _) = strict_factor_products_real_data();
        let train = &record.evaluation.folds[0].train;
        let factor_start = record
            .dates
            .iter()
            .position(|date| *date == train.factor_range.start)
            .expect("train factor start");
        let factor_end = record
            .dates
            .iter()
            .position(|date| *date == train.factor_range.end)
            .expect("train factor end");
        assert_eq!(train.first_series_index, factor_start);
        assert_eq!(train.last_series_index, factor_end);
    }

    #[test]
    fn factor_test_strict_vwap_to_vwap_absent() {
        let old = serde_json::json!(
            "AfterCloseNextSessionToFollowingSessionBackwardAdjustedFirstValidCanonicalDailyVwap"
        );
        assert!(serde_json::from_value::<alfars_diag::LabelCaliber>(old).is_err());
        let (record, report) = strict_factor_products_real_data();
        assert_eq!(record.result.semantics_version, "serial-signed-factor.v1");
        assert_eq!(report.semantics, "strict-signed-factor-test");
    }

    #[test]
    fn factor_test_layer_measurement_caliber_explicit() {
        let (record, report) = strict_factor_products_real_data();
        assert_eq!(record.result.semantics_version, "serial-signed-factor.v1");
        assert_eq!(
            report.label_caliber,
            alfars_diag::LabelCaliber::SameDateCloseOverExRightPrevClose
        );
        let alfars_diag::EvidenceState::Evaluated { value: layers } = report.layers else {
            panic!("strict layers must be measured")
        };
        assert!(layers.measurement_only);
    }

    #[test]
    fn factor_test_c7_sensitivity_not_applicable() {
        let (_, report) = strict_factor_products_real_data();
        assert!(matches!(
            report.sensitivity,
            alfars_diag::EvidenceState::NotApplicable {
                reason: alfars_diag::EvidenceNotApplicableReason::NoDeclaredHyperparameters,
            }
        ));
    }

    #[test]
    fn factor_test_coverage_reconciles_real_data() {
        let (_, report) = strict_factor_products_real_data();
        let alfars_diag::EvidenceState::Evaluated { value: coverage } = report.coverage else {
            panic!("coverage must be evaluated")
        };
        let alfars_diag::EvidenceState::Evaluated { value: rank_ic } = report.rank_ic else {
            panic!("RankIC must be evaluated")
        };
        assert_eq!(
            coverage.total_factor_cells,
            report.factor_input_version.dates.len() * report.factor_input_version.instruments.len()
        );
        assert_eq!(
            coverage.observed_label_pairs,
            coverage
                .dated_breadth
                .iter()
                .map(|(_, count)| *count)
                .sum::<usize>()
        );
        assert_eq!(coverage.ic_measured_days, rank_ic.observation_count);
        assert_eq!(coverage.total_days, coverage.dated_breadth.len());
    }

    #[test]
    fn factor_test_layers_consume_recorded_qcut_labels() {
        let (record, report) = strict_factor_products_real_data();
        let alfars_diag::EvidenceState::Evaluated { value: layers } = report.layers else {
            panic!("layers must be evaluated")
        };
        assert_eq!(layers.bins, record.qcut_labels.rule.bins);
        assert_eq!(layers.layers.len(), record.qcut_labels.rule.bins);
        let n = record.qcut_labels.instruments.len();
        for layer in &layers.layers {
            assert_eq!(layer.bin, layers.layers[layer.bin].bin);
            let assigned = record
                .qcut_labels
                .labels
                .iter()
                .filter(|label| **label == Some(layer.bin as u32))
                .count();
            assert!(layer.observed_count <= assigned);
            for point in &layer.dated_label_returns {
                let t = record
                    .qcut_labels
                    .dates
                    .iter()
                    .position(|date| *date == point.date)
                    .expect("layer date is on the qcut axis");
                let members = record.qcut_labels.labels[t * n..(t + 1) * n]
                    .iter()
                    .filter(|label| **label == Some(layer.bin as u32))
                    .count();
                assert!(members >= point.observed_count);
            }
        }
    }

    #[test]
    fn factor_test_call_identity_exact() {
        let (record, report) = strict_factor_products_real_data();
        assert_eq!(report.factor_id.as_u64().to_string(), record.factor_id);
        assert_eq!(report.factor_key, record.factor_key);
        assert_eq!(report.factor_instance, record.factor_instance);
        assert_eq!(
            report.backtest_fingerprint,
            record.deterministic_fingerprint
        );
    }

    #[test]
    fn factor_test_cross_run_not_borrowed_from_hypothesis_ledger() {
        let (_, report) = strict_factor_products_real_data();
        assert!(matches!(
            report.cross_run_oos_reuse,
            alfars_diag::EvidenceState::NotEvaluated {
                reason: alfars_diag::EvidenceNotEvaluatedReason::CrossRunLedgerDeferred,
                owner: alfars_diag::EvidenceOwner::Warehouse,
            }
        ));
    }

    #[test]
    fn factor_test_dated_breadth_reconciles() {
        let (_, report) = strict_factor_products_real_data();
        let alfars_diag::EvidenceState::Evaluated { value: coverage } = report.coverage else {
            panic!("coverage must be evaluated")
        };
        let alfars_diag::EvidenceState::Evaluated { value: rank_ic } = report.rank_ic else {
            panic!("RankIC must be evaluated")
        };
        assert_eq!(coverage.dated_breadth.len(), rank_ic.series.len());
        for ((date, count), point) in coverage.dated_breadth.iter().zip(&rank_ic.series) {
            assert_eq!(*date, point.date);
            assert_eq!(*count, point.pair_count);
        }
    }

    /// CR-201 P2 definition of done: a pure-1q `FactorRun`
    /// (`1q:total_assets / 1q:total_hldr_eqy_exc_min_int`) over the real PIT
    /// panel + real Tushare calendar returns a format-3 / lag-0 /
    /// `frequency_code="1q"` record whose per-instrument last visible quarter
    /// and book leverage match plan §8. No value is fabricated: the fixture is
    /// the research combined execution config over the real panel, with the
    /// plan's three-instrument static universe.
    #[test]
    fn cr201_q1_factor_run_real_panel_book_leverage() {
        const EXPRESSION: &str = "1q:total_assets / 1q:total_hldr_eqy_exc_min_int";
        const Q1_DATASET: &str = "cn_equity_financials_q1";
        let symbols = ["600519.SH", "000002.SZ", "000651.SZ"];

        let config_path = std::env::var_os("ALFARS_TEST_Q1_ENGINE_CONFIG")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .parent()
                    .expect("workspace parent")
                    .join("alfa.rs/notebooks/quarterly_panel/config_q1_engine.toml")
            });
        assert!(
            config_path.is_file(),
            "CR-201 Q1 execution config missing: {}",
            config_path.display()
        );
        let mut config =
            alfars_data::load_config(&config_path).expect("Q1 execution config parses");
        // CR-201 P2 test universe: a small explicit static supply (the full
        // hs300 named universe is a separate data task).
        config.instruments = symbols
            .iter()
            .map(|symbol| alfars_data::InstrumentSymbol {
                symbol: (*symbol).to_string(),
                asset_class: alfars_data::AssetClass::Equity,
            })
            .collect();
        let assembled = alfars_data::assemble(&config).expect("Q1 execution environment assembles");
        let q1_dataset = assembled
            .registry
            .resolve(Q1_DATASET)
            .expect("Q1 dataset resolves");
        assert_eq!(
            assembled
                .registry
                .panel_metadata(&q1_dataset)
                .expect("Q1 panel metadata")
                .frequency,
            Frequency::Q1
        );
        let mut env = LabDataEnv::new(assembled);

        let mut registry =
            FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
        let mut tags = FactorTagStore::new();
        // The register gate requires the evidence Data-dependency list to
        // equal the contract's declared (explicit) dependencies; this P2 run
        // declares none (the refs bind the Q1 dataset at FactorRun time), so
        // the evidence list is honestly empty.
        let evidence = serde_json::json!({
            "definition_doc": "CR-201 Q1 P2 engine E2E",
            "inspection_report": "real PIT panel FactorRun",
            "code_id": "cr-201-q1-p2",
            "dependency_data": [],
            "version": "q1-p2",
            "author": "tester",
        })
        .to_string();
        let registered = run_factor_register(
            &[
                EXPRESSION.to_string(),
                evidence,
                "CN".to_string(),
                "[]".to_string(),
            ],
            &mut registry,
            &mut tags,
        )
        .expect("Q1 factor register");
        let factor_id = registered
            .strip_prefix("factor:")
            .expect("factor register artifact")
            .to_string();
        let window = ("2023-10-01", "2024-06-28");
        let refs = FactorDataRefs {
            direction: Some("long".to_string()),
            universe: None,
            mask: None,
            selection: None,
            max_task_allocation_bytes: None,
            inputs: symbols
                .iter()
                .map(|symbol| FactorPoolInput {
                    pool: PoolRef {
                        dataset: Q1_DATASET.to_string(),
                        instrument: (*symbol).to_string(),
                        window: (window.0.to_string(), window.1.to_string()),
                        columns: vec![
                            "total_assets".to_string(),
                            "total_hldr_eqy_exc_min_int".to_string(),
                        ],
                    },
                })
                .collect(),
        };
        let refs_json = serde_json::to_string(&refs).expect("Q1 refs encode");
        let clock = FrozenClock::new(
            Timestamp::from_civil_utc(2024, 7, 1, 0, 0, 0, 0).expect("valid clock instant"),
        );
        let mut audit = AuditEngine::new(
            &clock,
            alfars_audit::SignerHandle::new(),
            StorageHandle::new(1),
        );

        // Plan §8 cutoff ladder: (cutoff, instrument, selected end_date,
        // book_leverage). Assertions are per-instrument last visible rows.
        let expected: &[(&str, &str, &str, f64)] = &[
            ("2024-04-26", "600519.SH", "2023-12-31", 1.264438569142),
            ("2024-04-26", "000002.SZ", "2023-12-31", 6.000568183548),
            ("2024-04-27", "600519.SH", "2023-12-31", 1.264438569142),
            ("2024-04-29", "600519.SH", "2024-03-31", 1.191016627953),
            ("2024-04-29", "000002.SZ", "2023-12-31", 6.000568183548),
            ("2024-04-30", "600519.SH", "2024-03-31", 1.191016627953),
            ("2024-04-30", "000002.SZ", "2023-12-31", 6.000568183548),
            ("2024-05-06", "600519.SH", "2024-03-31", 1.191016627953),
            ("2024-05-06", "000002.SZ", "2024-03-31", 5.840681551820),
            ("2024-06-28", "600519.SH", "2024-03-31", 1.191016627953),
            ("2024-06-28", "000002.SZ", "2024-03-31", 5.840681551820),
            ("2024-06-28", "000651.SZ", "2024-03-31", 3.133491688872),
        ];
        let cutoffs = [
            "2024-04-26",
            "2024-04-27",
            "2024-04-29",
            "2024-04-30",
            "2024-05-06",
            "2024-06-28",
        ];
        for cutoff in cutoffs {
            let cutoff_day = parse_date(cutoff).expect("cutoff date");
            let artifact = run_factor_run(
                &[
                    factor_id.clone(),
                    EXPRESSION.to_string(),
                    "CN".to_string(),
                    refs_json.clone(),
                ],
                &registry,
                Some(&mut env),
                &mut audit,
                &TaskId::new(format!("cr201-q1-{cutoff}")),
                ResearchCtx::new(
                    ResearchCutoff::on(TradingDate::from_days(u64::from(cutoff_day.days()))),
                    0,
                ),
            )
            .unwrap_or_else(|error| panic!("Q1 FactorRun at {cutoff} failed: {error:?}"));
            let json = artifact
                .strip_prefix("factorvalue:")
                .expect("FactorRun artifact prefix");
            let record = FactorValueRecord::decode(json, Some(&env.env.registry))
                .unwrap_or_else(|error| panic!("Q1 record at {cutoff} invalid: {error:?}"));
            assert_eq!(record.frequency_code(), "1q", "cutoff {cutoff}");
            assert_eq!(record.lag_sessions(), 0, "cutoff {cutoff}");
            let wire: serde_json::Value = serde_json::from_str(json).expect("record json");
            assert_eq!(wire["format_version"], 3, "cutoff {cutoff}");
            let instruments = record.instruments().to_vec();
            let width = instruments.len();
            let rows = record.dates().len();
            for (row_cutoff, symbol, period, plan_value) in expected {
                if *row_cutoff != cutoff {
                    continue;
                }
                let instrument = alfars_data::storage::sources::stable_instrument_id(symbol);
                let column = instruments
                    .iter()
                    .position(|candidate| *candidate == instrument)
                    .unwrap_or_else(|| panic!("{symbol} missing from the {cutoff} Q1 axis"));
                let period_day = parse_date(period).expect("period date");
                let row = record
                    .dates()
                    .iter()
                    .position(|date| date.date() == period_day)
                    .unwrap_or_else(|| {
                        panic!("{period} missing from the {cutoff} Q1 report-period axis")
                    });
                let actual = record.values()[row * width + column].unwrap_or_else(|| {
                    panic!("{symbol} has no visible book leverage at {cutoff}/{period}")
                });
                let tolerance = 1e-12 * plan_value.abs().max(actual.abs()).max(1.0);
                assert!(
                    (actual - plan_value).abs() <= tolerance,
                    "{symbol} book leverage at {cutoff} ({period}): {actual:.12} vs plan {plan_value:.12}"
                );
                let last_non_missing = (0..rows)
                    .rev()
                    .find(|row| record.values()[row * width + column].is_some())
                    .expect("each asserted instrument has a visible row");
                assert_eq!(
                    record.dates()[last_non_missing].date(),
                    period_day,
                    "{symbol} last visible quarter at {cutoff}"
                );
                println!(
                    "CR201_Q1_E2E cutoff={cutoff} instrument={symbol} period={period} \
                     book_leverage={actual:.12} format={} lag={} frequency={}",
                    wire["format_version"],
                    record.lag_sessions(),
                    record.frequency_code()
                );
            }
        }
    }

    /// Lead ruling 2026-11-15: the derived `1d:<field>_asof` dataset works
    /// through a normal D1 FactorRun, and a mixed expression
    /// (`1d:<field>_asof / 1d:close`) assembles+merges the derived and the
    /// physical D1 panels. The real 600519.SH book leverage is compared to
    /// the Python PIT panel values at the plan cutoffs; 2024-04-27 is not a
    /// D1 trading day (the Q1 04-27 state equals 04-26, already pinned by the
    /// pure-Q1 E2E), so the daily axis starts 04-26.
    #[test]
    fn cr201_q1_asof_factor_run_real_panel_book_leverage() {
        const ASOF_DATASET: &str = "cn_equity_financials_q1_asof";
        const WINDOW: (&str, &str) = ("2024-04-26", "2024-05-06");
        const ASOF_EXPRESSION: &str = "1d:total_assets_q_asof / 1d:total_hldr_eqy_exc_min_int_asof";
        const CLOSE_EXPRESSION: &str = "1d:close";
        const MIXED_EXPRESSION: &str = "1d:total_assets_q_asof / 1d:close";
        const SYMBOL: &str = "600519.SH";

        let config_path = std::env::var_os("ALFARS_TEST_Q1_ENGINE_CONFIG")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .parent()
                    .expect("workspace parent")
                    .join("alfa.rs/notebooks/quarterly_panel/config_q1_engine.toml")
            });
        assert!(
            config_path.is_file(),
            "CR-201 Q1 execution config missing: {}",
            config_path.display()
        );
        let base_config =
            alfars_data::load_config(&config_path).expect("Q1 execution config parses");
        let q1_root = base_config
            .sources
            .iter()
            .find(|source| source.name == "q1_panel")
            .and_then(|source| source.params.get("root"))
            .cloned()
            .expect("Q1 execution config declares the flat panel root");
        assert!(
            std::path::Path::new(&q1_root).is_absolute(),
            "the appended derived source needs the absolute real panel root"
        );
        let mut text = std::fs::read_to_string(&config_path).expect("Q1 execution config text");
        text.push_str(&format!(
            r#"
[[data.sources]]
name = "q1_asof_panel"
kind = "parquet"
transport = "FileScan"
params = {{ root = "{q1_root}", layout = "q1_asof" }}

[data.sources.rename]
ts_code = "symbol"
end_date = "end_date"
announced_on = "announced_on"
visible_date = "visible_date"
report_type = "report_type"
comp_type = "comp_type"
total_assets_q = "total_assets_q_asof"
total_hldr_eqy_exc_min_int = "total_hldr_eqy_exc_min_int_asof"

[[data.datasets]]
name = "{ASOF_DATASET}"
source = "q1_asof_panel"
frequency = "1d"
"#
        ));
        let temp = tempfile::tempdir().expect("temporary config directory");
        let config_file = temp.path().join("config_q1_asof_engine.toml");
        std::fs::write(&config_file, text).expect("append the q1_asof source");
        let mut config =
            alfars_data::load_config(&config_file).expect("q1_asof execution config parses");
        config.instruments = vec![alfars_data::InstrumentSymbol {
            symbol: SYMBOL.to_string(),
            asset_class: alfars_data::AssetClass::Equity,
        }];
        let assembled =
            alfars_data::assemble(&config).expect("q1_asof execution environment assembles");
        let asof_dataset = assembled
            .registry
            .resolve(ASOF_DATASET)
            .expect("derived dataset resolves");
        assert_eq!(
            assembled
                .registry
                .panel_metadata(&asof_dataset)
                .expect("derived dataset metadata")
                .frequency,
            Frequency::D1,
            "the derived as-of dataset is an ordinary D1 dataset"
        );
        let mut env = LabDataEnv::new(assembled);
        let calendar = env
            .env
            .bound_calendar()
            .expect("q1_asof execution calendar is assembled");

        let mut registry =
            FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
        let mut tags = FactorTagStore::new();
        let clock = FrozenClock::new(
            Timestamp::from_civil_utc(2024, 7, 1, 0, 0, 0, 0).expect("valid clock instant"),
        );
        let mut audit = AuditEngine::new(
            &clock,
            alfars_audit::SignerHandle::new(),
            StorageHandle::new(1),
        );
        let cutoff_day = parse_date("2024-05-06").expect("cutoff date");
        let research = ResearchCtx::new(
            ResearchCutoff::on(TradingDate::from_days(u64::from(cutoff_day.days()))),
            0,
        );
        let refs_for = |dataset: &str, columns: &[&str]| FactorDataRefs {
            direction: Some("long".to_string()),
            universe: None,
            mask: None,
            selection: None,
            max_task_allocation_bytes: None,
            inputs: vec![FactorPoolInput {
                pool: PoolRef {
                    dataset: dataset.to_string(),
                    instrument: SYMBOL.to_string(),
                    window: (WINDOW.0.to_string(), WINDOW.1.to_string()),
                    columns: columns.iter().map(|column| column.to_string()).collect(),
                },
            }],
        };
        let run = |expression: &str,
                   code: &str,
                   refs: &FactorDataRefs,
                   registry: &mut FactorRegistry,
                   tags: &mut FactorTagStore,
                   env: &mut LabDataEnv,
                   audit: &mut AuditEngine|
         -> FactorValueRecord {
            let evidence = json!({
                "definition_doc": "CR-201 Q1 as-of Data projection E2E",
                "inspection_report": "real PIT panel FactorRun",
                "code_id": code,
                "dependency_data": [],
                "version": "q1-asof-v1",
                "author": "tester",
            })
            .to_string();
            let registered = run_factor_register(
                &[
                    expression.to_string(),
                    evidence,
                    "CN".to_string(),
                    "[]".to_string(),
                ],
                registry,
                tags,
            )
            .expect("q1_asof factor register");
            let factor_id = registered
                .strip_prefix("factor:")
                .expect("factor register artifact")
                .to_string();
            let refs_json = serde_json::to_string(refs).expect("refs encode");
            let artifact = run_factor_run(
                &[
                    factor_id,
                    expression.to_string(),
                    "CN".to_string(),
                    refs_json,
                ],
                registry,
                Some(env),
                audit,
                &TaskId::new(format!("cr201-q1-asof-{code}")),
                research,
            )
            .unwrap_or_else(|error| panic!("q1_asof FactorRun ({code}) failed: {error:?}"));
            let json = artifact
                .strip_prefix("factorvalue:")
                .expect("FactorRun artifact prefix");
            let wire: serde_json::Value = serde_json::from_str(json).expect("record json");
            assert_eq!(
                wire["format_version"], 2,
                "{code} stays the D1 record format"
            );
            FactorValueRecord::decode(json, Some(&env.env.registry))
                .unwrap_or_else(|error| panic!("q1_asof record ({code}) invalid: {error:?}"))
        };

        let derived_refs = refs_for(
            ASOF_DATASET,
            &["total_assets_q_asof", "total_hldr_eqy_exc_min_int_asof"],
        );
        let derived = run(
            ASOF_EXPRESSION,
            "asof-only",
            &derived_refs,
            &mut registry,
            &mut tags,
            &mut env,
            &mut audit,
        );
        assert_eq!(derived.frequency_code(), "1d");
        assert_eq!(derived.lag_sessions(), 1);
        assert_eq!(
            derived.dates(),
            &[
                parse_trading_day("2024-04-26"),
                parse_trading_day("2024-04-29"),
                parse_trading_day("2024-04-30"),
                parse_trading_day("2024-05-06"),
            ],
            "the derived FactorRun axis is the D1 trading-day grid"
        );
        assert_eq!(
            derived.instruments(),
            &[alfars_data::storage::sources::stable_instrument_id(SYMBOL)]
        );
        // Real Python PIT values (book_leverage = total_assets / parent
        // equity) at the as-of days themselves. This is the raw Data-owned
        // projection (the FactorRun record is D1 lag-1, so its row date is the
        // publication date; the lag mapping is asserted below). 2024-04-27 is
        // not a D1 trading day and the 04-27 Q1 state equals 04-26's.
        let raw_dataset = env
            .env
            .registry
            .resolve(ASOF_DATASET)
            .expect("derived dataset resolves for the raw projection");
        let raw_fields = vec![
            FieldName::new("total_assets_q_asof"),
            FieldName::new("total_hldr_eqy_exc_min_int_asof"),
        ];
        let raw_window = alfars_core::time::DateRange::new(
            parse_date(WINDOW.0).expect("window start"),
            parse_date(WINDOW.1).expect("window end"),
        )
        .expect("ordered window");
        let (raw_as_of, raw_ctx) = research_panel_query(research).expect("raw as-of query");
        let raw_spec = PanelSpec::try_new(
            &env.env.registry,
            &env.env.symbol_ids,
            "CN".to_string(),
            vec![PanelInput::new(
                raw_dataset,
                alfars_data::storage::sources::stable_instrument_id(SYMBOL),
                raw_fields.clone(),
            )],
            raw_fields,
            raw_window,
            raw_as_of,
            Frequency::D1,
            None,
            alfars_data::Usage::Research,
            alfars_data::PanelPriceBasis::Raw,
        )
        .expect("raw q1_asof PanelSpec");
        let raw_panel = alfars_data::panel::align::quarterly::assemble_q1_asof_d1_panel(
            &env.env, &raw_spec, &raw_ctx, &calendar,
        )
        .expect("raw q1_asof Data projection");
        assert_eq!(
            raw_panel.dates(),
            &[
                parse_trading_day("2024-04-26"),
                parse_trading_day("2024-04-29"),
                parse_trading_day("2024-04-30"),
                parse_trading_day("2024-05-06"),
            ],
            "the raw projection axis is the D1 trading-day grid"
        );
        let raw_assets = raw_panel
            .field_values(&FieldName::new("total_assets_q_asof"))
            .expect("raw assets field");
        let raw_equity = raw_panel
            .field_values(&FieldName::new("total_hldr_eqy_exc_min_int_asof"))
            .expect("raw equity field");
        let raw_book_leverage: Vec<f64> = raw_assets
            .iter()
            .zip(raw_equity.iter())
            .map(|(assets, equity)| assets / equity)
            .collect();
        let expected_raw = [
            1.264438569142_f64,
            1.191016627953,
            1.191016627953,
            1.191016627953,
        ];
        for (day, (actual, value)) in ["2024-04-26", "2024-04-29", "2024-04-30", "2024-05-06"]
            .into_iter()
            .zip(raw_book_leverage.iter().zip(expected_raw))
        {
            let tolerance = 1e-12 * value.abs().max(actual.abs()).max(1.0);
            assert!(
                (*actual - value).abs() <= tolerance,
                "raw book leverage at {day}: {actual:.12} vs {value:.12}"
            );
            println!("CR201_Q1_ASOF day={day} raw_book_leverage={actual:.12}");
        }
        // The record is the ordinary D1 lag-1 projection: row 0 is blank and
        // row t publishes the raw value of trading day t-1. Therefore the
        // 04-26 as-of state publishes on 04-29 (1.2644) and the 04-29/04-30
        // state publishes on 04-30/05-06 (1.1910).
        assert!(
            derived.values()[0].is_none(),
            "the first D1 lag row is not a publication"
        );
        let expected_published = [1.264438569142_f64, 1.191016627953, 1.191016627953];
        for (row, value) in expected_published.into_iter().enumerate() {
            let actual = derived.values()[row + 1].expect("real book leverage is published");
            let tolerance = 1e-12 * value.abs().max(actual.abs()).max(1.0);
            assert!(
                (actual - value).abs() <= tolerance,
                "published book leverage at {:?}: {actual:.12} vs {value:.12}",
                derived.dates()[row + 1]
            );
            println!(
                "CR201_Q1_ASOF published day={:?} book_leverage={actual:.12}",
                derived.dates()[row + 1]
            );
        }
        assert!(
            derived
                .data_versions()
                .get(ASOF_DATASET)
                .is_some_and(|fingerprint| fingerprint.starts_with("q1_asof_visible_row_v1:")),
            "the FactorRun record commits the as-of rule + source panel + calendar: {:?}",
            derived.data_versions().get(ASOF_DATASET)
        );
        assert!(
            !derived
                .datasets()
                .iter()
                .any(|dataset| dataset == "stock_daily"),
            "the as-of-only run must not read a physical D1 dataset: {:?}",
            derived.datasets()
        );

        let close = run(
            CLOSE_EXPRESSION,
            "close-only",
            &refs_for("stock_daily", &["close"]),
            &mut registry,
            &mut tags,
            &mut env,
            &mut audit,
        );
        assert_eq!(close.frequency_code(), "1d");
        assert_eq!(close.lag_sessions(), 1);
        assert_eq!(close.dates(), derived.dates());

        let mixed_refs = FactorDataRefs {
            direction: Some("long".to_string()),
            universe: None,
            mask: None,
            selection: None,
            max_task_allocation_bytes: None,
            inputs: vec![
                FactorPoolInput {
                    pool: PoolRef {
                        dataset: ASOF_DATASET.to_string(),
                        instrument: SYMBOL.to_string(),
                        window: (WINDOW.0.to_string(), WINDOW.1.to_string()),
                        columns: vec!["total_assets_q_asof".to_string()],
                    },
                },
                FactorPoolInput {
                    pool: PoolRef {
                        dataset: "stock_daily".to_string(),
                        instrument: SYMBOL.to_string(),
                        window: (WINDOW.0.to_string(), WINDOW.1.to_string()),
                        columns: vec!["close".to_string()],
                    },
                },
            ],
        };
        let mixed = run(
            MIXED_EXPRESSION,
            "asof-over-close",
            &mixed_refs,
            &mut registry,
            &mut tags,
            &mut env,
            &mut audit,
        );
        assert_eq!(mixed.frequency_code(), "1d");
        assert_eq!(mixed.lag_sessions(), 1);
        assert_eq!(mixed.dates(), derived.dates());
        assert_eq!(mixed.instruments(), derived.instruments());
        let mut datasets = mixed.datasets();
        datasets.sort();
        assert_eq!(
            datasets,
            vec![
                "cn_equity_financials_q1_asof".to_string(),
                "stock_daily".to_string()
            ],
            "the merged D1 panel carries both lineages"
        );
        assert!(
            mixed.values()[0].is_none(),
            "the merged panel is also a D1 lag-1 record"
        );
        for row in 1..mixed.dates().len() {
            // The mixed expression is assets/close (not book leverage/close):
            // row t publishes raw assets(t-1) / raw close(t-1), and the
            // close-only record's row t is raw close(t-1).
            let assets = raw_assets[row - 1];
            let close = close.values()[row].expect("real close");
            let actual = mixed.values()[row].expect("mixed value present");
            let expected = assets / close;
            let tolerance = 1e-12 * expected.abs().max(actual.abs()).max(1.0);
            assert!(
                (actual - expected).abs() <= tolerance,
                "mixed value at {:?}: {actual:.12} vs {expected:.12}",
                mixed.dates()[row]
            );
            println!(
                "CR201_Q1_ASOF_MIXED day={:?} asof_over_close={actual:.12}",
                mixed.dates()[row]
            );
        }
    }

    /// Lead ruling 2026-11-15 (Python/config face): the `FactorRun` ref
    /// injection in `lab.submit` must supply the derived q1-as-of dataset
    /// automatically. This test drives the same direction-only four-tuple
    /// that Python `FactorRunConfig.to_spec` emits through `AlfarsLab::submit`
    /// (no hand-built refs), on the real config file plus a pinned instrument,
    /// and pins the mixed/as-of-only/D1/Q1 records. A config without a
    /// q1_asof dataset must fail closed with the injector's own error.
    #[test]
    fn cr201_q1_asof_factor_run_ref_injection_real_panel() {
        const MIXED: &str = "1d:total_assets_q_asof / 1d:close";
        const ASSETS: &str = "1d:total_assets_q_asof";
        const ASOF: &str = "1d:total_assets_q_asof / 1d:total_hldr_eqy_exc_min_int_asof";
        const D1: &str = "1d:close";
        const Q1: &str = "1q:total_assets / 1q:total_hldr_eqy_exc_min_int";
        const SYMBOL: &str = "600519.SH";
        let research_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace parent")
            .join("alfa.rs/notebooks/quarterly_panel");
        let asof_config = std::env::var_os("ALFARS_TEST_Q1_ASOF_ENGINE_CONFIG")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| research_dir.join("config_q1_asof_engine.toml"));
        assert!(
            asof_config.is_file(),
            "CR-201 q1_asof execution config missing: {}",
            asof_config.display()
        );
        // The research config declares whole-table supply; pin the same single
        // real instrument the Rust E2E's programmatic `config.instruments`
        // uses, so the Python-facing ref enumeration has one symbol.
        let pinned = format!(
            "{}\n[instrument]\n[[instrument.symbols]]\nsymbol = \"{SYMBOL}\"\nasset_class = \"equity\"\n",
            std::fs::read_to_string(&asof_config).expect("q1_asof execution config text")
        );
        let temp = tempfile::tempdir().expect("temporary config directory");
        let pinned_config = temp.path().join("config_q1_asof_engine_pinned.toml");
        std::fs::write(&pinned_config, pinned).expect("append the pinned instrument");
        let no_asof_config = std::env::var_os("ALFARS_TEST_Q1_ENGINE_CONFIG")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| research_dir.join("config_q1_engine.toml"));
        let no_asof_pinned = temp.path().join("config_q1_engine_pinned.toml");
        std::fs::write(
            &no_asof_pinned,
            format!(
                "{}\n[instrument]\n[[instrument.symbols]]\nsymbol = \"{SYMBOL}\"\nasset_class = \"equity\"\n",
                std::fs::read_to_string(&no_asof_config)
                    .expect("the no-as-of execution config is readable")
            ),
        )
        .expect("append the pinned instrument to the plain Q1 config");

        let make_lab = |path: &std::path::Path| -> crate::AlfarsLab {
            let env = alfars_data::from_config(path).expect("execution config assembles");
            let clock = FrozenClock::new(
                Timestamp::from_civil_utc(2024, 7, 1, 0, 0, 0, 0).expect("valid clock instant"),
            );
            let audit = AuditEngine::new(
                &clock,
                alfars_audit::SignerHandle::new(),
                StorageHandle::new(1),
            );
            let mut lab = crate::AlfarsLab::new(
                Box::new(clock),
                alfars_persistence::PersistenceStore::new(
                    StorageHandle::new(1),
                    "cr201-q1-asof-inject".into(),
                ),
                audit,
            );
            lab.bind_data_env(env);
            lab.set_data_range(
                DateRange::new(
                    parse_date("2024-04-26").expect("window start"),
                    parse_date("2024-05-06").expect("window end"),
                )
                .expect("ordered window"),
            )
            .expect("data range");
            // Python `set_cutoff("2024-05-06")` is the next-day 00:00 UTC
            // instant (A-07 date semantics: the whole named day is research).
            lab.set_cutoff(
                Timestamp::from_civil_utc(2024, 5, 7, 0, 0, 0, 0).expect("cutoff instant"),
            )
            .expect("cutoff");
            lab
        };
        let mut lab = make_lab(&pinned_config);
        let register = |lab: &mut crate::AlfarsLab, expression: &str, code: &str| -> String {
            let evidence = json!({
                "definition_doc": "CR-201 Q1 as-of ref injection E2E",
                "inspection_report": "real PIT panel FactorRun",
                "code_id": code,
                "dependency_data": [],
                "version": "q1-asof-v1",
                "author": "tester",
            })
            .to_string();
            let registered = run_factor_register(
                &[
                    expression.to_string(),
                    evidence,
                    "CN".to_string(),
                    "[]".to_string(),
                ],
                &mut lab.registry,
                &mut lab.tags,
            )
            .unwrap_or_else(|error| panic!("q1_asof register ({code}): {error:?}"));
            registered
                .strip_prefix("factor:")
                .expect("factor register artifact")
                .to_string()
        };
        let run = |lab: &mut crate::AlfarsLab,
                   expression: &str,
                   factor_id: &str,
                   code: &str|
         -> crate::records::FactorValueRecord {
            let spec = TaskSpec {
                id: TaskId::new(format!("cr201-q1-asof-inject-{code}")),
                kind: TaskKind::FactorRun,
                // Exactly the Python FactorRunConfig.to_spec envelope: the
                // data refs slot is direction-only; lab.submit injects.
                inputs: vec![
                    factor_id.to_string(),
                    expression.to_string(),
                    "CN".to_string(),
                    json!({"direction": "long"}).to_string(),
                ],
                outputs: vec!["factor-value".to_string()],
                retry: RetryPolicy {
                    error_class: ErrorClass::NonRetryable,
                    max_attempts: 0,
                    backoff: Duration::from_micros(0),
                },
                depends_on: Vec::new(),
            };
            let graph = TaskGraph {
                tasks: vec![spec],
                edges: Vec::new(),
                version: "v1".to_string(),
                concurrency_rules: Vec::new(),
            };
            let graph_id = lab
                .submit(&graph)
                .unwrap_or_else(|error| panic!("q1_asof submit ({code}): {error:?}"));
            match lab
                .result(&graph_id)
                .unwrap_or_else(|error| panic!("q1_asof result ({code}): {error:?}"))
            {
                crate::Report::FactorRun(record) => record,
                other => panic!("q1_asof ({code}) returned a non-FactorRun report: {other:?}"),
            }
        };
        let expected_dates = [
            parse_trading_day("2024-04-26"),
            parse_trading_day("2024-04-29"),
            parse_trading_day("2024-04-30"),
            parse_trading_day("2024-05-06"),
        ];
        let assert_leverage = |record: &crate::records::FactorValueRecord, code: &str| {
            assert_eq!(record.frequency_code(), "1d", "{code} stays D1");
            assert_eq!(record.lag_sessions(), 1, "{code} stays D1 lag 1");
            assert_eq!(record.dates(), expected_dates.as_slice(), "{code} dates");
            let expected = [1.264438569142_f64, 1.191016627953, 1.191016627953];
            assert!(
                record.values()[0].is_none(),
                "{code} row 0 is no publication"
            );
            for (row, value) in expected.into_iter().enumerate() {
                let actual = record.values()[row + 1].expect("real book leverage");
                let tolerance = 1e-12 * value.abs().max(actual.abs()).max(1.0);
                assert!(
                    (actual - value).abs() <= tolerance,
                    "{code} at {:?}: {actual:.12} vs {value:.12}",
                    record.dates()[row + 1]
                );
            }
        };
        let mixed_id = register(&mut lab, MIXED, "mixed");
        let mixed = run(&mut lab, MIXED, &mixed_id, "mixed");
        // The mixed expression is assets/close, not book leverage: its real
        // value check is the assets/close cross-check below.
        assert_eq!(mixed.frequency_code(), "1d");
        assert_eq!(mixed.lag_sessions(), 1);
        assert_eq!(mixed.dates(), expected_dates.as_slice());
        assert!(mixed.values()[0].is_none(), "mixed row 0 is no publication");
        assert!(
            mixed.values()[1..].iter().all(Option::is_some),
            "the mixed record publishes the real assets/close ratio"
        );
        let mut datasets = mixed.datasets();
        datasets.sort();
        assert_eq!(
            datasets,
            vec![
                "cn_equity_financials_q1_asof".to_string(),
                "stock_daily".to_string()
            ],
            "the injector splits the as-of and physical field groups"
        );
        assert!(
            mixed
                .data_versions()
                .get("cn_equity_financials_q1_asof")
                .is_some_and(|fingerprint| fingerprint.starts_with("q1_asof_visible_row_v1:")),
            "the injected derived ref commits the as-of rule: {:?}",
            mixed.data_versions()
        );
        let asof_id = register(&mut lab, ASOF, "asof");
        let asof_only = run(&mut lab, ASOF, &asof_id, "asof");
        assert_leverage(&asof_only, "asof");
        assert_eq!(
            asof_only.datasets(),
            vec!["cn_equity_financials_q1_asof".to_string()],
            "a pure-as-of expression must not read the physical D1 dataset"
        );
        let close_id = register(&mut lab, D1, "d1");
        let close = run(&mut lab, D1, &close_id, "d1");
        assert_eq!(close.frequency_code(), "1d");
        assert_eq!(close.lag_sessions(), 1);
        assert_eq!(close.dates(), expected_dates.as_slice());
        assert_eq!(
            close.datasets(),
            vec!["stock_daily".to_string()],
            "the pure-D1 injection is unchanged"
        );
        let assets_id = register(&mut lab, ASSETS, "assets");
        let assets = run(&mut lab, ASSETS, &assets_id, "assets");
        assert_eq!(
            assets.datasets(),
            vec!["cn_equity_financials_q1_asof".to_string()],
            "the single-as-of leaf also injects only the derived dataset"
        );
        for row in 1..mixed.dates().len() {
            let expected = assets.values()[row].expect("real assets")
                / close.values()[row].expect("real close");
            let actual = mixed.values()[row].expect("real mixed value");
            let tolerance = 1e-12 * expected.abs().max(actual.abs()).max(1.0);
            assert!(
                (actual - expected).abs() <= tolerance,
                "mixed value at {:?}: {actual:.12} vs {expected:.12}",
                mixed.dates()[row]
            );
        }
        // A pure-Q1 FactorRun reads the report-period axis, so its window
        // must contain a calendar quarter end (the Q1 record's own contract).
        lab.set_data_range(
            DateRange::new(
                parse_date("2024-01-02").expect("Q1 window start"),
                parse_date("2024-05-06").expect("Q1 window end"),
            )
            .expect("ordered Q1 window"),
        )
        .expect("Q1-preservation data range");
        let q1_id = register(&mut lab, Q1, "q1");
        let q1 = run(&mut lab, Q1, &q1_id, "q1");
        assert_eq!(
            q1.frequency_code(),
            "1q",
            "the pure-Q1 injection is unchanged"
        );
        assert_eq!(q1.lag_sessions(), 0, "the pure-Q1 record keeps its lag");

        let mut plain = make_lab(&no_asof_pinned);
        let mixed_id = register(&mut plain, MIXED, "mixed-no-asof");
        let spec = TaskSpec {
            id: TaskId::new("cr201-q1-asof-inject-missing".to_string()),
            kind: TaskKind::FactorRun,
            inputs: vec![
                mixed_id,
                MIXED.to_string(),
                "CN".to_string(),
                json!({"direction": "long"}).to_string(),
            ],
            outputs: vec!["factor-value".to_string()],
            retry: RetryPolicy {
                error_class: ErrorClass::NonRetryable,
                max_attempts: 0,
                backoff: Duration::from_micros(0),
            },
            depends_on: Vec::new(),
        };
        let graph = TaskGraph {
            tasks: vec![spec],
            edges: Vec::new(),
            version: "v1".to_string(),
            concurrency_rules: Vec::new(),
        };
        let graph_id = plain.submit(&graph).expect("submit persists the graph");
        let error = plain
            .result(&graph_id)
            .expect_err("a config without a q1_asof dataset must fail closed");
        let rendered = format!("{error:?}");
        assert!(
            rendered.contains("no registered q1-as-of dataset covers them"),
            "the injector must name the missing derived dataset: {rendered}"
        );
    }

    fn parse_trading_day(text: &str) -> TradingDate {
        let day = parse_date(text).expect("fixture date");
        TradingDate::from_days(u64::from(day.days()))
    }
}
