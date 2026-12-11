use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use alfars_contracts::domain_ids::audit::{ApprovalId, ArchiveId};
use alfars_core::time::{DateRange, Duration};
use alfars_lab::{
    CancelPolicy, DeploymentRecord, ErrorDisposition, GateReport, GateRequest, IncidentProtocol,
    PreemptionPolicy, PreflightCheck, PreflightReport, ReleasePlan, ReleaseStep, ReleaseStepKind,
    ResearchBatch, RetryPolicy, RollbackPlan, RunReport, StepStatus, TaskGraph, TaskId, TaskSpec,
    TelemetryEvent, TelemetryKind, WatchdogReport,
};

use super::conversions::*;

fn cancel_policy_name(policy: CancelPolicy) -> &'static str {
    match policy {
        CancelPolicy::CancelQueued => "CancelQueued",
        CancelPolicy::CancelRunning => "CancelRunning",
        CancelPolicy::Graceful => "Graceful",
    }
}

fn preemption_policy_name(policy: PreemptionPolicy) -> &'static str {
    match policy {
        PreemptionPolicy::PreemptQueued => "PreemptQueued",
        PreemptionPolicy::PreemptRunning => "PreemptRunning",
        PreemptionPolicy::NoPreempt => "NoPreempt",
    }
}

fn release_step_kind_name(kind: ReleaseStepKind) -> &'static str {
    match kind {
        ReleaseStepKind::Canary => "Canary",
        ReleaseStepKind::Shadow => "Shadow",
        ReleaseStepKind::Warmup => "Warmup",
        ReleaseStepKind::Cutover => "Cutover",
        ReleaseStepKind::Rollback => "Rollback",
        ReleaseStepKind::OwnershipTransfer => "OwnershipTransfer",
    }
}

fn step_status_name(status: StepStatus) -> &'static str {
    match status {
        StepStatus::Pending => "Pending",
        StepStatus::Running => "Running",
        StepStatus::Succeeded => "Succeeded",
        StepStatus::Failed => "Failed",
        StepStatus::Skipped => "Skipped",
    }
}

fn disposition_name(disposition: ErrorDisposition) -> &'static str {
    match disposition {
        ErrorDisposition::StopNewOrders => "StopNewOrders",
        ErrorDisposition::CancelInFlight => "CancelInFlight",
        ErrorDisposition::Degrade => "Degrade",
        ErrorDisposition::Continue => "Continue",
    }
}

// ---------------------------------------------------------------------------
// Data classes
// ---------------------------------------------------------------------------

/// Directed acyclic workflow task graph submitted to `AlfarsLab` for scheduled execution.
#[pyclass(name = "TaskGraph", from_py_object)]
#[derive(Clone)]
pub struct PyTaskGraph {
    pub(super) inner: TaskGraph,
}

#[pymethods]
impl PyTaskGraph {
    #[new]
    fn new(
        tasks: Vec<PyTaskSpec>,
        edges: Vec<(String, String)>,
        version: String,
    ) -> PyResult<Self> {
        let concurrency_rules = Vec::new();
        Ok(Self {
            inner: TaskGraph {
                tasks: tasks.into_iter().map(|t| t.inner).collect(),
                edges: edges
                    .into_iter()
                    .map(|(a, b)| (TaskId::new(a), TaskId::new(b)))
                    .collect(),
                version,
                concurrency_rules,
            },
        })
    }

    #[getter]
    fn version(&self) -> String {
        self.inner.version.clone()
    }

    #[getter]
    fn tasks(&self) -> Vec<PyTaskSpec> {
        self.inner
            .tasks
            .iter()
            .map(|inner| PyTaskSpec {
                inner: inner.clone(),
            })
            .collect()
    }

    #[getter]
    fn edges(&self) -> Vec<(String, String)> {
        self.inner
            .edges
            .iter()
            .map(|(a, b)| (a.as_str().to_string(), b.as_str().to_string()))
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "TaskGraph(version={:?}, n_tasks={}, n_edges={})",
            self.inner.version,
            self.inner.tasks.len(),
            self.inner.edges.len(),
        )
    }
}

/// Immutable task specification node inside a `TaskGraph` or `ResearchBatch`.
#[pyclass(name = "TaskSpec", from_py_object)]
#[derive(Clone)]
pub struct PyTaskSpec {
    pub(super) inner: TaskSpec,
}

#[pymethods]
impl PyTaskSpec {
    #[new]
    pub(super) fn new(
        id: String,
        kind: String,
        inputs: Vec<String>,
        outputs: Vec<String>,
        retry: PyRetryPolicy,
        depends_on: Vec<String>,
    ) -> PyResult<Self> {
        if id.trim().is_empty() {
            return Err(PyValueError::new_err("task id must be non-empty"));
        }
        Ok(Self {
            inner: TaskSpec {
                id: TaskId::new(id),
                kind: kind_from_str(&kind)?,
                inputs,
                outputs,
                retry: retry.inner,
                depends_on: depends_on.into_iter().map(TaskId::new).collect(),
            },
        })
    }

    #[getter]
    fn id(&self) -> String {
        self.inner.id.as_str().to_string()
    }

    #[getter]
    fn kind(&self) -> String {
        kind_name(&self.inner.kind).to_string()
    }

    #[getter]
    fn inputs(&self) -> Vec<String> {
        self.inner.inputs.clone()
    }

    #[getter]
    fn outputs(&self) -> Vec<String> {
        self.inner.outputs.clone()
    }

    #[getter]
    fn depends_on(&self) -> Vec<String> {
        self.inner
            .depends_on
            .iter()
            .map(|d| d.as_str().to_string())
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "TaskSpec(id={:?}, kind={:?}, n_inputs={}, n_outputs={}, n_deps={})",
            self.inner.id.as_str(),
            kind_name(&self.inner.kind),
            self.inner.inputs.len(),
            self.inner.outputs.len(),
            self.inner.depends_on.len(),
        )
    }
}

/// Error-classification retry policy attached to a `TaskSpec`.
#[pyclass(name = "RetryPolicy", from_py_object)]
#[derive(Clone)]
pub struct PyRetryPolicy {
    pub(super) inner: RetryPolicy,
}

#[pymethods]
impl PyRetryPolicy {
    #[new]
    fn new(error_class: String, max_attempts: usize, backoff_micros: u64) -> PyResult<Self> {
        let error_class = match error_class.as_str() {
            "Retryable" => alfars_lab::ErrorClass::Retryable,
            "NonRetryable" => alfars_lab::ErrorClass::NonRetryable,
            "Escalate" => alfars_lab::ErrorClass::Escalate,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown ErrorClass '{other}'"
                )));
            }
        };
        Ok(Self {
            inner: RetryPolicy {
                error_class,
                max_attempts,
                backoff: Duration::from_micros(backoff_micros),
            },
        })
    }

    #[getter]
    fn error_class(&self) -> String {
        match self.inner.error_class {
            alfars_lab::ErrorClass::Retryable => "Retryable".into(),
            alfars_lab::ErrorClass::NonRetryable => "NonRetryable".into(),
            alfars_lab::ErrorClass::Escalate => "Escalate".into(),
        }
    }

    #[getter]
    fn max_attempts(&self) -> usize {
        self.inner.max_attempts
    }

    #[getter]
    fn backoff_micros(&self) -> u64 {
        self.inner.backoff.0
    }

    fn __repr__(&self) -> String {
        format!(
            "RetryPolicy(error_class={:?}, max_attempts={}, backoff_micros={})",
            self.error_class(),
            self.inner.max_attempts,
            self.inner.backoff.0,
        )
    }
}

/// Batch submission envelope grouping research `TaskSpec` items with scheduling policies.
#[pyclass(name = "ResearchBatch", from_py_object)]
#[derive(Clone)]
pub struct PyResearchBatch {
    pub(super) inner: ResearchBatch,
}

#[pymethods]
impl PyResearchBatch {
    #[new]
    #[pyo3(signature = (batch_id, tasks, priority=0, cancel_policy="CancelQueued", preemption="NoPreempt"))]
    fn new(
        batch_id: String,
        tasks: Vec<PyTaskSpec>,
        priority: usize,
        cancel_policy: &str,
        preemption: &str,
    ) -> PyResult<Self> {
        if batch_id.trim().is_empty() {
            return Err(PyValueError::new_err("batch_id must be non-empty"));
        }
        let cancel_policy = match cancel_policy {
            "CancelQueued" => CancelPolicy::CancelQueued,
            "CancelRunning" => CancelPolicy::CancelRunning,
            "Graceful" => CancelPolicy::Graceful,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown CancelPolicy '{other}'"
                )));
            }
        };
        let preemption = match preemption {
            "PreemptQueued" => PreemptionPolicy::PreemptQueued,
            "PreemptRunning" => PreemptionPolicy::PreemptRunning,
            "NoPreempt" => PreemptionPolicy::NoPreempt,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown PreemptionPolicy '{other}'"
                )));
            }
        };
        Ok(Self {
            inner: ResearchBatch {
                batch_id,
                tasks: tasks.into_iter().map(|t| t.inner).collect(),
                preflight: None,
                priority,
                cancel_policy,
                preemption,
            },
        })
    }

    #[getter]
    fn batch_id(&self) -> String {
        self.inner.batch_id.clone()
    }

    #[getter]
    fn tasks(&self) -> Vec<PyTaskSpec> {
        self.inner
            .tasks
            .iter()
            .map(|inner| PyTaskSpec {
                inner: inner.clone(),
            })
            .collect()
    }

    #[getter]
    fn priority(&self) -> usize {
        self.inner.priority
    }

    #[getter]
    fn cancel_policy(&self) -> String {
        cancel_policy_name(self.inner.cancel_policy).to_string()
    }

    #[getter]
    fn preemption(&self) -> String {
        preemption_policy_name(self.inner.preemption).to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "ResearchBatch(batch_id={:?}, n_tasks={}, priority={}, cancel_policy={:?}, preemption={:?})",
            self.inner.batch_id,
            self.inner.tasks.len(),
            self.inner.priority,
            cancel_policy_name(self.inner.cancel_policy),
            preemption_policy_name(self.inner.preemption),
        )
    }
}

/// Operational governance gate evaluation request specifying a gate kind and input keys.
#[pyclass(name = "GateRequest", from_py_object)]
#[derive(Clone)]
pub struct PyGateRequest {
    pub(super) inner: GateRequest,
}

#[pymethods]
impl PyGateRequest {
    #[new]
    fn new(kind: String, inputs: Vec<String>) -> PyResult<Self> {
        // cr-055: the manual `at` parameter is removed — evaluate() never
        // consumed it; the report time is always clock.now().
        Ok(Self {
            inner: GateRequest {
                kind: gate_kind_from_str(&kind)?,
                inputs,
            },
        })
    }

    #[getter]
    fn kind(&self) -> String {
        gate_kind_name(&self.inner.kind).to_string()
    }

    #[getter]
    fn inputs(&self) -> Vec<String> {
        self.inner.inputs.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "GateRequest(kind={:?}, n_inputs={})",
            gate_kind_name(&self.inner.kind),
            self.inner.inputs.len(),
        )
    }
}

/// Deterministic verdict and check breakdown emitted by `AlfarsLab.gate`.
#[pyclass(name = "GateReport", from_py_object)]
#[derive(Clone)]
pub struct PyGateReport {
    pub(super) inner: GateReport,
}

#[pymethods]
impl PyGateReport {
    #[getter]
    fn request(&self) -> PyGateRequest {
        PyGateRequest {
            inner: self.inner.request.clone(),
        }
    }

    #[getter]
    fn verdict(&self) -> String {
        verdict_str(&self.inner.verdict)
    }

    #[getter]
    fn checks(&self) -> Vec<PyPreflightCheck> {
        self.inner
            .checks
            .iter()
            .map(|inner| PyPreflightCheck {
                inner: inner.clone(),
            })
            .collect()
    }

    #[getter]
    fn at(&self) -> u64 {
        self.inner.at.0
    }

    fn __repr__(&self) -> String {
        format!(
            "GateReport(kind={:?}, verdict={:?}, n_checks={}, at={})",
            gate_kind_name(&self.inner.request.kind),
            verdict_str(&self.inner.verdict),
            self.inner.checks.len(),
            self.inner.at.0,
        )
    }
}

/// Single named pass/warn/fail check entry inside a gate, preflight, or watchdog report.
#[pyclass(name = "PreflightCheck", from_py_object)]
#[derive(Clone)]
pub struct PyPreflightCheck {
    pub(super) inner: PreflightCheck,
}

#[pymethods]
impl PyPreflightCheck {
    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }

    #[getter]
    fn status(&self) -> String {
        match self.inner.status {
            alfars_lab::CheckStatus::Pass => "Pass".into(),
            alfars_lab::CheckStatus::Warn => "Warn".into(),
            alfars_lab::CheckStatus::Fail => "Fail".into(),
        }
    }

    #[getter]
    fn detail(&self) -> String {
        self.inner.detail.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "PreflightCheck(name={:?}, status={:?})",
            self.inner.name,
            self.status(),
        )
    }
}

/// Aggregate preflight readiness report emitted by `AlfarsLab.preflight`.
#[pyclass(name = "PreflightReport", from_py_object)]
#[derive(Clone)]
pub struct PyPreflightReport {
    pub(super) inner: PreflightReport,
}

#[pymethods]
impl PyPreflightReport {
    #[getter]
    fn ok(&self) -> bool {
        self.inner.ok
    }

    #[getter]
    fn checks(&self) -> Vec<PyPreflightCheck> {
        self.inner
            .checks
            .iter()
            .map(|inner| PyPreflightCheck {
                inner: inner.clone(),
            })
            .collect()
    }

    #[getter]
    fn at(&self) -> u64 {
        self.inner.at.0
    }

    fn __repr__(&self) -> String {
        format!(
            "PreflightReport(ok={}, n_checks={}, at={})",
            if self.inner.ok { "True" } else { "False" },
            self.inner.checks.len(),
            self.inner.at.0,
        )
    }
}

/// Execution status and emitted artifact handles for a submitted or rerun task.
#[pyclass(name = "RunReport", from_py_object)]
#[derive(Clone)]
pub struct PyRunReport {
    pub(super) inner: RunReport,
}

#[pymethods]
impl PyRunReport {
    #[getter]
    fn task_id(&self) -> String {
        self.inner.task_id.as_str().to_string()
    }

    #[getter]
    fn state(&self) -> String {
        state_name(&self.inner.state).to_string()
    }

    #[getter]
    fn started_at(&self) -> u64 {
        self.inner.started_at.0
    }

    #[getter]
    fn finished_at(&self) -> Option<u64> {
        self.inner.finished_at.map(|t| t.0)
    }

    #[getter]
    fn artifacts(&self) -> Vec<String> {
        self.inner.artifacts.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "RunReport(task_id={:?}, state={:?}, n_artifacts={})",
            self.inner.task_id.as_str(),
            state_name(&self.inner.state),
            self.inner.artifacts.len(),
        )
    }
}

/// Version-bound deployment plan binding release/config versions, window, steps, and rollback.
#[pyclass(name = "ReleasePlan", from_py_object)]
#[derive(Clone)]
pub struct PyReleasePlan {
    pub(super) inner: ReleasePlan,
}

#[pymethods]
impl PyReleasePlan {
    #[new]
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors ReleasePlan Python constructor signature"
    )]
    #[pyo3(signature = (release_id, version, config_version, target, window, shadow=false, takeover_steps=None, rollback=None, approval=None))]
    fn new(
        release_id: String,
        version: String,
        config_version: String,
        target: String,
        window: (Bound<'_, PyAny>, Bound<'_, PyAny>),
        shadow: bool,
        takeover_steps: Option<Vec<(String, String)>>,
        rollback: Option<(String, Vec<String>, String)>,
        approval: Option<u64>,
    ) -> PyResult<Self> {
        if release_id.trim().is_empty() {
            return Err(PyValueError::new_err("release_id must be non-empty"));
        }
        if version.trim().is_empty() {
            return Err(PyValueError::new_err("version must be non-empty"));
        }
        if config_version.trim().is_empty() {
            return Err(PyValueError::new_err("config_version must be non-empty"));
        }
        if target.trim().is_empty() {
            return Err(PyValueError::new_err("target must be non-empty"));
        }
        let takeover_steps = takeover_steps
            .unwrap_or_default()
            .into_iter()
            .map(|(name, kind)| {
                if name.trim().is_empty() {
                    return Err(PyValueError::new_err(
                        "takeover step name must be non-empty",
                    ));
                }
                let kind = match kind.as_str() {
                    "Canary" => ReleaseStepKind::Canary,
                    "Shadow" => ReleaseStepKind::Shadow,
                    "Warmup" => ReleaseStepKind::Warmup,
                    "Cutover" => ReleaseStepKind::Cutover,
                    "Rollback" => ReleaseStepKind::Rollback,
                    "OwnershipTransfer" => ReleaseStepKind::OwnershipTransfer,
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "unknown ReleaseStepKind '{other}'"
                        )));
                    }
                };
                Ok(ReleaseStep {
                    name,
                    kind,
                    status: StepStatus::Pending,
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let rollback = rollback
            .map(|(trigger, steps, compatibility)| RollbackPlan {
                trigger,
                steps,
                compatibility,
            })
            .unwrap_or(RollbackPlan {
                trigger: String::new(),
                steps: Vec::new(),
                compatibility: String::new(),
            });
        let window = DateRange::new(date_from_py(&window.0)?, date_from_py(&window.1)?)
            .ok_or_else(|| PyValueError::new_err("window start must be <= end"))?;
        Ok(Self {
            inner: ReleasePlan {
                release_id,
                version,
                config_version,
                target,
                shadow,
                takeover_steps,
                window,
                rollback,
                approval: approval.map(ApprovalId),
            },
        })
    }

    #[getter]
    fn release_id(&self) -> String {
        self.inner.release_id.clone()
    }

    #[getter]
    fn version(&self) -> String {
        self.inner.version.clone()
    }

    #[getter]
    fn config_version(&self) -> String {
        self.inner.config_version.clone()
    }

    #[getter]
    fn target(&self) -> String {
        self.inner.target.clone()
    }

    #[getter]
    fn shadow(&self) -> bool {
        self.inner.shadow
    }

    #[getter]
    fn takeover_steps(&self) -> Vec<(String, String, String)> {
        self.inner
            .takeover_steps
            .iter()
            .map(|step| {
                (
                    step.name.clone(),
                    release_step_kind_name(step.kind).to_string(),
                    step_status_name(step.status).to_string(),
                )
            })
            .collect()
    }

    #[getter]
    fn window(&self) -> (String, String) {
        (
            fmt_date(self.inner.window.start()),
            fmt_date(self.inner.window.end()),
        )
    }

    #[getter]
    fn rollback(&self) -> (String, Vec<String>, String) {
        (
            self.inner.rollback.trigger.clone(),
            self.inner.rollback.steps.clone(),
            self.inner.rollback.compatibility.clone(),
        )
    }

    #[getter]
    fn approval(&self) -> Option<u64> {
        self.inner.approval.as_ref().map(|id| id.0)
    }

    fn __repr__(&self) -> String {
        format!(
            "ReleasePlan(release_id={:?}, version={:?}, target={:?}, shadow={})",
            self.inner.release_id,
            self.inner.version,
            self.inner.target,
            if self.inner.shadow { "True" } else { "False" },
        )
    }
}

/// Immutable audited deployment or rollback record emitted by `AlfarsLab.deploy` / `rollback`.
#[pyclass(name = "DeploymentRecord", from_py_object)]
#[derive(Clone)]
pub struct PyDeploymentRecord {
    pub(super) inner: DeploymentRecord,
}

#[pymethods]
impl PyDeploymentRecord {
    #[getter]
    fn release_id(&self) -> String {
        self.inner.release_id.clone()
    }

    #[getter]
    fn version(&self) -> String {
        self.inner.version.clone()
    }

    #[getter]
    fn config_version(&self) -> String {
        self.inner.config_version.clone()
    }

    #[getter]
    fn env_diff(&self) -> Option<String> {
        self.inner.env_diff.clone()
    }

    #[getter]
    fn at(&self) -> u64 {
        self.inner.at.0
    }

    #[getter]
    fn audit_id(&self) -> u64 {
        self.inner.audit_id.0
    }

    fn __repr__(&self) -> String {
        format!(
            "DeploymentRecord(release_id={:?}, version={:?}, audit_id={}, at={})",
            self.inner.release_id, self.inner.version, self.inner.audit_id.0, self.inner.at.0,
        )
    }
}

/// Liveness health report emitted by `AlfarsLab.watchdog`.
#[pyclass(name = "WatchdogReport", from_py_object)]
#[derive(Clone)]
pub struct PyWatchdogReport {
    pub(super) inner: WatchdogReport,
}

#[pymethods]
impl PyWatchdogReport {
    #[getter]
    fn self_ok(&self) -> bool {
        self.inner.self_ok
    }

    #[getter]
    fn checks(&self) -> Vec<PyPreflightCheck> {
        self.inner
            .checks
            .iter()
            .map(|inner| PyPreflightCheck {
                inner: inner.clone(),
            })
            .collect()
    }

    #[getter]
    fn at(&self) -> u64 {
        self.inner.at.0
    }

    fn __repr__(&self) -> String {
        format!(
            "WatchdogReport(self_ok={}, n_checks={}, at={})",
            if self.inner.self_ok { "True" } else { "False" },
            self.inner.checks.len(),
            self.inner.at.0,
        )
    }
}

/// Timestamped operational telemetry metric sample emitted by `AlfarsLab.telemetry`.
#[pyclass(name = "TelemetryEvent", from_py_object)]
#[derive(Clone)]
pub struct PyTelemetryEvent {
    pub(super) inner: TelemetryEvent,
}

#[pymethods]
impl PyTelemetryEvent {
    #[getter]
    fn at(&self) -> u64 {
        self.inner.at.0
    }

    #[getter]
    fn kind(&self) -> String {
        match self.inner.kind {
            TelemetryKind::Latency => "Latency".into(),
            TelemetryKind::Throughput => "Throughput".into(),
            TelemetryKind::ErrorRate => "ErrorRate".into(),
            TelemetryKind::QueueDepth => "QueueDepth".into(),
            TelemetryKind::Resource => "Resource".into(),
        }
    }

    #[getter]
    fn module(&self) -> String {
        self.inner.module.clone()
    }

    #[getter]
    fn metric(&self) -> String {
        self.inner.metric.clone()
    }

    #[getter]
    fn value(&self) -> f64 {
        self.inner.value
    }

    fn __repr__(&self) -> String {
        format!(
            "TelemetryEvent(module={:?}, kind={:?}, metric={:?}, value={}, at={})",
            self.inner.module,
            self.kind(),
            self.inner.metric,
            self.inner.value,
            self.inner.at.0,
        )
    }
}

/// Mid-session incident response protocol recorded via `AlfarsLab.incident`.
#[pyclass(name = "IncidentProtocol", from_py_object)]
#[derive(Clone)]
pub struct PyIncidentProtocol {
    pub(super) inner: IncidentProtocol,
}

#[pymethods]
impl PyIncidentProtocol {
    #[new]
    #[pyo3(signature = (protocol_id, trigger, disposition, steps, audit_id=0))]
    fn new(
        protocol_id: String,
        trigger: String,
        disposition: String,
        steps: Vec<String>,
        audit_id: u64,
    ) -> PyResult<Self> {
        if protocol_id.trim().is_empty() {
            return Err(PyValueError::new_err("protocol_id must be non-empty"));
        }
        if trigger.trim().is_empty() {
            return Err(PyValueError::new_err("trigger must be non-empty"));
        }
        Ok(Self {
            inner: IncidentProtocol {
                protocol_id,
                trigger,
                disposition: disposition_from_str(&disposition)?,
                steps,
                audit_id: ArchiveId(audit_id),
            },
        })
    }

    #[getter]
    fn protocol_id(&self) -> String {
        self.inner.protocol_id.clone()
    }

    #[getter]
    fn trigger(&self) -> String {
        self.inner.trigger.clone()
    }

    #[getter]
    fn disposition(&self) -> String {
        disposition_name(self.inner.disposition).to_string()
    }

    #[getter]
    fn steps(&self) -> Vec<String> {
        self.inner.steps.clone()
    }

    #[getter]
    fn audit_id(&self) -> u64 {
        self.inner.audit_id.0
    }

    fn __repr__(&self) -> String {
        format!(
            "IncidentProtocol(protocol_id={:?}, disposition={:?}, n_steps={}, audit_id={})",
            self.inner.protocol_id,
            disposition_name(self.inner.disposition),
            self.inner.steps.len(),
            self.inner.audit_id.0,
        )
    }
}
