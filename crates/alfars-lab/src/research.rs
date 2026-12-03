//! Research batch orchestration types (lab-surface §1.2).

use super::gates::PreflightReport;
use super::scheduler::TaskSpec;

/// Batch submission envelope for research workloads.
#[derive(Debug, Clone, PartialEq)]
pub struct ResearchBatch {
    pub batch_id: String,
    pub tasks: Vec<TaskSpec>,
    pub preflight: Option<PreflightReport>,
    pub priority: usize,
    pub cancel_policy: CancelPolicy,
    pub preemption: PreemptionPolicy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CancelPolicy {
    CancelQueued,
    CancelRunning,
    Graceful,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreemptionPolicy {
    PreemptQueued,
    PreemptRunning,
    NoPreempt,
}

/// Cascade recomputation storm guard (B41); B4 keeps the declaration type;
/// enforcement lands with the B5 wiring batch.
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeControl {
    pub max_recompute: usize,
    pub storm_guard: bool,
    pub at: alfars_core::temporal::Timestamp,
}

/// Convenience constructor used by tests and bindings.
impl ResearchBatch {
    pub fn new(batch_id: impl Into<String>, tasks: Vec<TaskSpec>) -> Self {
        Self {
            batch_id: batch_id.into(),
            tasks,
            preflight: None,
            priority: 0,
            cancel_policy: CancelPolicy::CancelQueued,
            preemption: PreemptionPolicy::NoPreempt,
        }
    }
}
