//! Distributed research coordinator, worker runtime, HTTP control plane,
//! and Golden-4 multi-node operator/worker harness extracted from `alfars-lab`.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::panic))]

pub mod coordination_audit;
mod coordinator;
mod golden4_operator;
#[cfg(test)]
mod golden4_tests;
mod golden4_worker;
mod http;
mod research;
mod worker;

#[doc(hidden)]
pub use coordinator::run_research_coordinator;
#[doc(hidden)]
pub use golden4_operator::run_golden4_operator;
pub use http::serve_research_listener;
pub use research::{
    DistributedLab, DistributedResearchCoordinator, DistributedResearchErrorBody,
    DistributedResearchErrorCode, DistributedResearchLaunchConfig, DistributedTaskLimits,
    MiningWave, MiningWaveId, MiningWaveSpec, MiningWaveSpecId, MiningWaveState,
    ResearchBlobLeaseAuthorization, ResearchBlobUploadReceipt, ResearchSemanticOwnerKind,
    ResearchTaskCheckpoint, ResearchTaskCheckpointId, ResearchTaskCheckpointReceipt,
    ResearchTaskCheckpointRequest, ResearchTaskCommitRequest, ResearchTaskEnvelope, ResearchTaskId,
    ResearchTaskInputKind, ResearchTaskInputOwner, ResearchTaskKind, ResearchTaskLease,
    ResearchTaskReceipt, ResearchTaskReceiptId, ResearchTaskRenewResponse, ResearchTaskResult,
    ResearchTaskState, ResearchTaskStatus, ResearchWorkerArchitecture,
    ResearchWorkerBinaryAdmission, ResearchWorkerBuild, ResearchWorkerCapability,
    ResearchWorkerCompatibilityPolicy, ResearchWorkerCompute, ResearchWorkerDeclaration,
    ResearchWorkerDrainReceipt, ResearchWorkerId, ResearchWorkerLeaseDirective,
    ResearchWorkerLeaseRequest, ResearchWorkerLeaseResponse, ResearchWorkerOperatingSystem,
    ResearchWorkerPlatform, ResearchWorkerSession, ResearchWorkerSessionId, ResearchWorkerState,
    from_distributed_config, load_distributed_research_config,
};
#[doc(hidden)]
pub use worker::run_research_worker;
