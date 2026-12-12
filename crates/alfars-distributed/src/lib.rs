//! Distributed research coordinator, worker runtime, HTTP control plane,
//! and fail-closed coordination audit replay plane (L3 Depth-3, ADR-021).
//!
//! Organized as a strictly acyclic 16-file Rust 2024 DAG with zero `legacy/`
//! module, zero L2 dependencies, and `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![cfg_attr(
    not(test),
    deny(
        unused_crate_dependencies,
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

mod authority;
mod config;
pub mod coordination_audit;
mod coordinator;
mod error;
mod http;
mod runtime;
mod task_exec;
mod transfer;
mod types;
mod worker;

pub use alfars_contracts::domain_ids::distributed::{
    DistributedResearchErrorCode, MiningWaveId, MiningWaveSpecId, ResearchWorkerId,
    ResearchWorkerSessionId,
};
pub use config::{DistributedResearchLaunchConfig, load_distributed_research_config};
pub use coordinator::DistributedResearchCoordinator;
pub use http::serve_research_listener;
pub use runtime::{from_distributed_config, run_research_coordinator_until};
pub use types::{
    DistributedTaskLimits, MiningWave, MiningWaveSpec, MiningWaveState, ResearchWorkerArchitecture,
    ResearchWorkerBuild, ResearchWorkerCapability, ResearchWorkerCompute,
    ResearchWorkerDrainReceipt, ResearchWorkerOperatingSystem, ResearchWorkerPlatform,
    ResearchWorkerSession, ResearchWorkerState,
};
#[doc(hidden)]
pub use worker::run_research_worker;
