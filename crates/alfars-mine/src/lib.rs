//! L3 Depth-0 expression mining plane (`alfars-mine`, ADR-019).
//!
//! 100% legacy-free, zero intra-L3 dependencies, `#![forbid(unsafe_code)]`,
//! and strictly acyclic 11-module Rust 2024 core DAG.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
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

pub mod distributed;
pub mod error;
pub mod evaluator;
pub(crate) mod external;
pub mod gp;
pub mod grammar;
pub(crate) mod hash;
pub mod llm;
pub mod provider;
pub mod records;
pub mod search;

pub use distributed::{
    DistributedMineCheckpoint, DistributedMineDiscoveryPayload, MineEngine, PortableMiningPhase,
    validate_distributed_mine_result,
};
pub use error::MineError;
pub use evaluator::{CheckedFitnessEvaluator, PanelCacheStats, PanelFitnessEvaluator, correlation};
pub use gp::gp_execution_decl;
pub use grammar::{
    CandidateExpr, MAX_MINE_EXPR_DEPTH, MineExternalCandidateDisposition,
    MineExternalCandidateRejection, PerturbationDecl, PerturbationSpec, ProvenanceLog,
    SimplifyDecl, SourceKind, SourceProvenance, classify_candidate, validate_checked_grammar,
};
pub use provider::{
    MineProviderProfileV2, MineProviderSelection, MineProviderThinking, MineProviderTransport,
    ProviderSourceBatchV2,
};
pub use records::{
    MineCandidateScore, MineEquivalenceDisposition, MineEquivalenceEvidence,
    MineExternalCandidateEvidence, MineExternalCompletionDecl, MineExternalModelDecl,
    MineExternalRequestCheckpoint, MineExternalRequestPlan, MineExternalRequestState,
    MineExternalSourceBatch, MineExternalSourceId, MineGpExecutionDecl, MinePhase, MineRunRecord,
    MineRunRecordAssembly, MineRunRequest, MineRunSourceDecl, MineScoreEvidence,
    MineScoreRejection, MineSourcePlanDecl, MineTaskAllocationPlan, derive_gp_seed,
    local_external_request_id, mine_execution_fingerprint, mine_task_allocation_plan,
    resolve_recommended_expressions, seal_mine_run_record,
};
pub use search::{ExternalSearchResult, GpSearchResult, run_external_search, run_gp_search};
