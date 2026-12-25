//! Declarative `Pipeline` specification, pure-Rust `PipelineRunner` execution
//! runtime, and hoisted close-of-day live prediction (`ADR-020`).

pub mod live_predict;
pub mod neural_spec;
pub mod runner;
pub mod spec;

pub use neural_spec::{
    NeuralSpec, PipelineEcologicalPlan, parse_refit_cadence, validate_pipeline_ecological_roles,
};
pub use spec::{
    AlignedMatrixCompareResult, BlendSpec, BlendWeights, LgbmSpec, LinearSpec, ModelSpec,
    OnlineExpertPipelineSpec, PipelineSpec, TruncationAuditReport, TruncationAuditRow,
    UniverseSpecDto, canonical_json_string, canonical_sha256_prefix16, compare_aligned_matrices,
    count_universe_mismatches, hash_external_factor_tensor,
};
