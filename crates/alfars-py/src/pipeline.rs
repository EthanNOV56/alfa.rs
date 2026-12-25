//! Native Rust PyO3 surface for declarative research pipelines, physical
//! future-truncation PIT auditing, multi-pipeline batch comparisons, live
//! inference (`lag_sessions = 0`), and chronological pseudo-production replay
//! (`LinearSpec`, `LgbmSpec`, `OnlineExpertSpec`, `BlendSpec`, `Pipeline`,
//! `PipelineRun`, `PipelineComparison`, `LivePrediction`, `PseudoProdResult`,
//! `TruncationAuditReport`).

mod audit;
mod ensemble_specs;
mod helpers;
mod live;
mod live_prediction;
mod model_specs;
mod neural_specs;
mod pseudo_prod;
mod results;
mod run;
mod spec;

pub(crate) use audit::{AuditTruncationArgs, audit_truncation_for_lab};
pub(crate) use ensemble_specs::{PyBlendSpec, PyOnlineExpertSpec};
pub(crate) use live::{PredictLiveArgs, predict_live_for_lab};
pub(crate) use live_prediction::PyLivePrediction;
pub(crate) use model_specs::{PyLgbmSpec, PyLinearSpec};
pub(crate) use neural_specs::{PyDirectWeightsGuardrail, PyNeuralSpec, parse_neural_loss_arg};
pub(crate) use pseudo_prod::{
    AuditParityArgs, PseudoProdArgs, PyPseudoProdResult, audit_parity_for_lab,
    run_pseudo_prod_for_lab,
};
pub(crate) use results::{PyPipelineComparison, PyPipelineRun, PyTruncationAuditReport};
pub(crate) use run::{RunPipelinesArgs, run_pipeline_for_lab, run_pipelines_for_lab};
pub(crate) use spec::PyPipeline;
