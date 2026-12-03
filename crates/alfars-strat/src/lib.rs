//! Strategy & signal synthesis layer: walk-forward linear models, online Hedge
//! experts, and native LightGBM C-API GBDT integration.

#![cfg_attr(not(test), deny(clippy::unwrap_used))]

mod contract;
mod error;
mod factor_warehouse;
mod method;
mod model;
mod online;
mod signal;
mod stream;
mod synthesis;
pub use synthesis::assign_percentiles;
mod version;
mod weight;

#[cfg(test)]
mod tests;

pub use contract::{
    MappingShape, MissingAction, MissingHandling, SamplingSemantics, SignConvention, SignalMapping,
    StratContract, StratId,
};
pub use error::StratError;
pub use factor_warehouse::*;
pub use method::{BuiltinMethod, SynthesisMethod};
pub use model::train_native_lightgbm_series;
pub use model::{
    FEATURE_BLOCK_ROWS, FeatureColumns, FeatureTransformKind, FittedLgbmPredictor, GramStats,
    ImputePolicy, LinearModelKind, LinearWfConfig, LinearWindowFit, NativeLgbmFit,
    OnlineExpertConfig, OnlineExpertMethod, OnlineExpertOutput, OnlineLossKind, PrefixGrams,
    ResearchLgbmFit, ResearchLgbmParams, fit_linear_window, fit_native_columns,
    fit_predict_research, is_multiclass_objective, live_weights_as_of, post_zscore_plane,
    predict_online_live_row, project_bounded_simplex, purged_date_tscv_splits, run_online_expert,
    solve_cd_gram, solve_ridge_gram, training_allocation, transform_and_impute_cs_row,
    transform_cs_row_in_place,
};
pub use model::{
    LinearModel, ModelContract, ModelFitInput, ModelHyperparams, ModelId, ModelInputSchema,
    ModelOutputKind, ModelOutputSchema, ModelParams, ModelPredictInput, ModelRegistry,
    ModelSnapshot, ModelStreaming, ModelVersion, NativeLightgbmModel, ResourceDecl,
};
pub use model::{fit_native_lightgbm, native_lightgbm_parameters};
pub use online::{InitWeights, MwuConfig, MwuLoss};
pub use signal::{
    InfoSet, Signal, SignalArtifactRef, SignalCtx, SignalError, SignalHealth, SignalValues,
};
pub use stream::{FitAccumulator, L3Degradation, plan_l3_fit};
pub use synthesis::{MissingPolicy, PreviewMethod, synthesize_owner_builtin};
pub use version::{SynthesisParamVersion, SynthesisParamVersionId};
pub use weight::{
    AdjustmentTrigger, BuiltinPayload, WeightAdjustmentRecord, WeightLedger, WeightVersion,
};
