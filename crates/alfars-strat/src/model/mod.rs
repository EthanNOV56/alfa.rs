//! Model infrastructure (L3-P2). Layout per design/08 (cr-l3-004) and
//! algo strat-model-infra (cr-l3-006).

mod columns;
pub mod contract;
mod gbdt;
mod gbdt_blocks;
pub mod linear;
pub mod linear_wf;
#[path = "ref.rs"]
pub mod model_ref;
mod native_lightgbm;
pub mod online_expert;
mod scratch;
pub use columns::{FEATURE_BLOCK_ROWS, FeatureColumns};
pub use gbdt::{
    FittedLgbmPredictor, NativeLgbmFit, ResearchLgbmFit, ResearchLgbmParams, fit_predict_research,
    is_multiclass_objective,
};
pub use gbdt_blocks::{fit_columns as fit_native_columns, training_allocation};
pub use online_expert::{
    OnlineExpertConfig, OnlineExpertMethod, OnlineExpertOutput, OnlineLossKind, live_weights_as_of,
    predict_online_live_row, run_online_expert,
};
pub mod registry;
pub mod version;

pub use contract::{
    ModelContract, ModelFitInput, ModelInputSchema, ModelOutputKind, ModelOutputSchema,
    ModelPredictInput, ModelStreaming, ResourceDecl,
};
pub use gbdt::train_series as train_native_lightgbm_series;
pub use gbdt::{
    fit_predict as fit_native_lightgbm, native_parameters as native_lightgbm_parameters,
};
pub use linear::LinearModel;
pub use linear_wf::{
    FeatureTransformKind, GramStats, ImputePolicy, LinearModelKind, LinearWfConfig,
    LinearWindowFit, PrefixGrams, fit_linear_window, post_zscore_plane, project_bounded_simplex,
    purged_date_tscv_splits, solve_cd_gram, solve_ridge_gram, transform_and_impute_cs_row,
    transform_cs_row_in_place,
};
pub use model_ref::ModelId;
pub use native_lightgbm::NativeLightgbmModel;
pub use registry::ModelRegistry;
pub use version::{ModelHyperparams, ModelParams, ModelSnapshot, ModelVersion};
