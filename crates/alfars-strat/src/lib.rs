//! Strategy & signal synthesis layer: pure-compute walk-forward linear models,
//! online Hedge experts, stateless preview blending, and native LightGBM C-API
//! integration (`ADR-011`, zero L1 production dependencies, zero disk I/O).

#![deny(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub mod error;
pub mod legacy;
pub mod lgbm;
pub mod linear;
pub mod online;
pub mod preprocess;
pub mod synthesis;

#[cfg(test)]
mod tests;

pub use error::{StratError, StratStage};
pub use lgbm::FeatureColumnSource;
pub use lgbm::booster::{
    FittedLgbmPredictor, NativeLgbmFit, ResearchLgbmFit, fit_native_columns, fit_native_lightgbm,
    fit_predict_research, predict_booster_bytes,
};
pub use lgbm::ffi::{FEATURE_BLOCK_ROWS, training_allocation};
pub use lgbm::params::{
    LgbmTrainingDecl, NATIVE_LGBM_PACKAGE_VERSION, ResearchLgbmParams, is_multiclass_objective,
    native_lightgbm_parameters,
};
pub use linear::{
    GramStats, LinearModelKind, LinearWfConfig, LinearWindowFit, PrefixGrams, fit_linear_window,
    post_zscore_plane, project_bounded_simplex, purged_date_tscv_splits, solve_cd_gram,
    solve_ridge_gram,
};
pub use online::{
    OnlineExpertConfig, OnlineExpertMethod, OnlineExpertOutput, OnlineLossKind, live_weights_as_of,
    predict_online_live_row, run_online_expert,
};
pub use preprocess::{
    FactorPanelView, FeatureTransformKind, ImputePolicy, transform_and_impute_cs_row,
    transform_cs_row_in_place,
};
pub use synthesis::{MissingPolicy, PreviewMethod, preview, preview_ext};
