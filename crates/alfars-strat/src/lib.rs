//! Strategy & signal synthesis layer: pure-compute walk-forward linear models,
//! online Hedge experts, stateless preview blending, and native LightGBM C-API
//! integration (`ADR-011`, zero L1 production dependencies, zero disk I/O).

#![deny(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

pub mod error;
pub mod legacy;
pub mod lgbm;
pub mod linear;
pub mod online;
pub mod preprocess;
pub mod schedule;
pub mod synthesis;

#[cfg(test)]
mod tests;

pub use error::{StratError, StratStage};
pub use lgbm::FeatureColumnSource;
pub use lgbm::booster::{
    FittedLgbmPredictor, NativeLgbmFit, ResearchLgbmFit, fit_native_columns, fit_predict_research,
};
pub use lgbm::ffi::{FEATURE_BLOCK_ROWS, training_allocation};
pub use lgbm::params::{
    LgbmTrainingDecl, NATIVE_LGBM_PACKAGE_VERSION, ParsedMonotoneConstraints, ResearchLgbmParams,
    json_lgbm_params_to_string_map, monotone_to_json_value, native_lightgbm_parameters,
    parse_monotone_from_json_value, resolve_lgbm_monotone_constraints,
};
pub use linear::{
    GramStats, LinearModelKind, LinearWfConfig, LinearWindowFit, PrefixGrams,
    accumulate_per_date_grams, fit_linear_window, post_zscore_plane, score_linear_live_row,
};
pub use online::{
    LiveOnlineExpertOutcome, OnlineExpertConfig, OnlineExpertMethod, OnlineExpertOutput,
    OnlineExpertSummary, OnlineLossKind, build_expert_planes, run_online_expert,
    score_online_expert_live_row,
};
pub use preprocess::{
    FactorPanelView, FeatureTransformKind, ImputePolicy, compute_fwd_ret_plane,
    prepare_feature_matrix, transform_and_impute_cs_row, transform_cs_row_in_place,
};
pub use schedule::{
    DateWalkForwardChunk, FitMode, LiveRefitMode, WalkForwardBounds, WalkForwardWindow,
    build_walkforward_schedule, resolve_live_refit_train_window, resolve_walkforward_windows,
    walk_forward_windows,
};
pub use synthesis::{MissingPolicy, PreviewMethod, blend_live_rows, preview, preview_ext};
