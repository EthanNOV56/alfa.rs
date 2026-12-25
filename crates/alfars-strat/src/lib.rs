//! Strategy & signal synthesis domain layer (`L2b`): cross-sectional feature preprocessing,
//! stateless signal preview blending, causal online expert stacking, model output role
//! guardrails, and thin adapters/re-exports over pure L2a `alfars-learn` (`ADR-011`, zero
//! L1 production dependencies, zero `unsafe`, zero disk I/O).

#![forbid(unsafe_code)]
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

pub mod cross_impact;
pub mod error;
pub mod lgbm;
pub mod linear;
pub mod online;
pub mod preprocess;
pub mod roles;
pub mod schedule;
pub mod synthesis;

#[cfg(test)]
mod tests;

pub use cross_impact::{
    CrossImpactConfig, CrossImpactDayFit, CrossImpactDayPanel, CrossImpactPenalty,
    CrossImpactSlicePanel, CrossImpactWalkForwardResult, fit_predict_cross_impact_day,
    run_cross_impact_walkforward,
};
pub use error::{StratError, StratStage};
pub use lgbm::FeatureColumnSource;
pub use lgbm::booster::{
    FEATURE_BLOCK_ROWS, FittedLgbmPredictor, NativeLgbmFit, ResearchLgbmFit, ResearchLgbmFitInput,
    fit_native_columns, fit_predict_research, fit_predict_research_ext, training_allocation,
};
pub use lgbm::params::{
    LgbmTrainingDecl, NATIVE_LGBM_PACKAGE_VERSION, ParsedMonotoneConstraints, ResearchLgbmParams,
    is_ranking_objective, json_lgbm_params_to_string_map, monotone_to_json_value,
    native_lightgbm_parameters, parse_monotone_from_json_value, resolve_lgbm_monotone_constraints,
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
pub use roles::{DirectWeightsGuardrail, ModelOutputRole, validate_and_project_direct_weights};
pub use schedule::{
    DateWalkForwardChunk, FitMode, LiveRefitMode, RefitCadence, WalkForwardBounds,
    WalkForwardWindow, build_walkforward_schedule, build_walkforward_schedule_with_cadence,
    resolve_live_refit_train_window, resolve_walkforward_windows, walk_forward_windows,
};
pub use synthesis::{MissingPolicy, PreviewMethod, blend_live_rows, preview, preview_ext};
