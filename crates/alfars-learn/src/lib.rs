//! Pure numerical and tensor causal ML/DL engine (`L2a`) for `alfa.rs`.
//!
//! Depends strictly on L0a `alfars-core` (zero financial domain contracts, zero L1 I/O,
//! zero `unsafe`, zero disk I/O). Higher L2b domain layers (`alfars-strat`, `alfars-expr`,
//! `alfars-risk`, `alfars-book`, `alfars-executor`, `alfars-diag`) may consume `alfars-learn`
//! unidirectionally without cycles.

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
pub mod gbdt;
pub mod linear;
#[cfg(feature = "nn")]
pub mod nn;
pub mod nn_spec;
pub mod schedule;

pub use cross_impact::{
    CrossImpactConfig, CrossImpactDayFit, CrossImpactPenalty, CrossImpactSlicePanel,
    CrossImpactWalkForwardResult, fit_predict_cross_impact_day, run_cross_impact_walkforward,
};
pub use error::LearnError;
pub use gbdt::FeatureColumnSource;
pub use gbdt::booster::{
    FEATURE_BLOCK_ROWS, FittedLgbmPredictor, NativeLgbmFit, ResearchLgbmFit, ResearchLgbmFitInput,
    fit_native_columns, fit_predict_research, fit_predict_research_ext, training_allocation,
};
pub use gbdt::params::{
    LgbmTrainingDecl, NATIVE_LGBM_PACKAGE_VERSION, ParsedMonotoneConstraints, ResearchLgbmParams,
    is_ranking_objective, json_lgbm_params_to_string_map, monotone_to_json_value,
    native_lightgbm_parameters, parse_monotone_from_json_value, resolve_lgbm_monotone_constraints,
};
pub use linear::{
    GramStats, LinearModelKind, LinearWfConfig, LinearWindowFit, PrefixGrams,
    accumulate_per_date_grams, fit_linear_window,
};
pub use nn_spec::{
    NeuralLossKind, NeuralModelKind, NeuralPanelInput, NeuralTrainConfig, NeuralWindowFit,
    SubspaceProjectionKind, fit_predict_neural_window,
};
pub use schedule::{
    DateWalkForwardChunk, FitMode, LiveRefitMode, RefitCadence, WalkForwardBounds,
    WalkForwardWindow, build_walkforward_schedule, build_walkforward_schedule_with_cadence,
    resolve_live_refit_train_window, resolve_walkforward_windows, walk_forward_windows,
};

/// Returns `true` when the optional pure-Rust Burn neural backend (`nn`) is compiled in.
#[must_use]
pub const fn nn_feature_enabled() -> bool {
    cfg!(feature = "nn")
}

/// Returns the build provenance hash from L0a `alfars-core` for deterministic model metadata.
#[must_use]
pub fn producer_code_hash() -> &'static str {
    alfars_core::provenance::git_hash()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nn_feature_flag_matches_cfg() {
        assert_eq!(nn_feature_enabled(), cfg!(feature = "nn"));
        assert!(!producer_code_hash().trim().is_empty());
    }

    #[test]
    fn feature_disabled_error_formats_cleanly() {
        let err = LearnError::feature_disabled("nn", "rebuild with --features nn");
        assert!(err.to_string().contains("nn"));
        assert!(err.to_string().contains("--features nn"));
        assert_eq!(
            err,
            LearnError::FeatureDisabled {
                feature: "nn",
                hint: "rebuild with --features nn",
            }
        );
    }

    #[cfg(feature = "nn")]
    #[test]
    fn burn_flex_autodiff_device_initializes_pure_rust() {
        let dev = burn::tensor::Device::flex().autodiff();
        let zeros: burn::tensor::Tensor<2> = burn::tensor::Tensor::zeros([2, 3], &dev);
        assert_eq!(zeros.dims(), [2, 3]);
    }
}
