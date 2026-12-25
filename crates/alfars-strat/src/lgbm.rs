//! Thin explicit facade re-exporting pure-Rust ArborSum `0.2.1` GBDT primitives from
//! L2a `alfars-learn::gbdt` (zero duplicate GBDT engine).

pub use alfars_learn::gbdt::FeatureColumnSource;

pub mod booster {
    pub use alfars_learn::gbdt::booster::{
        FEATURE_BLOCK_ROWS, FittedLgbmPredictor, NativeLgbmFit, ResearchLgbmFit,
        ResearchLgbmFitInput, fit_native_columns, fit_predict_research, fit_predict_research_ext,
        training_allocation,
    };
}

pub mod params {
    pub use alfars_learn::gbdt::params::{
        LgbmTrainingDecl, NATIVE_LGBM_PACKAGE_VERSION, ParsedMonotoneConstraints,
        ResearchLgbmParams, is_ranking_objective, json_lgbm_params_to_string_map,
        monotone_to_json_value, native_lightgbm_parameters, parse_monotone_from_json_value,
        resolve_lgbm_monotone_constraints,
    };
}
