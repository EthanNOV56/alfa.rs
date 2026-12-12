//! Core declarative research modeling plane (`ADR-020` Stage 1a-ii).
//!
//! Houses zero-legacy walk-forward preview, regularized linear synthesis,
//! online expert stacking, and declarative LightGBM modeling engines consumed
//! by `pipeline_runner` and `alfars-py`, cleanly separated from legacy W2
//! catalog/library/replay orchestration under `legacy::strat_legacy`.

pub mod label;
pub mod lgbm;
pub mod linear;
pub mod online;
pub mod preview;

pub use label::{LabelMissingKind, LabelPanelEvidence, LabelPanelWire};
pub use lgbm::{
    ResearchLgbmOptions, StratLgbmResearch, StratResearchWindow, research_lgbm,
    research_lgbm_live_row, research_lgbm_with_options,
};
pub use linear::{
    ResearchLinearOptions, StratLinearResearch, StratLinearWindow, research_linear,
    research_linear_live_row,
};
pub use online::{
    OnlineExpertResearchOptions, OnlineExpertResearchResult, research_online,
    research_online_live_row,
};
pub use preview::{StratPreview, preview_strat_ext};
