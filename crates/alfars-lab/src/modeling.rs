//! Core declarative research modeling, ML bundle exchange, and portfolio
//! optimization orchestration plane (`ADR-020`).

pub mod label;
pub mod lgbm;
pub mod linear;
pub mod ml_bundle;
pub mod neural;
pub mod online;
pub mod preview;
pub mod research_opt;

pub use label::{LabelMissingKind, LabelPanelEvidence, LabelPanelWire};
pub use lgbm::{
    ResearchLgbmOptions, StratLgbmResearch, StratResearchWindow, research_lgbm,
    research_lgbm_live_row, research_lgbm_with_options,
};
pub use linear::{
    ResearchLinearOptions, StratLinearResearch, StratLinearWindow, research_linear,
    research_linear_live_row,
};
pub use neural::{ResearchNeuralOptions, StratNeuralResearch, StratNeuralWindow, research_neural};
pub use online::{
    OnlineExpertResearchOptions, OnlineExpertResearchResult, research_online,
    research_online_live_row,
};
pub use preview::{StratPreview, preview_strat_ext};
