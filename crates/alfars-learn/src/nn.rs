//! Pure-Rust Burn `0.22.1` (`burn-flex` + SIMD + Rayon) neural layers, differentiable
//! financial-math-agnostic losses, architectures, and deterministic multi-seed trainer (`L2a`).

pub mod layers;
pub mod losses;
pub mod models;
pub mod panel;
pub mod trainer;

pub use layers::SubspaceProjectionLayer;
pub use losses::{
    huber_loss_masked, moment_minimax_adv_loss, moment_minimax_loss, mse_loss_masked,
    net_sharpe_turnover_loss, projected_sharpe_turnover_loss,
};
pub use models::{CausalConvTransformerNet, ConditionedMlpNet, MomentAdversaryNet};
pub use panel::PackedActiveTensor;
pub use trainer::fit_predict_neural_window_burn;
