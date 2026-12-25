//! Unconditional pure neural training specifications and fail-closed entrypoint (`L2a`).
//!
//! Always compiled regardless of the `nn` feature flag so upper layers (`alfars-strat`,
//! `alfars-lab`, `alfars-py`) have an identical public API surface across builds. When
//! `not(feature = "nn")`, [`fit_predict_neural_window`] returns `Err(LearnError::FeatureDisabled)`
//! fail-closed with an actionable rebuild hint.

use serde::{Deserialize, Serialize};

use crate::error::LearnError;

fn invalid(detail: impl Into<String>) -> LearnError {
    LearnError::invalid(detail)
}

/// Supported pure-Rust Burn neural model architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NeuralModelKind {
    /// Asset-level MLP optionally conditioned on a causal LSTM macro-state encoder.
    #[default]
    ConditionedMlp,
    /// Strictly causal 1D convolution + causal multi-head self-attention transformer.
    CausalConvTransformer,
}

impl NeuralModelKind {
    pub fn parse(raw: &str) -> Result<Self, LearnError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "conditioned_mlp" | "mlp" => Ok(Self::ConditionedMlp),
            "causal_conv_transformer" | "conv_transformer" | "transformer" => {
                Ok(Self::CausalConvTransformer)
            }
            _ => Err(invalid(format!(
                "unknown neural model_kind {raw:?}; expected 'conditioned_mlp' or 'causal_conv_transformer'"
            ))),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ConditionedMlp => "conditioned_mlp",
            Self::CausalConvTransformer => "causal_conv_transformer",
        }
    }
}

/// Cross-sectional orthogonal subspace projection mode (`P_t = I - Q_t Q_t^T`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubspaceProjectionKind {
    /// No cross-sectional projection (`P_t = I`).
    #[default]
    None,
    /// Cross-sectional demean (`Q_t = 1 / sqrt(n_t)`).
    InterceptOnly,
    /// Caller-supplied arbitrary exposure/basis matrix `A_t`, orthonormalized via rank-revealing thin SVD.
    BasisMatrix,
}

impl SubspaceProjectionKind {
    pub fn parse(raw: &str) -> Result<Self, LearnError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            "intercept_only" | "demean" => Ok(Self::InterceptOnly),
            "basis_matrix" | "basis" => Ok(Self::BasisMatrix),
            _ => Err(invalid(format!(
                "unknown subspace projection {raw:?}; expected 'none', 'intercept_only', or 'basis_matrix'"
            ))),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::InterceptOnly => "intercept_only",
            Self::BasisMatrix => "basis_matrix",
        }
    }
}

/// Differentiable training objective for Burn neural models.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NeuralLossKind {
    /// Masked mean squared error against `train_targets`.
    #[default]
    Mse,
    /// Masked smooth Huber loss with threshold `delta > 0`.
    Huber { delta: f64 },
    /// Projected Sharpe maximization with smooth consecutive-period overlap turnover & L2 regularization.
    ProjectedSharpe {
        turnover_weight: f64,
        l2_weight: f64,
    },
    /// Net-of-cost Sharpe maximization with smooth L1 gross normalization, turnover cost, and short cost.
    NetSharpe {
        turnover_cost: f64,
        short_cost: f64,
        smooth_eps: f64,
    },
    /// Adversarial HJ-moment minimax objective with optional scale normalization.
    MomentMinimax {
        scale_norm: bool,
        hj_gamma: f64,
        eps: f64,
        l2_weight: f64,
        adv_steps: usize,
        adv_lr: f64,
        adv_hidden_dim: usize,
        adv_out_dim: usize,
    },
}

/// Training hyperparameters for a single walk-forward neural window fit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeuralTrainConfig {
    pub model_kind: NeuralModelKind,
    pub projection: SubspaceProjectionKind,
    pub loss: NeuralLossKind,
    /// Hidden layer widths for `ConditionedMlp` (must be non-empty with entries `>= 1`).
    pub hidden_dims: Vec<usize>,
    /// Optional causal LSTM hidden width for macro conditioning (`0` disables LSTM).
    pub macro_lstm_hidden: usize,
    /// Embedding dimension for `CausalConvTransformer` (`>= 2`, divisible by `n_heads`).
    pub d_model: usize,
    /// Attention head count for `CausalConvTransformer` (`>= 1`).
    pub n_heads: usize,
    /// Causal 1D convolution kernel length for `CausalConvTransformer` (`>= 1`).
    pub conv_kernel: usize,
    /// Lookback sequence length for `CausalConvTransformer` (`>= 1`).
    pub seq_len: usize,
    /// Dropout probability in `[0.0, 1.0)`.
    pub dropout: f64,
    /// Training epochs per seed (`>= 1`).
    pub epochs: usize,
    /// AdamW learning rate (`> 0.0`).
    pub lr: f64,
    /// AdamW decoupled weight decay (`>= 0.0`).
    pub weight_decay: f64,
    /// Deterministic PRNG seeds ensembled by equal-weight averaging of active predictions.
    pub seeds: Vec<u64>,
    /// Optional global L2 gradient clipping norm (`> 0.0`).
    pub grad_clip_norm: Option<f64>,
}

impl Default for NeuralTrainConfig {
    fn default() -> Self {
        Self {
            model_kind: NeuralModelKind::ConditionedMlp,
            projection: SubspaceProjectionKind::None,
            loss: NeuralLossKind::Mse,
            hidden_dims: vec![32, 16],
            macro_lstm_hidden: 0,
            d_model: 16,
            n_heads: 2,
            conv_kernel: 3,
            seq_len: 8,
            dropout: 0.0,
            epochs: 20,
            lr: 1e-3,
            weight_decay: 1e-4,
            seeds: vec![17],
            grad_clip_norm: Some(1.0),
        }
    }
}

impl NeuralTrainConfig {
    pub fn validate(&self) -> Result<(), LearnError> {
        if self.epochs == 0 {
            return Err(invalid("neural epochs must be >= 1"));
        }
        if !self.lr.is_finite() || self.lr <= 0.0 {
            return Err(invalid(format!(
                "neural lr must be finite and > 0 (got {})",
                self.lr
            )));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(invalid(format!(
                "neural weight_decay must be finite and >= 0 (got {})",
                self.weight_decay
            )));
        }
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            return Err(invalid(format!(
                "neural dropout must be finite in [0, 1) (got {})",
                self.dropout
            )));
        }
        if self.seeds.is_empty() {
            return Err(invalid("neural seeds must be non-empty"));
        }
        if let Some(clip) = self.grad_clip_norm
            && (!clip.is_finite() || clip <= 0.0)
        {
            return Err(invalid(format!(
                "neural grad_clip_norm must be finite and > 0 (got {clip})"
            )));
        }
        match self.model_kind {
            NeuralModelKind::ConditionedMlp => {
                if self.hidden_dims.is_empty() || self.hidden_dims.contains(&0) {
                    return Err(invalid(
                        "ConditionedMlp requires non-empty hidden_dims with entries >= 1",
                    ));
                }
            }
            NeuralModelKind::CausalConvTransformer => {
                if self.d_model == 0
                    || self.n_heads == 0
                    || !self.d_model.is_multiple_of(self.n_heads)
                {
                    return Err(invalid(format!(
                        "CausalConvTransformer requires d_model ({}) >= 1 divisible by n_heads ({})",
                        self.d_model, self.n_heads
                    )));
                }
                if self.conv_kernel == 0 {
                    return Err(invalid("CausalConvTransformer requires conv_kernel >= 1"));
                }
                if self.seq_len == 0 {
                    return Err(invalid("CausalConvTransformer requires seq_len >= 1"));
                }
            }
        }
        match self.loss {
            NeuralLossKind::Mse => {}
            NeuralLossKind::Huber { delta } => {
                if !delta.is_finite() || delta <= 0.0 {
                    return Err(invalid(format!(
                        "Huber delta must be finite and > 0 (got {delta})"
                    )));
                }
            }
            NeuralLossKind::ProjectedSharpe {
                turnover_weight,
                l2_weight,
            } => {
                if !turnover_weight.is_finite() || turnover_weight < 0.0 {
                    return Err(invalid(
                        "ProjectedSharpe turnover_weight must be finite and >= 0",
                    ));
                }
                if !l2_weight.is_finite() || l2_weight < 0.0 {
                    return Err(invalid("ProjectedSharpe l2_weight must be finite and >= 0"));
                }
            }
            NeuralLossKind::NetSharpe {
                turnover_cost,
                short_cost,
                smooth_eps,
            } => {
                if !turnover_cost.is_finite() || turnover_cost < 0.0 {
                    return Err(invalid("NetSharpe turnover_cost must be finite and >= 0"));
                }
                if !short_cost.is_finite() || short_cost < 0.0 {
                    return Err(invalid("NetSharpe short_cost must be finite and >= 0"));
                }
                if !smooth_eps.is_finite() || smooth_eps <= 0.0 {
                    return Err(invalid("NetSharpe smooth_eps must be finite and > 0"));
                }
            }
            NeuralLossKind::MomentMinimax {
                hj_gamma,
                eps,
                l2_weight,
                adv_steps,
                adv_lr,
                adv_hidden_dim,
                adv_out_dim,
                ..
            } => {
                if !hj_gamma.is_finite() || hj_gamma <= 0.0 {
                    return Err(invalid("MomentMinimax hj_gamma must be finite and > 0"));
                }
                if !eps.is_finite() || eps <= 0.0 {
                    return Err(invalid("MomentMinimax eps must be finite and > 0"));
                }
                if !l2_weight.is_finite() || l2_weight < 0.0 {
                    return Err(invalid("MomentMinimax l2_weight must be finite and >= 0"));
                }
                if adv_steps == 0 || adv_hidden_dim == 0 || adv_out_dim == 0 {
                    return Err(invalid(
                        "MomentMinimax adv_steps, adv_hidden_dim, and adv_out_dim must be >= 1",
                    ));
                }
                if !adv_lr.is_finite() || adv_lr <= 0.0 {
                    return Err(invalid("MomentMinimax adv_lr must be finite and > 0"));
                }
            }
        }
        Ok(())
    }
}

/// Pure borrowed panel tensors for one causal neural train/eval walk-forward window (`L2a`).
#[derive(Debug, Clone, Copy)]
pub struct NeuralPanelInput<'a> {
    /// Row-major `(n_train_dates, n_assets, n_features)`.
    pub train_features: &'a [f64],
    /// Row-major `(n_train_dates, n_assets)` next-period returns or targets.
    pub train_targets: &'a [f64],
    /// Row-major `(n_train_dates, n_assets)` active cell mask.
    pub train_active_mask: &'a [bool],
    /// Optional row-major `(n_train_dates, n_assets, basis_cols)` for `BasisMatrix` projection.
    pub train_basis: Option<&'a [f64]>,
    /// Optional row-major `(n_train_dates, macro_dim)` for `ConditionedMlp` LSTM conditioning.
    pub train_macro: Option<&'a [f64]>,
    /// Row-major `(n_eval_dates, n_assets, n_features)`.
    pub eval_features: &'a [f64],
    /// Row-major `(n_eval_dates, n_assets)` active eval cell mask.
    pub eval_active_mask: &'a [bool],
    /// Optional row-major `(n_eval_dates, n_assets, basis_cols)`.
    pub eval_basis: Option<&'a [f64]>,
    /// Optional row-major `(n_eval_dates, macro_dim)`.
    pub eval_macro: Option<&'a [f64]>,
    pub n_train_dates: usize,
    pub n_eval_dates: usize,
    pub n_assets: usize,
    pub n_features: usize,
    pub basis_cols: usize,
    pub macro_dim: usize,
}

impl NeuralPanelInput<'_> {
    pub fn validate(&self, cfg: &NeuralTrainConfig) -> Result<(), LearnError> {
        cfg.validate()?;
        if self.n_train_dates == 0
            || self.n_eval_dates == 0
            || self.n_assets == 0
            || self.n_features == 0
        {
            return Err(invalid(
                "NeuralPanelInput requires n_train_dates, n_eval_dates, n_assets, and n_features >= 1",
            ));
        }
        let tr_cells = self
            .n_train_dates
            .checked_mul(self.n_assets)
            .ok_or_else(|| invalid("train panel cells overflow"))?;
        let ev_cells = self
            .n_eval_dates
            .checked_mul(self.n_assets)
            .ok_or_else(|| invalid("eval panel cells overflow"))?;
        let tr_x_len = tr_cells
            .checked_mul(self.n_features)
            .ok_or_else(|| invalid("train_features length overflow"))?;
        let ev_x_len = ev_cells
            .checked_mul(self.n_features)
            .ok_or_else(|| invalid("eval_features length overflow"))?;
        if self.train_features.len() != tr_x_len
            || self.train_targets.len() != tr_cells
            || self.train_active_mask.len() != tr_cells
        {
            return Err(invalid("NeuralPanelInput training slice length mismatch"));
        }
        if self.eval_features.len() != ev_x_len || self.eval_active_mask.len() != ev_cells {
            return Err(invalid("NeuralPanelInput eval slice length mismatch"));
        }
        if !self.train_active_mask.iter().any(|&m| m) {
            return Err(invalid(
                "NeuralPanelInput train_active_mask contains zero active cells",
            ));
        }
        if cfg.projection == SubspaceProjectionKind::BasisMatrix {
            if self.basis_cols == 0 {
                return Err(invalid(
                    "SubspaceProjectionKind::BasisMatrix requires basis_cols >= 1",
                ));
            }
            let tr_b_len = tr_cells
                .checked_mul(self.basis_cols)
                .ok_or_else(|| invalid("train_basis length overflow"))?;
            let ev_b_len = ev_cells
                .checked_mul(self.basis_cols)
                .ok_or_else(|| invalid("eval_basis length overflow"))?;
            match (self.train_basis, self.eval_basis) {
                (Some(tb), Some(eb)) if tb.len() == tr_b_len && eb.len() == ev_b_len => {}
                _ => {
                    return Err(invalid(
                        "SubspaceProjectionKind::BasisMatrix requires matching train_basis and eval_basis slices",
                    ));
                }
            }
        }
        if cfg.macro_lstm_hidden > 0 {
            if cfg.model_kind != NeuralModelKind::ConditionedMlp {
                return Err(invalid(
                    "macro_lstm_hidden > 0 is only supported for ConditionedMlp",
                ));
            }
            if self.macro_dim == 0 {
                return Err(invalid("macro_lstm_hidden > 0 requires macro_dim >= 1"));
            }
            let tr_m_len = self
                .n_train_dates
                .checked_mul(self.macro_dim)
                .ok_or_else(|| invalid("train_macro length overflow"))?;
            let ev_m_len = self
                .n_eval_dates
                .checked_mul(self.macro_dim)
                .ok_or_else(|| invalid("eval_macro length overflow"))?;
            match (self.train_macro, self.eval_macro) {
                (Some(tm), Some(em)) if tm.len() == tr_m_len && em.len() == ev_m_len => {}
                _ => {
                    return Err(invalid(
                        "macro_lstm_hidden > 0 requires matching train_macro and eval_macro slices",
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Fitted neural walk-forward window outputs.
#[derive(Debug, Clone)]
pub struct NeuralWindowFit {
    /// Row-major `(n_eval_dates, n_assets)` predictions (`NaN` where `!eval_active_mask`).
    pub predictions: Vec<f64>,
    /// Final training loss achieved for each ensemble seed.
    pub seed_final_losses: Vec<f64>,
    /// Deterministic PRNG seeds used during ensembling.
    pub seeds_used: Vec<u64>,
}

/// Fit and predict one causal walk-forward neural window using Burn `0.22.1` (`burn-flex` autodiff).
///
/// Fails closed with [`LearnError::FeatureDisabled`] when compiled without `--features nn`.
pub fn fit_predict_neural_window(
    cfg: &NeuralTrainConfig,
    input: &NeuralPanelInput<'_>,
) -> Result<NeuralWindowFit, LearnError> {
    #[cfg(feature = "nn")]
    {
        crate::nn::trainer::fit_predict_neural_window_burn(cfg, input)
    }
    #[cfg(not(feature = "nn"))]
    {
        let _ = (cfg, input);
        Err(LearnError::feature_disabled(
            "nn",
            "rebuild with `--features alfars-learn/nn` (or `--features alfars-strat/nn`) to enable pure-Rust Burn neural models",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neural_spec_parsers_and_validation() {
        assert_eq!(
            NeuralModelKind::parse("conditioned_mlp").unwrap(),
            NeuralModelKind::ConditionedMlp
        );
        assert_eq!(
            NeuralModelKind::parse("causal_conv_transformer").unwrap(),
            NeuralModelKind::CausalConvTransformer
        );
        assert!(NeuralModelKind::parse("unknown").is_err());

        assert_eq!(
            SubspaceProjectionKind::parse("none").unwrap(),
            SubspaceProjectionKind::None
        );
        assert_eq!(
            SubspaceProjectionKind::parse("intercept_only").unwrap(),
            SubspaceProjectionKind::InterceptOnly
        );
        assert_eq!(
            SubspaceProjectionKind::parse("basis_matrix").unwrap(),
            SubspaceProjectionKind::BasisMatrix
        );
        assert!(SubspaceProjectionKind::parse("unknown").is_err());

        let cfg = NeuralTrainConfig::default();
        cfg.validate().unwrap();
        let mut bad = cfg;
        bad.epochs = 0;
        assert!(bad.validate().is_err());
    }

    #[cfg(not(feature = "nn"))]
    #[test]
    fn fit_predict_neural_window_fails_closed_when_nn_disabled() {
        let cfg = NeuralTrainConfig::default();
        let x = [0.1, 0.2, 0.3, 0.4];
        let y = [0.01, -0.02];
        let mask = [true, true];
        let input = NeuralPanelInput {
            train_features: &x,
            train_targets: &y,
            train_active_mask: &mask,
            train_basis: None,
            train_macro: None,
            eval_features: &x,
            eval_active_mask: &mask,
            eval_basis: None,
            eval_macro: None,
            n_train_dates: 1,
            n_eval_dates: 1,
            n_assets: 2,
            n_features: 2,
            basis_cols: 0,
            macro_dim: 0,
        };
        let err = fit_predict_neural_window(&cfg, &input).unwrap_err();
        assert!(matches!(
            err,
            LearnError::FeatureDisabled { feature: "nn", .. }
        ));
    }
}
