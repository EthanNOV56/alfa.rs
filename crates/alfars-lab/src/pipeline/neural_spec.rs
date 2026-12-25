//! Declarative `NeuralSpec` DTO and 3-ecological-slot `PipelineSpec` role validator
//! (`Feature` / `AlphaScore` / `DirectWeights`).

use std::collections::BTreeSet;

use alfars_learn::nn_spec::{
    NeuralLossKind, NeuralModelKind, NeuralTrainConfig, SubspaceProjectionKind,
};
use alfars_learn::{FitMode, RefitCadence};
use alfars_strat::FeatureTransformKind;
use alfars_strat::roles::ModelOutputRole;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::spec::{PipelineSpec, canonical_sha256_prefix16};
use crate::error::LabError;
use crate::modeling::ResearchNeuralOptions;

fn invalid_arg(detail: impl Into<String>) -> LabError {
    LabError::Strat(alfars_strat::StratError::InvalidRequest {
        detail: detail.into(),
    })
}

/// Parse an optional declarative `refit_cadence` string (`"calendar_year"` or
/// `"trading_days:<N>"` / `"<N>"`) into [`RefitCadence`].
pub fn parse_refit_cadence(raw: Option<&str>) -> Result<Option<RefitCadence>, LabError> {
    let Some(text) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let lower = text.to_ascii_lowercase();
    if matches!(lower.as_str(), "calendar_year" | "annual" | "yearly") {
        return Ok(Some(RefitCadence::CalendarYear));
    }
    let digits = lower
        .strip_prefix("trading_days:")
        .or_else(|| lower.strip_prefix("trading_days="))
        .unwrap_or(lower.as_str());
    let n = digits.parse::<usize>().map_err(|_| {
        invalid_arg(format!(
            "invalid refit_cadence {raw:?}; expected 'calendar_year' or 'trading_days:<N>'"
        ))
    })?;
    if n == 0 {
        return Err(invalid_arg("refit_cadence trading_days must be >= 1"));
    }
    Ok(Some(RefitCadence::TradingDays(n)))
}

/// Declarative specification for `lab.strat.research_neural(...)` inside `Pipeline`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeuralSpec {
    pub model_kind: String,
    pub projection: String,
    #[serde(default)]
    pub basis_exprs: Vec<String>,
    #[serde(default)]
    pub macro_exprs: Vec<String>,
    pub loss: NeuralLossKind,
    pub hidden_dims: Vec<usize>,
    pub macro_lstm_hidden: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub conv_kernel: usize,
    pub seq_len: usize,
    pub dropout: f64,
    pub epochs: usize,
    pub lr: f64,
    pub weight_decay: f64,
    pub seeds: Vec<u64>,
    pub grad_clip_norm: Option<f64>,
    pub label: Option<String>,
    pub mask: Option<String>,
    pub cadence_days: i64,
    #[serde(default)]
    pub refit_cadence: Option<String>,
    pub fit_mode: String,
    pub rolling_window_days: Option<i64>,
    pub purge_gap: Option<i64>,
    pub feature_transform: String,
    pub post_zscore: bool,
    pub features: Option<Vec<String>>,
    #[serde(default)]
    pub role: ModelOutputRole,
}

impl Default for NeuralSpec {
    fn default() -> Self {
        let def = NeuralTrainConfig::default();
        Self {
            model_kind: def.model_kind.as_str().to_string(),
            projection: def.projection.as_str().to_string(),
            basis_exprs: Vec::new(),
            macro_exprs: Vec::new(),
            loss: def.loss,
            hidden_dims: def.hidden_dims,
            macro_lstm_hidden: def.macro_lstm_hidden,
            d_model: def.d_model,
            n_heads: def.n_heads,
            conv_kernel: def.conv_kernel,
            seq_len: def.seq_len,
            dropout: def.dropout,
            epochs: def.epochs,
            lr: def.lr,
            weight_decay: def.weight_decay,
            seeds: def.seeds,
            grad_clip_norm: def.grad_clip_norm,
            label: None,
            mask: None,
            cadence_days: 20,
            refit_cadence: None,
            fit_mode: "expanding".to_string(),
            rolling_window_days: None,
            purge_gap: None,
            feature_transform: "cs_rank".to_string(),
            post_zscore: false,
            features: None,
            role: ModelOutputRole::AlphaScore,
        }
    }
}

impl NeuralSpec {
    pub fn to_json_value(&self) -> Value {
        json!({
            "kind": "neural",
            "model_kind": self.model_kind,
            "projection": self.projection,
            "basis_exprs": self.basis_exprs,
            "macro_exprs": self.macro_exprs,
            "loss": self.loss,
            "hidden_dims": self.hidden_dims,
            "macro_lstm_hidden": self.macro_lstm_hidden,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "conv_kernel": self.conv_kernel,
            "seq_len": self.seq_len,
            "dropout": self.dropout,
            "epochs": self.epochs,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "seeds": self.seeds,
            "grad_clip_norm": self.grad_clip_norm,
            "label": self.label,
            "mask": self.mask,
            "cadence_days": self.cadence_days,
            "refit_cadence": self.refit_cadence,
            "fit_mode": self.fit_mode,
            "rolling_window_days": self.rolling_window_days,
            "purge_gap": self.purge_gap,
            "feature_transform": self.feature_transform,
            "post_zscore": self.post_zscore,
            "features": self.features,
            "role": self.role.as_str(),
        })
    }

    pub fn fingerprint(&self) -> String {
        canonical_sha256_prefix16(&self.to_json_value())
    }

    /// Resolve this declarative `NeuralSpec` into validated [`ResearchNeuralOptions`] and `cadence_days`.
    pub fn to_research_options(
        &self,
        eff_mask: Option<String>,
        eff_threads: Option<usize>,
        feature_names: Vec<String>,
    ) -> Result<(usize, ResearchNeuralOptions), LabError> {
        let model_kind = NeuralModelKind::parse(&self.model_kind).map_err(LabError::from)?;
        let projection = SubspaceProjectionKind::parse(&self.projection).map_err(LabError::from)?;
        let fit_mode = FitMode::parse(&self.fit_mode).map_err(LabError::from)?;
        let feature_transform = FeatureTransformKind::parse(&self.feature_transform)
            .map_err(|e| invalid_arg(format!("{e}")))?;
        let cadence = usize::try_from(self.cadence_days).map_err(|_| {
            invalid_arg(format!(
                "NeuralSpec.cadence_days must be positive (got {})",
                self.cadence_days
            ))
        })?;
        if cadence == 0 {
            return Err(invalid_arg("NeuralSpec.cadence_days must be >= 1"));
        }
        let refit_cadence = parse_refit_cadence(self.refit_cadence.as_deref())?;
        let rolling_window_days = match self.rolling_window_days {
            Some(v) => Some(usize::try_from(v).map_err(|_| {
                invalid_arg(format!(
                    "NeuralSpec.rolling_window_days must be >= 1 (got {v})"
                ))
            })?),
            None => None,
        };
        let purge_gap = match self.purge_gap {
            Some(v) => Some(usize::try_from(v).map_err(|_| {
                invalid_arg(format!("NeuralSpec.purge_gap must be >= 0 (got {v})"))
            })?),
            None => None,
        };
        let opts = ResearchNeuralOptions {
            model_kind,
            projection,
            basis_exprs: self.basis_exprs.clone(),
            macro_exprs: self.macro_exprs.clone(),
            loss: self.loss.clone(),
            hidden_dims: self.hidden_dims.clone(),
            macro_lstm_hidden: self.macro_lstm_hidden,
            d_model: self.d_model,
            n_heads: self.n_heads,
            conv_kernel: self.conv_kernel,
            seq_len: self.seq_len,
            dropout: self.dropout,
            epochs: self.epochs,
            lr: self.lr,
            weight_decay: self.weight_decay,
            seeds: self.seeds.clone(),
            grad_clip_norm: self.grad_clip_norm,
            label: self.label.clone(),
            mask_expr: self.mask.clone().filter(|s| !s.is_empty()).or(eff_mask),
            fit_mode,
            rolling_window_days,
            refit_cadence,
            purge_gap,
            feature_transform,
            post_zscore: self.post_zscore,
            max_threads: eff_threads,
            feature_names: Some(feature_names),
        };
        let _ = opts.to_train_config()?;
        Ok((cadence, opts))
    }
}

/// Validated 3-ecological-slot execution plan for a [`PipelineSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipelineEcologicalPlan {
    pub has_learned_features: bool,
    pub is_direct_weights: bool,
}

/// Enforce the 3-ecological-slot contract (`Feature` / `AlphaScore` / `DirectWeights`)
/// fail-closed before executing a [`PipelineSpec`].
pub fn validate_pipeline_ecological_roles(
    spec: &PipelineSpec,
    has_runtime_optimizer: bool,
) -> Result<PipelineEcologicalPlan, LabError> {
    let mut base_factor_names: BTreeSet<&str> =
        spec.factors.iter().map(|(k, _)| k.as_str()).collect();
    let mut has_learned_features = false;

    if let Some(ref learned) = spec.learned_features {
        for (name, m_spec) in learned {
            let trimmed = name.trim();
            if trimmed.is_empty() {
                return Err(invalid_arg(
                    "Pipeline.learned_features entry name must be non-empty",
                ));
            }
            if !base_factor_names.insert(trimmed) {
                return Err(invalid_arg(format!(
                    "Pipeline.learned_features name {name:?} duplicates an existing factor or learned feature"
                )));
            }
            if m_spec.role() != ModelOutputRole::Feature {
                return Err(invalid_arg(format!(
                    "Pipeline.learned_features[{name:?}] must have role='feature' (got '{}')",
                    m_spec.role().as_str()
                )));
            }
            has_learned_features = true;
        }
    }

    let mut n_alpha = 0usize;
    let mut n_direct = 0usize;
    if let Some(ref models) = spec.models {
        for (name, m_spec) in models {
            match m_spec.role() {
                ModelOutputRole::Feature => {
                    return Err(invalid_arg(format!(
                        "Pipeline.models[{name:?}] has role='feature'; declare learned features in Pipeline.learned_features instead"
                    )));
                }
                ModelOutputRole::AlphaScore => n_alpha += 1,
                ModelOutputRole::DirectWeights => n_direct += 1,
            }
        }
    }

    if n_alpha > 0 && n_direct > 0 {
        return Err(invalid_arg(
            "Pipeline.models cannot mix role='alpha_score' and role='direct_weights' models in the same pipeline",
        ));
    }

    if let Some(ref guard) = spec.direct_weights_guardrail {
        guard.validate().map_err(LabError::Strat)?;
    }

    let is_direct_weights = n_direct > 0;
    if is_direct_weights {
        if has_runtime_optimizer || spec.optimizer_json.is_some() {
            return Err(invalid_arg(
                "Pipeline with role='direct_weights' model(s) bypasses BookSpec QP optimization and cannot be combined with optimizer",
            ));
        }
        if n_direct > 1 && spec.blend.is_none() {
            return Err(invalid_arg(
                "Pipeline with multiple role='direct_weights' models requires an explicit BlendSpec",
            ));
        }
    }

    Ok(PipelineEcologicalPlan {
        has_learned_features,
        is_direct_weights,
    })
}
