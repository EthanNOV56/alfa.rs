use crate::error::StratError;
use crate::method::SynthesisMethod;
use crate::model::{ModelFitInput, ModelPredictInput, ModelRegistry, ModelVersion};
use crate::signal::SignalValues;
use crate::stream::{FitAccumulator, StreamCombiner};
use crate::synthesis;
use crate::version::{SynthesisParamVersion, SynthesisParamVersionId};
use crate::weight::{WeightAdjustmentRecord, WeightVersion};
use alfars_core::temporal::{DateRange, Timestamp};
use alfars_data::ColumnSlice;
use alfars_expr::FactorValue;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MappingShape {
    Linear {
        slope: f64,
        intercept: f64,
    },
    QuantileBuckets {
        breaks: Vec<f64>,
        positions: Vec<f64>,
    },
    SignAndSize {
        long: f64,
        short: f64,
    },
    /// Cross-sectional fractional rank in [0,1] per date (ties broken by
    /// stable asset order).
    Rank,
    /// Cross-sectional z-score (mean/std) per date; zero std -> 0.
    ZScore,
    /// Box-Cox power transform on positive domain: (v^λ − 1)/λ, λ=0 -> ln(v);
    /// non-positive input -> 0.
    BoxCox {
        lambda: f64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SignConvention {
    AsIs,
    FlipFitted,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignalMapping {
    pub shape: MappingShape,
    pub clip: Option<(f64, f64)>,
    pub sign: SignConvention,
}

impl SignalMapping {
    pub fn new(shape: MappingShape, clip: Option<(f64, f64)>, sign: SignConvention) -> Self {
        Self { shape, clip, sign }
    }
}

pub use alfars_core::contracts::strat_risk_ids::SamplingSemantics;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MissingAction {
    Carry,
    Flat,
    Error,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MissingHandling {
    pub on_not_tradable: MissingAction,
    pub on_missing: MissingAction,
    pub on_zero: MissingAction,
}

impl MissingHandling {
    pub fn new(
        on_not_tradable: MissingAction,
        on_missing: MissingAction,
        on_zero: MissingAction,
    ) -> Self {
        Self {
            on_not_tradable,
            on_missing,
            on_zero,
        }
    }
}

pub use alfars_core::contracts::strat_risk_ids::StratId;

#[derive(Serialize)]
struct FingerprintView<'a> {
    name: &'a str,
    version: u32,
    synthesis: &'a SynthesisMethod,
    mapping: &'a SignalMapping,
    sampling: &'a SamplingSemantics,
    missing: &'a MissingHandling,
}

/// Pure-function declaration carrier; frozen at registration (B45).
#[derive(Debug, Clone, PartialEq)]
pub struct StratContract {
    name: String,
    version: u32,
    synthesis: SynthesisMethod,
    mapping: SignalMapping,
    sampling: SamplingSemantics,
    missing: MissingHandling,
    frozen_at: Timestamp,
}

impl StratContract {
    /// Stateless research route; no fitted version or production owner is created.
    pub fn preview(
        method: &crate::BuiltinMethod,
        panels: &[&alfars_data::PanelWire],
        ledger: &mut alfars_core::resource::AllocationLedger,
    ) -> Result<SignalValues, StratError> {
        synthesis::preview(method, panels, ledger)
    }

    /// Extended stateless preview with standardized methods, weights, PIT mask, and missing policy.
    pub fn preview_ext(
        method: synthesis::PreviewMethod,
        panels: &[&alfars_data::PanelWire],
        weights: Option<&[f64]>,
        mask: Option<&[bool]>,
        missing_policy: synthesis::MissingPolicy,
        ledger: &mut alfars_core::resource::AllocationLedger,
    ) -> Result<SignalValues, StratError> {
        synthesis::preview_ext(method, panels, weights, mask, missing_policy, ledger)
    }

    pub fn new(
        synthesis: SynthesisMethod,
        mapping: SignalMapping,
        sampling: SamplingSemantics,
        missing: MissingHandling,
        name: &str,
    ) -> Self {
        Self {
            name: name.to_string(),
            version: 0,
            synthesis,
            mapping,
            sampling,
            missing,
            // cr-047: contract-freeze timestamp awaits wiring injection (formal channel follows the global-seam CR; transfer registered)
            frozen_at: Timestamp::from_u64(0),
        }
    }

    pub fn fingerprint(&self) -> String {
        serde_json::to_string(&FingerprintView {
            name: &self.name,
            version: self.version,
            synthesis: &self.synthesis,
            mapping: &self.mapping,
            sampling: &self.sampling,
            missing: &self.missing,
        })
        .expect("fingerprint serialization")
    }

    pub fn mapping(&self) -> &SignalMapping {
        &self.mapping
    }

    pub fn sampling(&self) -> &SamplingSemantics {
        &self.sampling
    }

    pub fn missing(&self) -> &MissingHandling {
        &self.missing
    }

    pub fn synthesis(&self) -> &SynthesisMethod {
        &self.synthesis
    }

    pub fn resolve_missing(&self, signal: SignalValues) -> Result<SignalValues, StratError> {
        synthesis::resolve_missing(&self.missing, signal)
    }

    pub fn fit(
        &self,
        registry: &mut ModelRegistry,
        factors: &[FactorValue],
        forward_returns: &ColumnSlice,
        record: &WeightAdjustmentRecord,
    ) -> Result<SynthesisParamVersion, StratError> {
        match &self.synthesis {
            SynthesisMethod::Builtin(_) => {
                let (weights, payload) =
                    synthesis::fit_synthesis(&self.synthesis, factors, forward_returns)?;
                let id = SynthesisParamVersionId::new(format!(
                    "{}#{:?}",
                    self.fingerprint(),
                    forward_returns.window.start
                ));
                let version = WeightVersion::new(id, weights, record.clone());
                let version = match payload {
                    Some(p) => version.with_payload(p),
                    None => version,
                };
                Ok(SynthesisParamVersion::BuiltinWeight(version))
            }
            SynthesisMethod::Model(model_id) => {
                let contract = registry.resolve(model_id)?;
                let input = ModelFitInput {
                    features: panel_from_factors(factors)?,
                    forward_returns: forward_returns.clone(),
                };
                let snapshot = contract.fit(&input)?;
                let version = ModelVersion::new(model_id.clone(), snapshot, record.clone());
                registry.push_version(version.clone());
                Ok(SynthesisParamVersion::ModelVersion(version))
            }
        }
    }

    pub fn combine(
        &self,
        registry: &ModelRegistry,
        factors: &[FactorValue],
        params: &SynthesisParamVersion,
    ) -> Result<SignalValues, StratError> {
        match &self.synthesis {
            SynthesisMethod::Builtin(_) => {
                synthesis::combine_factors(params, factors, &self.synthesis)
            }
            SynthesisMethod::Model(model_id) => {
                let version = match params {
                    SynthesisParamVersion::ModelVersion(v) => v.clone(),
                    _ => {
                        return Err(StratError::ContractViolation {
                            detail: "model params required for model track".into(),
                        });
                    }
                };
                if version.model != *model_id {
                    return Err(StratError::ContractViolation {
                        detail: "model version does not match contract model".into(),
                    });
                }
                let contract = registry.resolve(model_id)?;
                let input = ModelPredictInput {
                    features: panel_from_factors(factors)?,
                    window: window_from_factors(factors)?,
                };
                contract.predict(&input, &version)
            }
        }
    }

    pub fn stream(
        &self,
        registry: &ModelRegistry,
        params: &SynthesisParamVersion,
    ) -> Box<dyn FitAccumulator> {
        // cr-042 N-2 / cr-044: model track carries the registry into the
        // streaming accumulator (raw pointer with documented lifetime
        // contract in stream.rs); builtin streaming is registry-independent.
        let model_registry = if matches!(self.synthesis, SynthesisMethod::Model(_)) {
            Some(registry as *const ModelRegistry)
        } else {
            None
        };
        Box::new(StreamCombiner::new(
            params.clone(),
            self.synthesis.clone(),
            model_registry,
        ))
    }
}

/// Derive a DateRange from the factor dates (model-track predict window).
pub fn window_from_factors(factors: &[FactorValue]) -> Result<DateRange, StratError> {
    let dates = factors[0].dates();
    let start = dates.first().ok_or_else(|| StratError::FitInput {
        detail: "no dates for window derivation".into(),
    })?;
    let end = dates.last().ok_or_else(|| StratError::FitInput {
        detail: "no dates for window derivation".into(),
    })?;
    let start = alfars_core::temporal::Date::from_days(start.0 as u32);
    let end = alfars_core::temporal::Date::from_days(end.0 as u32);
    DateRange::new(start, end).ok_or_else(|| StratError::FitInput {
        detail: "invalid window from factor rows".into(),
    })
}

/// Build a domain-neutral PanelCore from ordered factor values.
///
/// Channel meaning is owned by ModelInputSchema, not by data canonical
/// fields. This avoids inventing data fields or provenance for derived
/// factor features.
pub fn panel_from_factors(factors: &[FactorValue]) -> Result<alfars_data::PanelCore, StratError> {
    let shape = synthesis::validate_factors(factors)?;
    let cells = shape
        .rows
        .checked_mul(shape.assets)
        .and_then(|n| n.checked_mul(factors.len()))
        .ok_or_else(|| StratError::FitInput {
            detail: "factor feature panel shape overflow".into(),
        })?;
    let mut values = Vec::with_capacity(cells);
    let mut missing = Vec::with_capacity(cells);
    for factor in factors {
        for idx in 0..shape.rows * shape.assets {
            match factor.missing()[idx].clone() {
                None => {
                    values.push(factor.values()[idx]);
                    missing.push(None);
                }
                Some(reason) => {
                    values.push(f64::NAN);
                    missing.push(Some(reason));
                }
            }
        }
    }
    alfars_data::PanelCore::try_new(
        factors.len(),
        factors[0].dates().to_vec(),
        factors[0].instruments().to_vec(),
        values,
        missing,
    )
    .map_err(|error| StratError::FitInput {
        detail: format!("invalid factor feature panel: {error:?}"),
    })
}
