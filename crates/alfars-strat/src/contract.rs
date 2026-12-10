use crate::error::StratError;
use crate::method::SynthesisMethod;
use crate::synthesis;
use alfars_contracts::alpha::signal::{SignalMapping, SignalValues};
use alfars_contracts::domain_ids::strat_risk::SamplingSemantics;
use alfars_core::time::Timestamp;
use serde::{Deserialize, Serialize};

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
        max_bytes: usize,
    ) -> Result<SignalValues, StratError> {
        synthesis::preview(method, panels, max_bytes)
    }

    /// Extended stateless preview with standardized methods, weights, PIT mask, and missing policy.
    pub fn preview_ext(
        method: synthesis::PreviewMethod,
        panels: &[&alfars_data::PanelWire],
        weights: Option<&[f64]>,
        mask: Option<&[bool]>,
        missing_policy: synthesis::MissingPolicy,
        max_bytes: usize,
    ) -> Result<SignalValues, StratError> {
        synthesis::preview_ext(method, panels, weights, mask, missing_policy, max_bytes)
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
            frozen_at: Timestamp::from_micros(0),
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
}
