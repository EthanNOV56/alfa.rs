//! Clean core `FactorResearchProfile`, `ChronologicalFold`, and `FactorDateRange`
//! declarations promoted out of legacy `factor_warehouse`/`task_graph` (ADR-023 Seam B4).
//!
//! Preserves bit-for-bit identical serde JSON layout (`#[serde(deny_unknown_fields)]`)
//! and canonical SHA-256 fingerprint tag `b"alfars.factor-research-profile\0"`.

use alfars_core::time::{DateRange, TradingDate};
use alfars_warehouse::FalseDiscoveryRateMethod;

use crate::Sha256Hasher;
use crate::error::LabError;

fn profile_error(detail: impl Into<String>) -> LabError {
    LabError::Internal(format!("factor warehouse config: {}", detail.into()))
}

/// Inclusive trading-date span used inside [`ChronologicalFold`].
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorDateRange {
    pub start: TradingDate,
    pub end: TradingDate,
}

/// Chronological train/validation fold pair inside [`FactorResearchProfile`].
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChronologicalFold {
    pub train: FactorDateRange,
    pub validation: FactorDateRange,
}

/// Frozen research-family policy, walk-forward fold schedule, and capacity profile
/// governing factor evaluation and distributed mining waves.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorResearchProfile {
    pub family_alias: String,
    pub family_description: String,
    pub market: String,
    pub universe: String,
    pub fdr_method: FalseDiscoveryRateMethod,
    pub fdr_alpha: f64,
    pub minimum_effect: f64,
    pub desired_power: f64,
    pub actor: String,
    pub window: DateRange,
    pub folds: Vec<ChronologicalFold>,
    pub final_holdout: DateRange,
    pub bins: usize,
    pub booksize: f64,
    pub capacity_booksize: f64,
    pub participation_cap: f64,
    pub max_task_allocation_bytes: u64,
    pub deterministic_fingerprint: String,
}

impl FactorResearchProfile {
    pub(crate) fn computed_fingerprint(&self) -> Result<String, LabError> {
        let mut unsigned = self.clone();
        unsigned.deterministic_fingerprint.clear();
        let bytes = serde_json::to_vec(&unsigned)
            .map_err(|error| profile_error(format!("profile encode failed: {error}")))?;
        let mut digest = Sha256Hasher::new();
        digest.update(b"alfars.factor-research-profile\0");
        digest.update((bytes.len() as u64).to_be_bytes());
        digest.update(bytes);
        Ok(digest.finalize_hex())
    }

    /// Validates all numeric bounds, required labels, fold non-emptiness, and
    /// canonical SHA-256 `deterministic_fingerprint` integrity fail-closed.
    pub fn validate(&self) -> Result<(), LabError> {
        if self.family_alias.trim().is_empty()
            || self.family_description.trim().is_empty()
            || self.market != "CN"
            || self.universe.trim().is_empty()
            || self.actor.trim().is_empty()
            || !(self.fdr_alpha.is_finite() && 0.0 < self.fdr_alpha && self.fdr_alpha < 1.0)
            || !(self.minimum_effect.is_finite() && self.minimum_effect > 0.0)
            || !(self.desired_power.is_finite()
                && 0.5 < self.desired_power
                && self.desired_power < 1.0)
            || self.folds.is_empty()
            || self.bins < 2
            || !self.booksize.is_finite()
            || self.booksize <= 0.0
            || !self.capacity_booksize.is_finite()
            || self.capacity_booksize <= 0.0
            || !self.participation_cap.is_finite()
            || self.participation_cap <= 0.0
            || self.max_task_allocation_bytes == 0
            || self.deterministic_fingerprint != self.computed_fingerprint()?
        {
            return Err(profile_error("invalid research profile declaration"));
        }
        Ok(())
    }
}
