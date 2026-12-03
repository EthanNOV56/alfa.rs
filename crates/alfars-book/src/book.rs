//! Book: metadata-only product handle.
//! Like Strat/Expr, Book carries metadata (axes/source/fingerprint/artifact
//! reference), NOT the numeric weight matrix — weights live in the persisted
//! artifact referenced by `weights_artifact`.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use alfars_core::ids::InstrumentId;
use alfars_core::temporal::{Timestamp, TradingDate};

use super::constraints::ConstraintSource;
use super::error::FeasibilityError;
use super::relax::RelaxEvent;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BookId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BookSource {
    Optimized,
    SignalDirect,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolveStatus {
    Converged,
    MaxIterations,
    Infeasible,
    Degenerate,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConstraintViolation {
    pub constraint: ConstraintSource,
    pub amount: f64,
    pub threshold: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NumericalQualityMarkers {
    pub condition_number: Option<f64>,
    pub solve_status: SolveStatus,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub constraint_violations: Vec<ConstraintViolation>,
}

/// Metadata-only book: no numeric weight matrix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Book {
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    rebalance_dates: Vec<TradingDate>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    assets: Vec<InstrumentId>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    quality_markers: Vec<NumericalQualityMarkers>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    relax_events: Vec<RelaxEvent>,
    source: BookSource,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    weights_artifact: String,
    #[serde(default)]
    neutral_rebalance_at: Option<Timestamp>,
    #[serde(
        default,
        deserialize_with = "alfars_core::resource::deserialize_option_string"
    )]
    neutral_signal_fingerprint: Option<String>,
}

#[derive(Serialize)]
struct FingerprintMeta<'a> {
    rebalance_dates: Vec<u64>,
    assets: Vec<u64>,
    markers: &'a [NumericalQualityMarkers],
    relax_events: &'a [RelaxEvent],
    source: BookSource,
    signal_version: &'a str,
}

impl Book {
    fn verified_fingerprint(
        rebalance_at: Timestamp,
        assets: &[InstrumentId],
        quality_markers: &[NumericalQualityMarkers],
        weight_artifact: &str,
        signal_fingerprint: &str,
    ) -> Result<String, FeasibilityError> {
        let preimage = serde_json::to_vec(&(
            "alfars.opt-book.v1",
            rebalance_at.micros(),
            assets.iter().map(InstrumentId::as_u64).collect::<Vec<_>>(),
            quality_markers,
            weight_artifact,
            signal_fingerprint,
        ))
        .map_err(|error| FeasibilityError::Declaration {
            reason: format!("verified Book identity encoding failed: {error}"),
        })?;
        let mut hash = Sha256::new();
        hash.update(b"alfars.opt-book\0");
        hash.update((preimage.len() as u64).to_be_bytes());
        hash.update(preimage);
        Ok(format!("{:x}", hash.finalize()))
    }

    /// Neutral-path construction binds the immutable weight content before
    /// Book identity exists; it cannot use the legacy post-hoc setter.
    pub fn verified_metadata(
        rebalance_at: Timestamp,
        assets: Vec<InstrumentId>,
        markers: NumericalQualityMarkers,
        weight_artifact: &super::WeightArtifactId,
        signal_fingerprint: &str,
    ) -> Result<Self, FeasibilityError> {
        if signal_fingerprint.trim().is_empty() {
            return Err(FeasibilityError::Declaration {
                reason: "verified Book requires the exact signal fingerprint".into(),
            });
        }
        let rebalance_dates = vec![
            alfars_core::temporal::shanghai_trading_date(rebalance_at).map_err(|error| {
                FeasibilityError::Declaration {
                    reason: format!("neutral Book rebalance date is invalid: {error}"),
                }
            })?,
        ];
        let quality_markers = vec![markers];
        let fingerprint = Self::verified_fingerprint(
            rebalance_at,
            &assets,
            &quality_markers,
            weight_artifact.as_str(),
            signal_fingerprint,
        )?;
        Ok(Self {
            rebalance_dates,
            assets,
            quality_markers,
            relax_events: Vec::new(),
            source: BookSource::Optimized,
            fingerprint,
            weights_artifact: weight_artifact.as_str().to_string(),
            neutral_rebalance_at: Some(rebalance_at),
            neutral_signal_fingerprint: Some(signal_fingerprint.to_string()),
        })
    }

    pub fn validate_verified_metadata(&self) -> Result<(), FeasibilityError> {
        let rebalance_at =
            self.neutral_rebalance_at
                .ok_or_else(|| FeasibilityError::Declaration {
                    reason: "neutral Book omits its exact rebalance instant".into(),
                })?;
        let signal_fingerprint = self.neutral_signal_fingerprint.as_deref().ok_or_else(|| {
            FeasibilityError::Declaration {
                reason: "neutral Book omits its signal fingerprint".into(),
            }
        })?;
        if self.source != BookSource::Optimized
            || !self.relax_events.is_empty()
            || self.rebalance_dates
                != [
                    alfars_core::temporal::shanghai_trading_date(rebalance_at).map_err(
                        |error| FeasibilityError::Declaration {
                            reason: format!("neutral Book rebalance date is invalid: {error}"),
                        },
                    )?,
                ]
            || self.fingerprint
                != Self::verified_fingerprint(
                    rebalance_at,
                    &self.assets,
                    &self.quality_markers,
                    &self.weights_artifact,
                    signal_fingerprint,
                )?
        {
            return Err(FeasibilityError::Declaration {
                reason: "neutral Book fingerprint does not match its complete payload".into(),
            });
        }
        Ok(())
    }

    /// Metadata construction (no weights): fingerprint binds metadata +
    /// signal version; weights are a persisted artifact referenced by key.
    pub fn metadata(
        rebalance_dates: Vec<TradingDate>,
        assets: Vec<InstrumentId>,
        quality_markers: Vec<NumericalQualityMarkers>,
        relax_events: Vec<RelaxEvent>,
        source: BookSource,
        weights_artifact: String,
        signal_version: &str,
    ) -> Result<Self, FeasibilityError> {
        if signal_version.trim().is_empty() {
            return Err(FeasibilityError::Declaration {
                reason: "book requires a signal version (cr-042 A-14)".into(),
            });
        }
        if quality_markers.len() != rebalance_dates.len() {
            return Err(FeasibilityError::InfeasibleSet {
                reason: "quality markers must align with rebalance dates".into(),
            });
        }
        let meta = FingerprintMeta {
            rebalance_dates: rebalance_dates.iter().map(|d| d.0).collect(),
            assets: assets.iter().map(|a| a.0).collect(),
            markers: &quality_markers,
            relax_events: &relax_events,
            source,
            signal_version,
        };
        let fingerprint = serde_json::to_string(&meta).expect("book fingerprint");
        Ok(Self {
            rebalance_dates,
            assets,
            quality_markers,
            relax_events,
            source,
            fingerprint,
            weights_artifact,
            neutral_rebalance_at: None,
            neutral_signal_fingerprint: None,
        })
    }

    /// Lab fills the weights-artifact key after persisting the weight matrix.
    /// The key is metadata, NOT part of the fingerprint (weights are product).
    pub fn with_weights_artifact(mut self, key: String) -> Self {
        self.weights_artifact = key;
        self
    }

    pub fn rebalance_dates(&self) -> &[TradingDate] {
        &self.rebalance_dates
    }
    pub fn assets(&self) -> &[InstrumentId] {
        &self.assets
    }
    pub fn quality_markers(&self) -> &[NumericalQualityMarkers] {
        &self.quality_markers
    }
    pub fn relax_events(&self) -> &[RelaxEvent] {
        &self.relax_events
    }
    pub fn source(&self) -> BookSource {
        self.source
    }
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }
    pub fn weights_artifact(&self) -> &str {
        &self.weights_artifact
    }

    pub fn neutral_rebalance_at(&self) -> Option<Timestamp> {
        self.neutral_rebalance_at
    }
}
