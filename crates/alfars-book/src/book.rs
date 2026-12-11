//! Book: metadata-only single-book product handle and L0a canonical hashing (ADR-013).
//!
//! Like Strat/Expr, `Book` carries metadata (axes, source, fingerprint, and artifact
//! reference) rather than the numeric weight matrix — weights live in the persisted
//! artifact referenced by `weights_artifact`.

use std::io::Write as _;

use serde::{Deserialize, Serialize};

use alfars_contracts::domain_ids::audit::ApprovalId;
use alfars_contracts::domain_ids::opt::WeightArtifactId;
use alfars_core::codec::canonical_json::{Sha256Sink, canonical_json_to_vec};
use alfars_core::ids::{InstrumentId, Sha256Hex};
use alfars_core::time::{MarketTz, Timestamp, TradingDate};

use crate::error::FeasibilityError;

pub use alfars_contracts::governance::decision_facts::RelaxCategory;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BookId(pub u64);

/// Absorbed from `alfars_risk::legacy::book_compat::ConstraintDeclId` (closes DEBT-081).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ConstraintDeclId(pub u64);

impl ConstraintDeclId {
    pub const fn new(v: u64) -> Self {
        Self(v)
    }
}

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
pub struct ConstraintSource {
    pub name: String,
    pub declaration: ConstraintDeclId,
    pub version: String,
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
    pub constraint_violations: Vec<ConstraintViolation>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelaxStep {
    pub category: RelaxCategory,
    pub upper_limit: f64,
    pub requires_approval: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelaxEvent {
    pub at: Timestamp,
    pub level: usize,
    pub step: RelaxStep,
    pub reason: String,
    pub approval: Option<ApprovalId>,
}

/// Metadata-only book: carries axes, quality markers, provenance, and artifact reference,
/// never the numeric weight matrix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Book {
    rebalance_dates: Vec<TradingDate>,
    assets: Vec<InstrumentId>,
    quality_markers: Vec<NumericalQualityMarkers>,
    relax_events: Vec<RelaxEvent>,
    source: BookSource,
    fingerprint: String,
    weights_artifact: String,
    #[serde(default)]
    neutral_rebalance_at: Option<Timestamp>,
    #[serde(default)]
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

fn write_hash_bytes(sink: &mut Sha256Sink, bytes: &[u8]) -> Result<(), FeasibilityError> {
    sink.write_all(bytes)
        .map_err(|error| FeasibilityError::Declaration {
            reason: format!("verified Book SHA-256 stream error: {error}"),
        })
}

impl Book {
    fn verified_fingerprint(
        rebalance_at: Timestamp,
        assets: &[InstrumentId],
        quality_markers: &[NumericalQualityMarkers],
        weight_artifact: &str,
        signal_fingerprint: &str,
    ) -> Result<String, FeasibilityError> {
        let preimage = canonical_json_to_vec(&(
            "alfars.opt-book.v1",
            rebalance_at.micros(),
            assets
                .iter()
                .copied()
                .map(InstrumentId::as_u64)
                .collect::<Vec<_>>(),
            quality_markers,
            weight_artifact,
            signal_fingerprint,
        ))
        .map_err(|error| FeasibilityError::Declaration {
            reason: format!("verified Book identity encoding failed: {error}"),
        })?;
        let mut sink = Sha256Sink::new();
        write_hash_bytes(&mut sink, b"alfars.opt-book\0")?;
        write_hash_bytes(&mut sink, &(preimage.len() as u64).to_be_bytes())?;
        write_hash_bytes(&mut sink, &preimage)?;
        Ok(Sha256Hex::<()>::from_bytes(sink.finish().1).into_inner())
    }

    /// Neutral-path construction binds the immutable weight content before
    /// Book identity exists, projecting `rebalance_at` to a civil `TradingDate`
    /// strictly via the caller-supplied `market_tz`.
    pub fn verified_metadata(
        rebalance_at: Timestamp,
        assets: Vec<InstrumentId>,
        markers: NumericalQualityMarkers,
        weight_artifact: &WeightArtifactId,
        signal_fingerprint: &str,
        market_tz: MarketTz,
    ) -> Result<Self, FeasibilityError> {
        if signal_fingerprint.trim().is_empty() {
            return Err(FeasibilityError::Declaration {
                reason: "verified Book requires the exact signal fingerprint".into(),
            });
        }
        let rebalance_dates = vec![rebalance_at.trading_date_in(market_tz).map_err(|error| {
            FeasibilityError::Declaration {
                reason: format!("neutral Book rebalance date is invalid: {error}"),
            }
        })?];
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

    pub fn validate_verified_metadata(&self, market_tz: MarketTz) -> Result<(), FeasibilityError> {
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
                != [rebalance_at.trading_date_in(market_tz).map_err(|error| {
                    FeasibilityError::Declaration {
                        reason: format!("neutral Book rebalance date is invalid: {error}"),
                    }
                })?]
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
        let bytes =
            canonical_json_to_vec(&meta).map_err(|error| FeasibilityError::Declaration {
                reason: format!("book fingerprint encoding failed: {error}"),
            })?;
        let fingerprint =
            String::from_utf8(bytes).map_err(|error| FeasibilityError::Declaration {
                reason: format!("book fingerprint UTF-8 conversion failed: {error}"),
            })?;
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

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_markers() -> NumericalQualityMarkers {
        NumericalQualityMarkers {
            condition_number: None,
            solve_status: SolveStatus::Converged,
            constraint_violations: Vec::new(),
        }
    }

    #[test]
    fn book_rejects_empty_signal_version_and_constructs_signal_direct() {
        let dates = vec![TradingDate::from_days(0)];
        let assets = vec![InstrumentId::new(1), InstrumentId::new(2)];
        let markers = vec![sample_markers()];
        assert!(matches!(
            Book::metadata(
                dates.clone(),
                assets.clone(),
                markers.clone(),
                Vec::new(),
                BookSource::SignalDirect,
                String::new(),
                "",
            ),
            Err(FeasibilityError::Declaration { .. })
        ));
        let book = Book::metadata(
            dates,
            assets,
            markers,
            Vec::new(),
            BookSource::SignalDirect,
            String::new(),
            "test-v1",
        )
        .unwrap();
        assert_eq!(book.source(), BookSource::SignalDirect);
        assert!(book.fingerprint().contains("converged"));
    }

    #[test]
    fn book_fingerprint_binds_signal_version() {
        let dates = vec![TradingDate::from_days(0)];
        let assets = vec![InstrumentId::new(1), InstrumentId::new(2)];
        let markers = vec![sample_markers()];
        let b1 = Book::metadata(
            dates.clone(),
            assets.clone(),
            markers.clone(),
            Vec::new(),
            BookSource::Optimized,
            String::new(),
            "v1",
        )
        .unwrap();
        let b2 = Book::metadata(
            dates,
            assets,
            markers,
            Vec::new(),
            BookSource::Optimized,
            String::new(),
            "v2",
        )
        .unwrap();
        assert_ne!(b1.fingerprint(), b2.fingerprint());
    }

    #[test]
    fn verified_metadata_roundtrip_and_validation() {
        let at = Timestamp::from_civil_utc(2025, 4, 2, 7, 0, 0, 0).unwrap();
        let weight_id = WeightArtifactId::from_digest([0xab; 32]);
        let book = Book::verified_metadata(
            at,
            vec![InstrumentId::new(10), InstrumentId::new(20)],
            sample_markers(),
            &weight_id,
            &"e".repeat(64),
            MarketTz::AsiaShanghai,
        )
        .unwrap();
        book.validate_verified_metadata(MarketTz::AsiaShanghai)
            .unwrap();
        assert_eq!(book.weights_artifact(), weight_id.as_str());
        assert_eq!(book.neutral_rebalance_at(), Some(at));
        assert_eq!(book.fingerprint().len(), 64);

        // Blank signal fingerprint rejected.
        assert!(matches!(
            Book::verified_metadata(
                at,
                vec![InstrumentId::new(10)],
                sample_markers(),
                &weight_id,
                "   ",
                MarketTz::Utc,
            ),
            Err(FeasibilityError::Declaration { .. })
        ));
    }

    #[test]
    fn no_intraday_reoptimization_entry_in_lib() {
        let src = include_str!("lib.rs");
        assert!(!src.contains("optimize_day"));
        assert!(!src.contains("intraday"));
    }
}
