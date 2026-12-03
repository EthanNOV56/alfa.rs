//! Shared factor label evidence DTOs used by both `strat` and `diag`.

use crate::{StablePanelVersion, StablePriceBasis};
use alfars_core::ids::InstrumentId;
use alfars_core::owner_wire::{
    DiagError, canonical_owner_wire as canonical_wire,
    decode_canonical_owner_wire as decode_canonical_wire,
};
use alfars_core::temporal::TradingDate;
use sha2::{Digest, Sha256};

fn digest<T: serde::Serialize>(value: &T) -> Result<String, DiagError> {
    let bytes = canonical_wire(value)?;
    Ok(format!("{:x}", Sha256::digest(&bytes)))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum LabelCaliber {
    SameDateCloseOverExRightPrevClose,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum LabelMissingReason {
    OutsideParticipation,
    ReturnSessionUnavailable,
    CloseMissing,
    PrevCloseMissing,
    NonfiniteOrNonpositiveClose,
    NonfiniteOrNonpositivePrevClose,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LabelPanel {
    pub schema_version: String,
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub values: Vec<Option<f64>>,
    pub missing: Vec<Option<LabelMissingReason>>,
    pub payload_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorLabelEvidence {
    pub schema_version: String,
    pub caliber: LabelCaliber,
    pub panel: LabelPanel,
    pub source_input_version: StablePanelVersion,
    pub source_payload_fingerprint: String,
    pub deterministic_fingerprint: String,
}

impl FactorLabelEvidence {
    pub fn legacy_fingerprints_for_test(&self) -> Result<(String, String), DiagError> {
        let panel_bytes = serde_json::to_vec(&(
            self.panel.schema_version.as_str(),
            &self.panel.dates,
            &self.panel.instruments,
            &self.panel.values,
            &self.panel.missing,
        ))
        .map_err(|_| DiagError::InvalidInput)?;
        let evidence_bytes = serde_json::to_vec(&(
            self.schema_version.as_str(),
            self.caliber,
            &self.panel,
            &self.source_input_version,
            self.source_payload_fingerprint.as_str(),
        ))
        .map_err(|_| DiagError::InvalidInput)?;
        Ok((
            format!("{:x}", Sha256::digest(panel_bytes)),
            format!("{:x}", Sha256::digest(evidence_bytes)),
        ))
    }

    pub fn validate(&self) -> Result<(), DiagError> {
        let panel_hash = digest(&(
            self.panel.schema_version.as_str(),
            &self.panel.dates,
            &self.panel.instruments,
            &self.panel.values,
            &self.panel.missing,
        ))?;
        let evidence_hash = digest(&(
            self.schema_version.as_str(),
            self.caliber,
            &self.panel,
            &self.source_input_version,
            self.source_payload_fingerprint.as_str(),
        ))?;
        let cells = self
            .panel
            .dates
            .len()
            .checked_mul(self.panel.instruments.len())
            .ok_or(DiagError::InvalidInput)?;
        if self.schema_version != "factor-label-evidence.v3"
            || self.panel.schema_version != "factor-label-panel.v3"
            || self.panel.values.len() != cells
            || self.panel.missing.len() != cells
            || self
                .panel
                .values
                .iter()
                .zip(&self.panel.missing)
                .any(|(value, reason)| value.is_some() == reason.is_some())
            || self.source_input_version.market != "CN"
            || self.source_input_version.fields != ["close", "prev_close"]
            || self.source_input_version.dates != self.panel.dates
            || self.source_input_version.instruments != self.panel.instruments
            || self.source_input_version.price_basis != StablePriceBasis::Raw
            || self.source_payload_fingerprint.is_empty()
            || panel_hash != self.panel.payload_fingerprint
            || evidence_hash != self.deterministic_fingerprint
        {
            return Err(DiagError::InvalidInput);
        }
        Ok(())
    }

    pub fn encode_canonical(&self) -> Result<Vec<u8>, DiagError> {
        self.validate()?;
        canonical_wire(self)
    }

    pub fn decode_canonical(bytes: &[u8]) -> Result<Self, DiagError> {
        let value: Self = decode_canonical_wire(bytes)?;
        value.validate()?;
        if value.encode_canonical()? != bytes {
            return Err(DiagError::InvalidInput);
        }
        Ok(value)
    }
}
