//! Ex-ante covariance modeling domain (`cov::{dense, compact}`; ADR-012).
//!
//! Owns core covariance identity (`RiskModelId`), validated row-major storage (`CovarianceMatrix`),
//! Ledoit-Wolf configuration (`LedoitWolfDeclaration`), sealed dense/compact covariance views,
//! and stateless covariance estimators.

use std::io::Write as _;

use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::ids::Sha256Hex;
use alfars_core::time::Timestamp;

use crate::error::RiskError;

pub mod compact;
pub mod dense;

pub use compact::{CompactCovarianceView, compact_ledoit_wolf_from_view};
pub use dense::{
    diagonal_variance_masked, ewma_covariance_pairwise_psd, ledoit_wolf_from_view,
    ledoit_wolf_pairwise_psd, sample_covariance_complete_case,
};

const COVARIANCE_DOMAIN: &[u8] = b"alfars.opt-covariance\0";

fn hash_bytes(sink: &mut Sha256Sink, bytes: &[u8]) -> Result<(), RiskError> {
    sink.write_all(bytes)
        .map_err(|err| RiskError::ComputationFailed(format!("SHA-256 stream error: {err}")))
}

fn hash_str(sink: &mut Sha256Sink, value: &str) -> Result<(), RiskError> {
    hash_bytes(sink, &(value.len() as u64).to_be_bytes())?;
    hash_bytes(sink, value.as_bytes())
}

fn finish_digest(sink: Sha256Sink) -> [u8; 32] {
    sink.finish().1
}

fn digest_to_hex(digest: [u8; 32]) -> String {
    Sha256Hex::<()>::from_bytes(digest).into_inner()
}

fn finish_hex(sink: Sha256Sink) -> String {
    digest_to_hex(finish_digest(sink))
}

fn producer_code_hash() -> Result<String, RiskError> {
    let mut sink = Sha256Sink::new();
    hash_bytes(&mut sink, b"alfars.risk-producer\0")?;
    hash_bytes(&mut sink, env!("CARGO_PKG_VERSION").as_bytes())?;
    hash_bytes(&mut sink, alfars_core::provenance::git_hash().as_bytes())?;
    Ok(finish_hex(sink))
}

fn model_id_from_digest(digest: [u8; 32]) -> RiskModelId {
    RiskModelId::new(u64::from_be_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ]))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct RiskModelId(pub u64);

impl RiskModelId {
    pub const fn new(v: u64) -> Self {
        Self(v)
    }
}

/// Validated square `dim x dim` row-major covariance matrix (`data.len() == dim * dim`).
#[derive(Debug, Clone, PartialEq)]
pub struct CovarianceMatrix {
    dim: usize,
    data: Vec<f64>,
}

impl CovarianceMatrix {
    /// Construct a validated square `dim x dim` row-major covariance matrix.
    ///
    /// Rejects shape overflow, `data.len() != dim * dim`, or any non-finite entry.
    pub fn try_new(dim: usize, data: Vec<f64>) -> Result<Self, RiskError> {
        let expected = dim.checked_mul(dim).ok_or_else(|| {
            RiskError::InvalidInput("covariance matrix dimension overflow".into())
        })?;
        if data.len() != expected {
            return Err(RiskError::InvalidInput(format!(
                "covariance matrix length {} != dim*dim ({expected})",
                data.len()
            )));
        }
        if data.iter().any(|value| !value.is_finite()) {
            return Err(RiskError::InvalidInput(
                "covariance matrix contains non-finite entries".into(),
            ));
        }
        Ok(Self { dim, data })
    }

    /// Matrix dimension `N` (matrix is `N x N`).
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Borrow the flat row-major `N x N` storage slice (`entry(i, j) == slice[i * dim + j]`).
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Checked element lookup at `(i, j)`; returns `None` if `i >= dim` or `j >= dim`.
    pub fn get(&self, i: usize, j: usize) -> Option<f64> {
        if i < self.dim && j < self.dim {
            self.data.get(i * self.dim + j).copied()
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LedoitWolfDeclaration {
    pub lookback_sessions: usize,
    pub minimum_observations: usize,
}

impl LedoitWolfDeclaration {
    /// Validate that `minimum_observations >= 2` and `lookback_sessions >= minimum_observations`.
    pub fn validate(&self) -> Result<(), RiskError> {
        if self.minimum_observations < 2 || self.lookback_sessions < self.minimum_observations {
            return Err(RiskError::InvalidInput(
                "lookback_sessions >= minimum_observations >= 2 required".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CovarianceView {
    pub model: RiskModelId,
    pub at: Timestamp,
    pub covariance: CovarianceMatrix,
    pub version: String,
    pub asset_keys: Vec<u64>,
    pub declaration: LedoitWolfDeclaration,
    pub input_fingerprint: String,
    pub shrinkage: f64,
    pub producer_code_hash: String,
}

impl CovarianceView {
    fn computed_owner_fingerprint(&self) -> Result<String, RiskError> {
        let mut sink = Sha256Sink::new();
        hash_bytes(&mut sink, COVARIANCE_DOMAIN)?;
        hash_str(&mut sink, &self.input_fingerprint)?;
        hash_bytes(&mut sink, &self.at.micros().to_be_bytes())?;
        hash_bytes(
            &mut sink,
            &(self.declaration.lookback_sessions as u64).to_be_bytes(),
        )?;
        hash_bytes(
            &mut sink,
            &(self.declaration.minimum_observations as u64).to_be_bytes(),
        )?;
        hash_bytes(&mut sink, &self.shrinkage.to_bits().to_be_bytes())?;
        hash_bytes(&mut sink, &(self.asset_keys.len() as u64).to_be_bytes())?;
        for asset_key in &self.asset_keys {
            hash_bytes(&mut sink, &asset_key.to_be_bytes())?;
        }
        for value in self.covariance.as_slice() {
            hash_bytes(&mut sink, &value.to_bits().to_be_bytes())?;
        }
        hash_str(&mut sink, &self.producer_code_hash)?;
        Ok(finish_hex(sink))
    }

    pub fn validate_owner(&self) -> Result<(), RiskError> {
        let n = self.asset_keys.len();
        let derived_model = self
            .version
            .get(..16)
            .and_then(|prefix| u64::from_str_radix(prefix, 16).ok())
            .map(RiskModelId::new);
        if n == 0
            || self.covariance.dim() != n
            || self.covariance.as_slice().len() != n.saturating_mul(n)
            || self
                .covariance
                .as_slice()
                .iter()
                .any(|value| !value.is_finite())
            || self.declaration.validate().is_err()
            || self.input_fingerprint.is_empty()
            || self.producer_code_hash.is_empty()
            || !self.shrinkage.is_finite()
            || !(0.0..=1.0).contains(&self.shrinkage)
            || self.version != self.computed_owner_fingerprint()?
            || derived_model != Some(self.model)
        {
            return Err(RiskError::InvalidInput(
                "covariance owner is incomplete or its fingerprint changed".into(),
            ));
        }
        Ok(())
    }
}
