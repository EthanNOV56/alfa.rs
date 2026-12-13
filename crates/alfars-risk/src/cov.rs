//! Ex-ante covariance modeling domain (`cov::{dense, compact, masked}`; ADR-012).
//!
//! Owns core covariance identity (`RiskModelId`), validated row-major storage (`CovarianceMatrix`),
//! Ledoit-Wolf configuration (`LedoitWolfDeclaration`), sealed dense/compact covariance views,
//! unified read-only dispatch (`CovarianceRef`), workspace sizing helpers, and stateless estimators.

use std::io::Write as _;

use alfars_contracts::market::data_views::DailyReturnView;
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::ids::Sha256Hex;
use alfars_core::time::Timestamp;

use crate::error::RiskError;

pub mod compact;
pub mod dense;
pub mod masked;

pub use compact::{CompactCovarianceView, compact_ledoit_wolf_from_view};
pub use dense::{
    LowRankCovariance, diagonal_variance_masked, ewma_covariance_pairwise_psd,
    ledoit_wolf_from_view, ledoit_wolf_pairwise_psd, sample_covariance_complete_case,
};
pub use masked::{
    MaskedCovarianceEstimate, MaskedCovarianceMethod, count_finite_returns_in_window,
    estimate_masked_covariance, estimate_masked_covariance_factorized, expand_to_dense,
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

/// Borrowed read-only handle over either a dense `CovarianceView` or a factorized
/// `CompactCovarianceView`.
#[derive(Debug, Clone, Copy)]
pub enum CovarianceRef<'a> {
    Dense(&'a CovarianceView),
    Compact(&'a CompactCovarianceView),
}

impl CovarianceRef<'_> {
    /// Borrow the sorted asset key axis of the underlying covariance view.
    pub fn asset_keys(&self) -> &[u64] {
        match self {
            Self::Dense(view) => &view.asset_keys,
            Self::Compact(view) => view.asset_keys(),
        }
    }

    /// Return the observation timestamp of the underlying covariance view.
    pub fn at(&self) -> Timestamp {
        match self {
            Self::Dense(view) => view.at,
            Self::Compact(view) => view.at(),
        }
    }

    /// Re-verify the underlying owner's structural and cryptographic integrity.
    pub fn validate_owner(&self) -> Result<(), RiskError> {
        match self {
            Self::Dense(view) => view.validate_owner(),
            Self::Compact(view) => view.validate_owner(),
        }
    }

    /// Evaluate exact portfolio variance `values^T Sigma values` in `O(N^2)` (Dense) or
    /// `O(T * N)` (Compact).
    pub fn quadratic(&self, values: &[f64]) -> Result<f64, RiskError> {
        match self {
            Self::Compact(view) => view.quadratic(values),
            Self::Dense(view) => {
                let n = view.covariance.dim();
                if values.len() != n || values.iter().any(|v| !v.is_finite()) {
                    return Err(RiskError::InvalidInput(
                        "dense covariance quadratic axis or values differ".into(),
                    ));
                }
                if n == 0 {
                    return Ok(0.0);
                }
                let slice = view.covariance.as_slice();
                let mut acc = 0.0_f64;
                for (row, &vi) in slice.chunks_exact(n).zip(values) {
                    let inner: f64 = row.iter().zip(values).map(|(c, vj)| c * vj).sum();
                    acc += vi * inner;
                }
                if !acc.is_finite() {
                    return Err(RiskError::ComputationFailed(
                        "dense covariance quadratic is nonfinite".into(),
                    ));
                }
                Ok(acc)
            }
        }
    }
}

/// Conservative checked byte bound for dense Ledoit-Wolf numerical workspace:
/// `(n_dates * n_assets + 3 * n_assets^2 + 2 * n_assets) * size_of::<f64>()`.
pub fn dense_lw_workspace_bytes(n_assets: usize, n_dates: usize) -> Result<usize, RiskError> {
    let return_cells = n_dates
        .checked_mul(n_assets)
        .ok_or_else(|| RiskError::InvalidInput("dense Ledoit-Wolf return cells overflow".into()))?;
    let cov_cells = n_assets.checked_mul(n_assets).ok_or_else(|| {
        RiskError::InvalidInput("dense Ledoit-Wolf covariance cells overflow".into())
    })?;
    let matrix_cells = cov_cells.checked_mul(3).ok_or_else(|| {
        RiskError::InvalidInput("dense Ledoit-Wolf matrix workspace overflow".into())
    })?;
    let vector_cells = n_assets.checked_mul(2).ok_or_else(|| {
        RiskError::InvalidInput("dense Ledoit-Wolf vector workspace overflow".into())
    })?;
    return_cells
        .checked_add(matrix_cells)
        .and_then(|v| v.checked_add(vector_cells))
        .and_then(|cells| cells.checked_mul(size_of::<f64>()))
        .ok_or_else(|| RiskError::InvalidInput("dense Ledoit-Wolf workspace bytes overflow".into()))
}

/// Conservative checked byte bound for compact Ledoit-Wolf numerical and owner struct workspace:
/// `(n_dates * n_assets + 3 * n_assets) * size_of::<f64>() + size_of::<CompactCovarianceView>() + 512`.
pub fn compact_lw_workspace_bytes(n_assets: usize, n_dates: usize) -> Result<usize, RiskError> {
    let return_cells = n_dates.checked_mul(n_assets).ok_or_else(|| {
        RiskError::InvalidInput("compact Ledoit-Wolf return cells overflow".into())
    })?;
    let axis_cells = n_assets.checked_mul(3).ok_or_else(|| {
        RiskError::InvalidInput("compact Ledoit-Wolf axis workspace overflow".into())
    })?;
    let numeric_bytes = return_cells
        .checked_add(axis_cells)
        .and_then(|cells| cells.checked_mul(size_of::<f64>()))
        .ok_or_else(|| {
            RiskError::InvalidInput("compact Ledoit-Wolf workspace bytes overflow".into())
        })?;
    numeric_bytes
        .checked_add(size_of::<CompactCovarianceView>())
        .and_then(|v| v.checked_add(512))
        .ok_or_else(|| {
            RiskError::InvalidInput("compact Ledoit-Wolf workspace bytes overflow".into())
        })
}

/// Shared O(T*N) centered return matrix and row-norm Ledoit-Wolf statistics used by both
/// `cov::dense::ledoit_wolf_from_view` and `cov::compact::compact_ledoit_wolf_from_view`.
pub(crate) struct CenteredLedoitWolf {
    pub(crate) centered: Vec<f64>,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) e_sum: f64,
    pub(crate) mu: f64,
    pub(crate) beta_raw: f64,
}

pub(crate) fn validate_lw_return_view(
    declaration: &LedoitWolfDeclaration,
    input: &dyn DailyReturnView,
    as_of: Timestamp,
) -> Result<(usize, usize), RiskError> {
    input
        .validate_owner()
        .map_err(|error| RiskError::InvalidInput(error.to_string()))?;
    declaration.validate()?;
    if declaration.lookback_sessions != input.lookback_sessions()
        || declaration.minimum_observations != input.minimum_observations()
    {
        return Err(RiskError::InvalidInput(
            "lookback_sessions >= minimum_observations >= 2 required".into(),
        ));
    }
    if input.rebalance_at() != as_of {
        return Err(RiskError::InvalidInput(
            "covariance timestamp differs from Data return owner".into(),
        ));
    }
    let n = input.asset_keys().len();
    let t = input.dates().len();
    if n == 0
        || t < declaration.minimum_observations
        || t > declaration.lookback_sessions
        || n.checked_mul(t) != Some(input.values().len())
        || input.values().iter().any(|value| !value.is_finite())
    {
        return Err(RiskError::InvalidInput(
            "return owner does not satisfy the closed Ledoit-Wolf matrix".into(),
        ));
    }
    Ok((t, n))
}

/// Center a complete finite `(t x n)` return matrix and accumulate `tr(S)`, `mu`, and the exact
/// `O(T*N)` row-norm identity `beta_raw = sum_t (sum_i X_c[t, i]^2)^2` in a single pass.
pub(crate) fn center_and_row_stats(values: &[f64], t: usize, n: usize) -> CenteredLedoitWolf {
    let mut means = vec![0.0_f64; n];
    for row in values.chunks_exact(n) {
        for (mean, &value) in means.iter_mut().zip(row) {
            *mean += value;
        }
    }
    let t_f = t as f64;
    for mean in &mut means {
        *mean /= t_f;
    }

    let mut centered = Vec::with_capacity(t * n);
    let mut total_sq = 0.0_f64;
    let mut beta_raw = 0.0_f64;
    for row in values.chunks_exact(n) {
        let mut row_norm_sq = 0.0_f64;
        for (&value, &mean) in row.iter().zip(&means) {
            let c = value - mean;
            centered.push(c);
            row_norm_sq += c * c;
        }
        total_sq += row_norm_sq;
        beta_raw += row_norm_sq * row_norm_sq;
    }
    let e_sum = total_sq / t_f;
    let mu = e_sum / (n as f64);
    CenteredLedoitWolf {
        centered,
        rows: t,
        cols: n,
        e_sum,
        mu,
        beta_raw,
    }
}

/// Shared Ledoit-Wolf (2004) analytical shrinkage intensity given `CenteredLedoitWolf` and
/// `delta_raw = ||S||_F^2`, guarding tiny negative IEEE-754 cancellation residuals.
pub(crate) fn compute_lw_shrinkage(
    stats: &CenteredLedoitWolf,
    delta_raw: f64,
) -> Result<f64, RiskError> {
    let n_f = stats.cols as f64;
    let t_f = stats.rows as f64;
    let cells_f = (stats.rows * stats.cols) as f64;
    let raw_delta = (delta_raw - 2.0 * stats.mu * stats.e_sum + n_f * stats.mu * stats.mu) / n_f;
    let raw_beta_cand = (stats.beta_raw / t_f - delta_raw) / cells_f;
    if [
        stats.e_sum,
        stats.mu,
        stats.beta_raw,
        delta_raw,
        raw_delta,
        raw_beta_cand,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(RiskError::ComputationFailed(
            "nonfinite Ledoit-Wolf scalar".into(),
        ));
    }
    let delta = raw_delta.max(0.0);
    let beta = raw_beta_cand.max(0.0).min(delta);
    if stats.cols == 1 || beta == 0.0 || delta <= 0.0 {
        return Ok(0.0);
    }
    let shrinkage = (beta / delta).clamp(0.0, 1.0);
    if !shrinkage.is_finite() {
        return Err(RiskError::ComputationFailed(format!(
            "Ledoit-Wolf shrinkage {shrinkage} is nonfinite"
        )));
    }
    Ok(shrinkage)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{TEST_CAP, synthetic_return_panel};

    #[test]
    fn workspace_byte_estimators_match_exact_formulas_and_guard_overflow() {
        // Dense: (T * N + 3 * N^2 + 2 * N) * 8
        assert_eq!(
            dense_lw_workspace_bytes(10, 60).unwrap(),
            (60 * 10 + 3 * 100 + 20) * 8
        );
        assert_eq!(dense_lw_workspace_bytes(0, 60).unwrap(), 0);
        assert!(dense_lw_workspace_bytes(usize::MAX, 60).is_err());
        assert!(dense_lw_workspace_bytes(10, usize::MAX).is_err());

        // Compact: (T * N + 3 * N) * 8 + size_of::<CompactCovarianceView>() + 512
        assert_eq!(
            compact_lw_workspace_bytes(10, 60).unwrap(),
            (60 * 10 + 30) * 8 + size_of::<CompactCovarianceView>() + 512
        );
        assert!(compact_lw_workspace_bytes(usize::MAX, 60).is_err());
        assert!(compact_lw_workspace_bytes(10, usize::MAX).is_err());
    }

    #[test]
    fn covariance_ref_unifies_dense_and_compact_dispatch_and_quadratics() {
        let as_of = Timestamp::from_civil_utc(2025, 3, 6, 1, 0, 0, 0).unwrap();
        let input = synthetic_return_panel(30, 5, as_of, 404);
        let decl = LedoitWolfDeclaration {
            lookback_sessions: input.lookback_sessions(),
            minimum_observations: input.minimum_observations(),
        };
        let dense = ledoit_wolf_from_view(&decl, &input, as_of).unwrap();
        let compact = compact_ledoit_wolf_from_view(&decl, &input, as_of, TEST_CAP).unwrap();

        let ref_d = CovarianceRef::Dense(&dense);
        let ref_c = CovarianceRef::Compact(&compact);

        assert_eq!(ref_d.asset_keys(), ref_c.asset_keys());
        assert_eq!(ref_d.at(), ref_c.at());
        ref_d.validate_owner().unwrap();
        ref_c.validate_owner().unwrap();

        let w = [0.3, -0.1, 0.25, 0.4, 0.15];
        let qd = ref_d.quadratic(&w).unwrap();
        let qc = ref_c.quadratic(&w).unwrap();
        assert!((qd - qc).abs() <= 1e-12, "qd={qd} != qc={qc}");

        // Reject invalid weight length or NaN.
        assert!(ref_d.quadratic(&[0.5, 0.5]).is_err());
        assert!(ref_d.quadratic(&[f64::NAN; 5]).is_err());
        assert!(ref_c.quadratic(&[0.5, 0.5]).is_err());
        assert!(ref_c.quadratic(&[f64::INFINITY; 5]).is_err());
    }
}
