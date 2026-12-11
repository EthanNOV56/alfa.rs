//! Factorized O(T*N) Ledoit-Wolf covariance representation over centered returns (CR-161).

use alfars_contracts::market::data_views::DailyReturnView;
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::time::Timestamp;

use super::{LedoitWolfDeclaration, finish_hex, hash_bytes, hash_str, producer_code_hash};
use crate::error::RiskError;

/// Factorized Ledoit-Wolf covariance representation:
/// `Sigma = scale * X_c^T X_c + diagonal * I`, where `X_c` is the `(T x N)` row-major centered
/// return matrix, `scale = (1 - shrinkage) / T`, and `diagonal = shrinkage * target`.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactCovarianceView {
    at: Timestamp,
    asset_keys: Vec<u64>,
    declaration: LedoitWolfDeclaration,
    centered: Vec<f64>,
    rows: usize,
    shrinkage: f64,
    target: f64,
    input_fingerprint: String,
    producer: String,
    version: String,
}

fn invalid(message: &str) -> RiskError {
    RiskError::InvalidInput(message.into())
}

fn add(a: usize, b: usize) -> Result<usize, RiskError> {
    a.checked_add(b)
        .ok_or_else(|| invalid("compact covariance allocation overflow"))
}

impl CompactCovarianceView {
    pub fn at(&self) -> Timestamp {
        self.at
    }

    pub fn asset_keys(&self) -> &[u64] {
        &self.asset_keys
    }

    pub fn version(&self) -> &str {
        &self.version
    }

    pub fn input_fingerprint(&self) -> &str {
        &self.input_fingerprint
    }

    pub fn centered(&self) -> &[f64] {
        &self.centered
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn scale(&self) -> f64 {
        (1.0 - self.shrinkage) / self.rows as f64
    }

    pub fn diagonal(&self) -> f64 {
        self.shrinkage * self.target
    }

    fn fingerprint(&self) -> Result<String, RiskError> {
        let mut sink = Sha256Sink::new();
        hash_bytes(&mut sink, b"alfars.compact-ledoit-wolf.v1\0")?;
        for text in [&self.input_fingerprint, &self.producer] {
            hash_str(&mut sink, text)?;
        }
        hash_bytes(&mut sink, &self.at.micros().to_be_bytes())?;
        for count in [
            self.declaration.lookback_sessions,
            self.declaration.minimum_observations,
            self.asset_keys.len(),
            self.rows,
        ] {
            hash_bytes(&mut sink, &(count as u64).to_be_bytes())?;
        }
        for key in &self.asset_keys {
            hash_bytes(&mut sink, &key.to_be_bytes())?;
        }
        for value in self.centered.iter().chain([
            &self.shrinkage,
            &self.target,
            &self.scale(),
            &self.diagonal(),
        ]) {
            hash_bytes(&mut sink, &value.to_bits().to_be_bytes())?;
        }
        Ok(finish_hex(sink))
    }

    pub fn validate_owner(&self) -> Result<(), RiskError> {
        if self.asset_keys.is_empty()
            || !self.asset_keys.windows(2).all(|p| p[0] < p[1])
            || self.declaration.validate().is_err()
            || self.rows < self.declaration.minimum_observations
            || self.rows > self.declaration.lookback_sessions
            || self.asset_keys.len().checked_mul(self.rows) != Some(self.centered.len())
            || self.centered.iter().any(|v| !v.is_finite())
            || !self.shrinkage.is_finite()
            || !(0.0..=1.0).contains(&self.shrinkage)
            || !self.target.is_finite()
            || self.target < 0.0
            || !self.scale().is_finite()
            || !self.diagonal().is_finite()
            || self.input_fingerprint.is_empty()
            || self.producer.is_empty()
            || self.version != self.fingerprint()?
        {
            return Err(invalid("compact covariance owner is invalid or changed"));
        }
        Ok(())
    }

    pub fn logical_owner_bytes(&self) -> Result<usize, RiskError> {
        let numeric = self
            .centered
            .len()
            .checked_add(self.asset_keys.len())
            .and_then(|n| n.checked_mul(8))
            .ok_or_else(|| invalid("compact covariance owner size overflow"))?;
        [
            size_of::<Self>(),
            self.input_fingerprint.len(),
            self.producer.len(),
            self.version.len(),
        ]
        .into_iter()
        .try_fold(numeric, add)
    }

    pub fn quadratic(&self, values: &[f64]) -> Result<f64, RiskError> {
        if values.len() != self.asset_keys.len() || values.iter().any(|v| !v.is_finite()) {
            return Err(invalid(
                "compact covariance quadratic axis or values differ",
            ));
        }
        let projected: f64 = self
            .centered
            .chunks_exact(values.len())
            .map(|row| {
                let dot: f64 = row.iter().zip(values).map(|(x, a)| x * a).sum();
                dot * dot
            })
            .sum();
        let result =
            self.scale() * projected + self.diagonal() * values.iter().map(|v| v * v).sum::<f64>();
        if !result.is_finite() {
            return Err(RiskError::ComputationFailed(
                "compact covariance quadratic is nonfinite".into(),
            ));
        }
        Ok(result)
    }
}

/// Factorized O(T*N) Ledoit-Wolf shrinkage covariance over a sealed L0b `DailyReturnView`.
pub fn compact_ledoit_wolf_from_view(
    declaration: &LedoitWolfDeclaration,
    input: &dyn DailyReturnView,
    as_of: Timestamp,
    max_task_allocation_bytes: usize,
) -> Result<CompactCovarianceView, RiskError> {
    let n = input.asset_keys().len();
    let t = input.dates().len();
    let cells = n
        .checked_mul(t)
        .ok_or_else(|| invalid("compact covariance shape overflow"))?;
    let numeric_bytes = cells
        .checked_add(n.checked_mul(3).ok_or_else(|| invalid("axis overflow"))?)
        .and_then(|v| v.checked_mul(8))
        .ok_or_else(|| invalid("compact covariance allocation overflow"))?;
    let required = add(
        add(
            input
                .logical_owner_bytes()
                .map_err(|e| invalid(&e.to_string()))?,
            numeric_bytes,
        )?,
        add(
            size_of::<CompactCovarianceView>() + 512,
            input.fingerprint().len(),
        )?,
    )?;
    if required > max_task_allocation_bytes {
        return Err(invalid(&format!(
            "compact covariance requires {required} bytes, cap {max_task_allocation_bytes}"
        )));
    }
    input
        .validate_owner()
        .map_err(|e| invalid(&e.to_string()))?;
    if n == 0
        || declaration.validate().is_err()
        || declaration.lookback_sessions != input.lookback_sessions()
        || declaration.minimum_observations != input.minimum_observations()
        || input.rebalance_at() != as_of
        || t < declaration.minimum_observations
        || t > declaration.lookback_sessions
        || cells != input.values().len()
        || input.values().iter().any(|v| !v.is_finite())
    {
        return Err(invalid(
            "compact covariance declaration/return owner mismatch",
        ));
    }
    let mut means = vec![0.0; n];
    for row in input.values().chunks_exact(n) {
        for (mean, value) in means.iter_mut().zip(row) {
            *mean += value;
        }
    }
    for mean in &mut means {
        *mean /= t as f64;
    }
    let mut centered = Vec::with_capacity(cells);
    for row in input.values().chunks_exact(n) {
        centered.extend(row.iter().zip(&means).map(|(value, mean)| value - mean));
    }
    let mut e = vec![0.0; n];
    for row in centered.chunks_exact(n) {
        for (diagonal, value) in e.iter_mut().zip(row) {
            *diagonal += value * value;
        }
    }
    for diagonal in &mut e {
        *diagonal /= t as f64;
    }
    let e_sum: f64 = e.iter().sum();
    let mu = e_sum / n as f64;
    let mut beta_raw = 0.0;
    let mut delta_raw = 0.0;
    for row in centered.chunks_exact(n) {
        let norm: f64 = row.iter().map(|v| v * v).sum();
        beta_raw += norm * norm;
        for other in centered.chunks_exact(n) {
            let dot = row.iter().zip(other).map(|(a, b)| a * b).sum::<f64>() / t as f64;
            delta_raw += dot * dot;
        }
    }
    let delta = (delta_raw - 2.0 * mu * e_sum + n as f64 * mu * mu) / n as f64;
    let candidate = (beta_raw / t as f64 - delta_raw) / cells as f64;
    if [e_sum, mu, beta_raw, delta_raw, delta, candidate]
        .iter()
        .any(|v| !v.is_finite())
    {
        return Err(RiskError::ComputationFailed(
            "nonfinite Ledoit-Wolf scalar".into(),
        ));
    }
    let beta = candidate.min(delta);
    let shrinkage = if n == 1 || beta == 0.0 {
        0.0
    } else if delta <= 0.0 {
        return Err(RiskError::ComputationFailed(
            "nonpositive Ledoit-Wolf delta".into(),
        ));
    } else {
        beta / delta
    };
    let mut owner = CompactCovarianceView {
        at: as_of,
        asset_keys: input.asset_keys().to_vec(),
        declaration: declaration.clone(),
        centered,
        rows: t,
        shrinkage,
        target: mu,
        input_fingerprint: input.fingerprint().to_string(),
        producer: producer_code_hash()?,
        version: String::new(),
    };
    owner.version = owner.fingerprint()?;
    owner.validate_owner()?;
    Ok(owner)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cov::ledoit_wolf_from_view;
    use crate::tests::{TEST_CAP, synthetic_return_panel};

    #[test]
    fn compact_ledoit_wolf_matches_dense_matrix_and_quadratics_offline() {
        let as_of = Timestamp::from_civil_utc(2025, 3, 5, 1, 0, 0, 0).unwrap();
        for (t, n, seed) in [(2, 1, 101), (4, 6, 202), (60, 5, 303)] {
            let input = synthetic_return_panel(t, n, as_of, seed);
            let declaration = LedoitWolfDeclaration {
                lookback_sessions: input.lookback_sessions(),
                minimum_observations: input.minimum_observations(),
            };
            let mut compact =
                compact_ledoit_wolf_from_view(&declaration, &input, as_of, TEST_CAP).unwrap();
            let dense = ledoit_wolf_from_view(&declaration, &input, as_of).unwrap();

            assert_eq!(compact.asset_keys(), input.asset_keys());
            assert_eq!(compact.at(), as_of);
            assert_eq!(compact.input_fingerprint(), input.fingerprint());
            assert_eq!(compact.rows(), t);
            assert_ne!(compact.version(), dense.version);
            assert!((compact.shrinkage - dense.shrinkage).abs() <= 1e-12);
            assert!(compact.logical_owner_bytes().unwrap() > 0);

            // Expand compact representation and compare entrywise against dense covariance.
            for i in 0..n {
                for j in 0..n {
                    let dot: f64 = compact
                        .centered()
                        .chunks_exact(n)
                        .map(|r| r[i] * r[j])
                        .sum();
                    let expanded =
                        compact.scale() * dot + if i == j { compact.diagonal() } else { 0.0 };
                    let dense_ij = dense.covariance.get(i, j).unwrap();
                    assert!(
                        (expanded - dense_ij).abs() <= 1e-12,
                        "compact vs dense mismatch at ({i},{j}): {expanded} != {dense_ij}"
                    );
                }
            }

            // Quadratic form parity on multiple probe vectors.
            let probes: Vec<Vec<f64>> = vec![
                input.values()[..n].to_vec(),
                (0..n)
                    .map(|i| if i % 2 == 0 { 0.25 } else { -0.15 })
                    .collect(),
            ];
            for w in &probes {
                let compact_q = compact.quadratic(w).unwrap();
                let mut dense_q = 0.0;
                for i in 0..n {
                    for j in 0..n {
                        dense_q += w[i] * dense.covariance.get(i, j).unwrap() * w[j];
                    }
                }
                assert!(
                    (compact_q - dense_q).abs() <= 1e-12,
                    "quadratic mismatch: compact={compact_q}, dense={dense_q}"
                );
            }

            // Cap, timestamp, quadratic input, and owner tamper rejections.
            assert!(compact_ledoit_wolf_from_view(&declaration, &input, as_of, 1).is_err());
            let bad_time = Timestamp::from_micros(as_of.micros() + 1);
            assert!(
                compact_ledoit_wolf_from_view(&declaration, &input, bad_time, TEST_CAP).is_err()
            );
            assert!(compact.quadratic(&vec![f64::NAN; n]).is_err());
            assert!(compact.quadratic(&vec![0.1; n + 1]).is_err());

            let old = compact.centered[0];
            compact.centered[0] = f64::NAN;
            assert!(compact.validate_owner().is_err());
            compact.centered[0] = old;
            compact.rows += 1;
            assert!(compact.validate_owner().is_err());
            compact.rows -= 1;
            compact.version.push('x');
            assert!(compact.validate_owner().is_err());
        }
    }
}
