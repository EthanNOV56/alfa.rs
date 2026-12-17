//! Factorized O(T*N) Ledoit-Wolf covariance representation over centered returns (CR-161).

use alfars_contracts::market::data_views::DailyReturnView;
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::time::Timestamp;
use so_linalg::mat_ref_row_major;

use super::{
    LedoitWolfDeclaration, center_rows_row_major, compact_lw_workspace_bytes, finish_hex,
    hash_bytes, hash_str, is_isotropic_centered, producer_code_hash, validate_lw_return_view,
};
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
    let workspace_bytes = compact_lw_workspace_bytes(n, t)?;
    let required = add(
        add(
            input
                .logical_owner_bytes()
                .map_err(|e| invalid(&e.to_string()))?,
            workspace_bytes,
        )?,
        input.fingerprint().len(),
    )?;
    if required > max_task_allocation_bytes {
        return Err(invalid(&format!(
            "compact covariance requires {required} bytes, cap {max_task_allocation_bytes}"
        )));
    }
    let (t, n) = validate_lw_return_view(declaration, input, as_of)?;
    let x_ref = mat_ref_row_major(input.values(), t, n).map_err(|err| {
        RiskError::ComputationFailed(format!("compact Ledoit-Wolf matrix view failed: {err}"))
    })?;
    let lw = so_multivar::ledoit_wolf_cov_low_rank(x_ref).map_err(|err| {
        RiskError::ComputationFailed(format!("compact Ledoit-Wolf failed: {err}"))
    })?;
    let centered = center_rows_row_major(input.values(), t, n);
    let shrinkage = if lw.shrinkage == 1.0
        && (n == 1
            || lw.target_scale == 0.0
            || is_isotropic_centered(&centered, t, n, lw.target_scale))
    {
        0.0
    } else {
        lw.shrinkage
    };
    let mut owner = CompactCovarianceView {
        at: as_of,
        asset_keys: input.asset_keys().to_vec(),
        declaration: declaration.clone(),
        centered,
        rows: t,
        shrinkage,
        target: lw.target_scale,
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

        // Degenerate branches: scaled-identity and all-zero panels match dense LW identically.
        let ortho_decl = LedoitWolfDeclaration {
            lookback_sessions: 4,
            minimum_observations: 4,
        };
        let ortho = crate::tests::SyntheticReturnView::new(
            as_of,
            vec![100, 200],
            crate::tests::synthetic_dates(19_000, 4),
            vec![0.01, 0.01, 0.01, -0.01, -0.01, 0.01, -0.01, -0.01],
            4,
            4,
            "compact-scaled-identity",
        );
        let compact_ortho =
            compact_ledoit_wolf_from_view(&ortho_decl, &ortho, as_of, TEST_CAP).unwrap();
        let dense_ortho = ledoit_wolf_from_view(&ortho_decl, &ortho, as_of).unwrap();
        assert_eq!(compact_ortho.shrinkage, 0.0);
        assert_eq!(dense_ortho.shrinkage, 0.0);
        assert!(
            (compact_ortho.quadratic(&[0.6, -0.4]).unwrap()
                - crate::cov::CovarianceRef::Dense(&dense_ortho)
                    .quadratic(&[0.6, -0.4])
                    .unwrap())
            .abs()
                <= 1e-15
        );

        let zero = crate::tests::SyntheticReturnView::new(
            as_of,
            vec![100, 200, 300],
            crate::tests::synthetic_dates(19_000, 4),
            vec![0.0; 12],
            4,
            4,
            "compact-all-zero",
        );
        let compact_zero =
            compact_ledoit_wolf_from_view(&ortho_decl, &zero, as_of, TEST_CAP).unwrap();
        let dense_zero = ledoit_wolf_from_view(&ortho_decl, &zero, as_of).unwrap();
        assert_eq!(compact_zero.shrinkage, 0.0);
        assert_eq!(dense_zero.shrinkage, 0.0);
        assert_eq!(compact_zero.quadratic(&[0.5, 0.3, 0.2]).unwrap(), 0.0);
    }
}
