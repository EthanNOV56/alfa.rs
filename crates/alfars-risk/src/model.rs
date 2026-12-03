//! Shared risk model (risk-surface §1.9; algo risk-model).

use alfars_core::temporal::Timestamp;

use super::error::RiskError;
use super::report::RiskAssessment;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct RiskModelId(pub u64);
impl RiskModelId {
    pub fn new(v: u64) -> Self {
        Self(v)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CovarianceMatrix {
    pub dim: usize,
    pub data: Vec<f64>,
}

impl CovarianceMatrix {
    pub fn new(data: ndarray::Array2<f64>) -> Self {
        let dim = data.nrows();
        debug_assert_eq!(dim, data.ncols(), "CovarianceMatrix must be square");
        let (raw, offset) = data.into_raw_vec_and_offset();
        let start = offset.unwrap_or(0);
        Self {
            dim,
            data: raw[start..start + dim * dim].to_vec(),
        }
    }
    pub fn matrix(&self) -> ndarray::Array2<f64> {
        ndarray::Array2::from_shape_vec((self.dim, self.dim), self.data.clone())
            .expect("square covariance data")
    }
    pub fn at(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.dim + j]
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CovarianceView {
    pub model: RiskModelId,
    pub at: Timestamp,
    pub covariance: CovarianceMatrix,
    pub version: String,
    pub asset_keys: Vec<u64>,
    pub declaration: super::LedoitWolfDeclaration,
    pub input_fingerprint: String,
    pub shrinkage: f64,
    pub producer_code_hash: String,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Exposure {
    pub model: RiskModelId,
    pub dimension: String,
    pub value: f64,
    pub at: Timestamp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RiskModelCapability {
    Covariance,
    FactorExposure,
    VaR,
    Stress,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RiskModelDeclaration {
    pub name: String,
    pub version: String,
    pub capabilities: Vec<RiskModelCapability>,
}

pub trait RiskModel {
    fn estimate_cov(&self, at: Timestamp) -> Result<CovarianceView, RiskError>;
    fn exposures(&self, weights: &[f64], at: Timestamp) -> Result<Vec<Exposure>, RiskError>;
    fn assess(&self, at: Timestamp) -> Result<RiskAssessment, RiskError>;
}

pub struct FixedRiskModel {
    pub id: RiskModelId,
    pub declaration: RiskModelDeclaration,
    pub cov: CovarianceMatrix,
    /// Portfolio weights held by the model (algo risk-model v2 A-05;
    /// `assess` has no weight parameter on the trait, so the model owns them).
    pub weights: Vec<f64>,
}

impl FixedRiskModel {
    /// Portfolio variance w'Σw.
    pub fn total_var(&self) -> Result<f64, RiskError> {
        let n = self.cov.dim;
        if self.weights.len() != n {
            return Err(RiskError::InvalidInput(format!(
                "weights len {} != cov dim {}",
                self.weights.len(),
                n
            )));
        }
        let mut var = 0.0;
        for i in 0..n {
            for j in 0..n {
                var += self.weights[i] * self.cov.at(i, j) * self.weights[j];
            }
        }
        Ok(var)
    }

    /// First principal component via spectral decomposition of the
    /// covariance matrix (nalgebra symmetric_eigen; eigenvalues ascending,
    /// so PC1 = the last one).
    pub fn pc1(&self) -> Result<(f64, Vec<f64>), RiskError> {
        let n = self.cov.dim;
        if self.weights.len() != n {
            return Err(RiskError::InvalidInput(format!(
                "weights len {} != cov dim {}",
                self.weights.len(),
                n
            )));
        }
        if n == 0 {
            return Ok((0.0, Vec::new()));
        }
        let m = nalgebra::DMatrix::from_fn(n, n, |i, j| self.cov.at(i, j));
        let eig = m.symmetric_eigen();
        let lambda1 = eig.eigenvalues[n - 1];
        let v1: Vec<f64> = (0..n).map(|i| eig.eigenvectors[(i, n - 1)]).collect();
        Ok((lambda1, v1))
    }
}

impl RiskModel for FixedRiskModel {
    fn estimate_cov(&self, at: Timestamp) -> Result<CovarianceView, RiskError> {
        Ok(CovarianceView {
            model: self.id,
            at,
            covariance: self.cov.clone(),
            version: self.declaration.version.clone(),
            asset_keys: Vec::new(),
            declaration: super::LedoitWolfDeclaration {
                lookback_sessions: 2,
                minimum_observations: 2,
            },
            input_fingerprint: String::new(),
            shrinkage: 0.0,
            producer_code_hash: String::new(),
        })
    }
    fn exposures(&self, weights: &[f64], at: Timestamp) -> Result<Vec<Exposure>, RiskError> {
        Ok(weights
            .iter()
            .enumerate()
            .map(|(i, w)| Exposure {
                model: self.id,
                dimension: format!("f{i}"),
                value: *w,
                at,
            })
            .collect())
    }
    fn assess(&self, at: Timestamp) -> Result<RiskAssessment, RiskError> {
        // A-05 decomposition: total = sqrt(w'Σw); systematic = PC1
        // contribution sqrt((w'v1)^2 λ1); specific = clamp(total - system).
        let total_var = self.total_var()?;
        let (lambda1, v1) = self.pc1()?;
        let proj: f64 = self.weights.iter().zip(v1.iter()).map(|(w, v)| w * v).sum();
        let systematic_var = proj * proj * lambda1.max(0.0);
        let specific_var = (total_var - systematic_var).max(0.0);
        let total_risk = total_var.max(0.0).sqrt();
        let systematic_risk = systematic_var.max(0.0).sqrt();
        let specific_risk = specific_var.sqrt();
        let r_squared = if total_var < 1e-12 {
            0.0
        } else {
            systematic_var / total_var
        };
        let exposures = self
            .weights
            .iter()
            .enumerate()
            .map(|(i, w)| Exposure {
                model: self.id,
                dimension: format!("f{i}"),
                value: *w,
                at,
            })
            .collect();
        Ok(RiskAssessment {
            at,
            model: self.id,
            total_risk,
            systematic_risk,
            specific_risk,
            exposures,
            factor_contributions: vec![("f0".into(), systematic_risk)],
            r_squared,
            predicted_vs_realized: None,
        })
    }
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use alfars_core::temporal::Timestamp;

    fn model(cov: CovarianceMatrix, weights: Vec<f64>) -> FixedRiskModel {
        FixedRiskModel {
            id: RiskModelId(1),
            declaration: RiskModelDeclaration {
                name: "fixed".into(),
                version: "1".into(),
                capabilities: vec![RiskModelCapability::Covariance],
            },
            cov,
            weights,
        }
    }

    fn cov2() -> CovarianceMatrix {
        CovarianceMatrix {
            dim: 2,
            data: vec![0.04, 0.01, 0.01, 0.09],
        }
    }

    #[test]
    fn risk_assess_decomposition_conserved() {
        // Two-asset case: total² = systematic² + specific² (clamped).
        let m = model(cov2(), vec![0.5, 0.5]);
        let a = m.assess(Timestamp(1)).unwrap();
        let total2 = a.total_risk * a.total_risk;
        let sys2 = a.systematic_risk * a.systematic_risk;
        let spec2 = a.specific_risk * a.specific_risk;
        assert!(
            (total2 - (sys2 + spec2)).abs() < 1e-9,
            "conservation: total2={total2} sys2={sys2} spec2={spec2}"
        );
        assert!(a.r_squared >= 0.0 && a.r_squared <= 1.0 + 1e-9);
        // Single-asset degeneration: PC1 = the asset -> systematic = total.
        let one = model(
            CovarianceMatrix {
                dim: 1,
                data: vec![0.04],
            },
            vec![1.0],
        );
        let r = one.assess(Timestamp(1)).unwrap();
        assert!((r.total_risk - 0.2).abs() < 1e-12);
        assert!((r.specific_risk).abs() < 1e-12);
        assert!((r.r_squared - 1.0).abs() < 1e-12);
        // Zero matrix -> all zero.
        let zero = model(
            CovarianceMatrix {
                dim: 2,
                data: vec![0.0; 4],
            },
            vec![1.0, 1.0],
        );
        let z = zero.assess(Timestamp(1)).unwrap();
        assert_eq!(z.total_risk, 0.0);
        assert_eq!(z.r_squared, 0.0);
        // Weight/cov dimension mismatch -> error.
        assert!(model(cov2(), vec![1.0]).assess(Timestamp(1)).is_err());
    }

    #[test]
    fn risk_assess_deterministic_same_input() {
        let m = model(cov2(), vec![0.3, 0.7]);
        let a = m.assess(Timestamp(1)).unwrap();
        let b = m.assess(Timestamp(1)).unwrap();
        assert_eq!(a, b, "same model + same input -> bitwise equal");
    }
}
