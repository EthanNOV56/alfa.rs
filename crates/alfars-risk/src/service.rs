//! Risk query service (cr-042 T4): contract-side covariance/exposure supply.
//! `RiskService` is lab-assembled per scope (research/production each own one
//! instance) and is the single supply verb for opt covariance/exposure
//! (risk I-17/I-19/I-20); it parallels `RiskController` (intervention) with an
//! explicit responsibility boundary.

use std::collections::HashMap;
use std::sync::RwLock;

use alfars_core::temporal::Timestamp;

use super::RiskError;
use super::model::{CovarianceView, Exposure, RiskModel, RiskModelId};

pub struct RiskService {
    models: RwLock<HashMap<RiskModelId, Box<dyn RiskModel>>>,
}

impl RiskService {
    pub fn new() -> Self {
        Self {
            models: RwLock::new(HashMap::new()),
        }
    }

    /// Lab-assembly registration (real risk models; no synthetic production
    /// path). Consumed by lab assembly (cr-042); transitional note.
    #[allow(dead_code)]
    pub fn register(&self, model: RiskModelId, impl_: Box<dyn RiskModel>) {
        self.models
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(model, impl_);
    }

    pub fn covariance(
        &self,
        model: &RiskModelId,
        at: Timestamp,
    ) -> Result<CovarianceView, RiskError> {
        let models = self.models.read().map_err(|_| {
            RiskError::ComputationFailed("risk model registry lock poisoned".into())
        })?;
        let m = models.get(model).ok_or(RiskError::UnknownModel(*model))?;
        m.estimate_cov(at)
    }

    pub fn exposure(
        &self,
        model: &RiskModelId,
        weights: &[f64],
        at: Timestamp,
    ) -> Result<Vec<Exposure>, RiskError> {
        let models = self.models.read().map_err(|_| {
            RiskError::ComputationFailed("risk model registry lock poisoned".into())
        })?;
        let m = models.get(model).ok_or(RiskError::UnknownModel(*model))?;
        m.exposures(weights, at)
    }
}

impl Default for RiskService {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_core::temporal::Timestamp;
    use alfars_data::InstrumentId;
    use ndarray::Array2;

    struct StubModel;

    impl RiskModel for StubModel {
        fn estimate_cov(&self, at: Timestamp) -> Result<CovarianceView, RiskError> {
            let m = Array2::eye(2);
            Ok(CovarianceView {
                model: RiskModelId::new(7),
                at,
                covariance: crate::model::CovarianceMatrix::new(m),
                version: "v1".into(),
                asset_keys: Vec::new(),
                declaration: crate::LedoitWolfDeclaration {
                    lookback_sessions: 2,
                    minimum_observations: 2,
                },
                input_fingerprint: String::new(),
                shrinkage: 0.0,
                producer_code_hash: String::new(),
            })
        }
        fn exposures(&self, weights: &[f64], at: Timestamp) -> Result<Vec<Exposure>, RiskError> {
            Ok(vec![Exposure {
                model: RiskModelId::new(7),
                dimension: "market".into(),
                value: weights.iter().sum(),
                at,
            }])
        }
        fn assess(&self, at: Timestamp) -> Result<crate::report::RiskAssessment, RiskError> {
            Ok(crate::report::RiskAssessment {
                at,
                model: RiskModelId::new(7),
                total_risk: 0.0,
                systematic_risk: 0.0,
                specific_risk: 0.0,
                exposures: vec![],
                factor_contributions: vec![],
                r_squared: 0.0,
                predicted_vs_realized: None,
            })
        }
    }

    #[test]
    fn lane4_cov_risk_query_single_source() {
        let svc = RiskService::new();
        let id = RiskModelId::new(7);
        svc.register(id, Box::new(StubModel));
        let at = Timestamp::from_u64(1);
        let cov = svc.covariance(&id, at).unwrap();
        assert_eq!(cov.model, id);
        assert_eq!(cov.at, at);
        // Unknown model -> explicit UnknownModel (no more silent/panic).
        assert!(matches!(
            svc.covariance(&RiskModelId::new(99), at),
            Err(RiskError::UnknownModel(_))
        ));
    }

    #[test]
    fn lane4_exposure_dimension_single_source() {
        let svc = RiskService::new();
        let id = RiskModelId::new(7);
        svc.register(id, Box::new(StubModel));
        let ex = svc
            .exposure(&id, &[1.0, 2.0], Timestamp::from_u64(1))
            .unwrap();
        assert_eq!(ex.len(), 1);
        assert_eq!(ex[0].dimension, "market");
        assert_eq!(ex[0].value, 3.0);
    }
}

#[cfg(test)]
mod tests_extra {
    use super::*;
    use crate::model::{RiskModel, RiskModelId};
    use crate::report::RiskAssessment;

    struct StubModel;
    impl RiskModel for StubModel {
        fn estimate_cov(&self, at: Timestamp) -> Result<crate::model::CovarianceView, RiskError> {
            let m = ndarray::Array2::eye(2);
            Ok(crate::model::CovarianceView {
                model: RiskModelId::new(7),
                at,
                covariance: crate::model::CovarianceMatrix::new(m),
                version: "v1".into(),
                asset_keys: Vec::new(),
                declaration: crate::LedoitWolfDeclaration {
                    lookback_sessions: 2,
                    minimum_observations: 2,
                },
                input_fingerprint: String::new(),
                shrinkage: 0.0,
                producer_code_hash: String::new(),
            })
        }
        fn exposures(
            &self,
            weights: &[f64],
            at: Timestamp,
        ) -> Result<Vec<crate::model::Exposure>, RiskError> {
            Ok(vec![crate::model::Exposure {
                model: RiskModelId::new(7),
                dimension: "m".into(),
                value: weights.iter().sum(),
                at,
            }])
        }
        fn assess(&self, at: Timestamp) -> Result<RiskAssessment, RiskError> {
            Ok(RiskAssessment {
                at,
                model: RiskModelId::new(7),
                total_risk: 0.0,
                systematic_risk: 0.0,
                specific_risk: 0.0,
                exposures: vec![],
                factor_contributions: vec![],
                r_squared: 0.0,
                predicted_vs_realized: None,
            })
        }
    }

    #[test]
    fn lane4_risk_service_scope_bound() {
        // cr-042 risk I-20: research/production instances are isolated.
        let a = RiskService::new();
        let b = RiskService::new();
        let id = RiskModelId::new(7);
        a.register(id, Box::new(StubModel));
        assert!(a.covariance(&id, Timestamp::from_u64(1)).is_ok());
        assert!(matches!(
            b.covariance(&id, Timestamp::from_u64(1)),
            Err(RiskError::UnknownModel(_))
        ));
    }
}
