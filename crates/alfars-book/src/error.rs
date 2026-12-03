//! Feasibility error surface (L3-P3).

use crate::book::ConstraintViolation;
use crate::book::NumericalQualityMarkers;
use crate::constraints::ConstraintSource;
use alfars_risk::RiskModelId;
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum FeasibilityError {
    ConstraintConflict {
        source: ConstraintSource,
    },
    InfeasibleSet {
        reason: String,
    },
    SolveDegenerate {
        markers: NumericalQualityMarkers,
    },
    ConstraintViolation {
        violation: ConstraintViolation,
    },
    ModelError {
        model: RiskModelId,
        reason: String,
    },
    Declaration {
        reason: String,
    },
    ResourceLimit {
        requested: usize,
        limit: usize,
        stage: String,
    },
}

impl fmt::Display for FeasibilityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for FeasibilityError {}
