//! Shared Diag identity and lifecycle DTOs.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::owner_wire::DiagError;
use crate::temporal::Timestamp;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DiagReportId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypothesisId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LifecycleLabel {
    Alive,
    Paper,
    Inactive,
    Archived,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LifecycleTransition {
    pub subject: HypothesisId,
    pub from: LifecycleLabel,
    pub to: LifecycleLabel,
    pub at: Timestamp,
}

fn validate_sha256(value: &str) -> Result<(), DiagError> {
    if value.len() != 64
        || !value
            .as_bytes()
            .iter()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
    {
        return Err(DiagError::InvalidInput);
    }
    Ok(())
}

macro_rules! statistical_id {
    ($name:ident) => {
        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(pub String);

        impl $name {
            pub fn as_str(&self) -> &str {
                &self.0
            }

            pub fn parse(value: impl Into<String>) -> Result<Self, DiagError> {
                let value = value.into();
                validate_sha256(&value)?;
                Ok(Self(value))
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(&self.0)
            }
        }
    };
}

statistical_id!(HypothesisFamilyId);
statistical_id!(FamilyAliasId);
statistical_id!(FamilyPolicyId);
statistical_id!(HypothesisAttemptId);
statistical_id!(CohortAttemptLinkId);
statistical_id!(CohortId);
statistical_id!(MultipleTestingSnapshotId);
statistical_id!(OutOfSampleLedgerEntryId);
statistical_id!(SimilaritySnapshotId);
statistical_id!(W2StatisticalRunId);

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptCmpReport {
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    pub solve_evidence_fingerprint: String,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    pub weight_artifact_fingerprint: String,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    pub status: String,
    pub weight_sum_residual: f64,
    pub max_industry_residual: f64,
    pub max_style_residual: f64,
    pub max_bound_residual: f64,
    pub tolerance: f64,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    pub deterministic_fingerprint: String,
}

impl OptCmpReport {
    pub fn computed_fingerprint(&self) -> String {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        hash.update(b"alfars.opt-comparison\0");
        for value in [
            self.solve_evidence_fingerprint.as_str(),
            self.weight_artifact_fingerprint.as_str(),
            self.status.as_str(),
        ] {
            hash.update((value.len() as u64).to_be_bytes());
            hash.update(value.as_bytes());
        }
        for value in [
            self.weight_sum_residual,
            self.max_industry_residual,
            self.max_style_residual,
            self.max_bound_residual,
            self.tolerance,
        ] {
            hash.update(value.to_bits().to_be_bytes());
        }
        format!("{:x}", hash.finalize())
    }

    pub fn validate_owner(&self) -> bool {
        let residuals = [
            self.weight_sum_residual,
            self.max_industry_residual,
            self.max_style_residual,
            self.max_bound_residual,
        ];
        self.status == "solved"
            && self.solve_evidence_fingerprint.len() == 64
            && self.weight_artifact_fingerprint.len() == 64
            && [
                self.weight_sum_residual,
                self.max_industry_residual,
                self.max_style_residual,
                self.max_bound_residual,
                self.tolerance,
            ]
            .into_iter()
            .all(f64::is_finite)
            && self.tolerance > 0.0
            && residuals
                .into_iter()
                .all(|residual| residual >= 0.0 && residual <= self.tolerance)
            && self.deterministic_fingerprint == self.computed_fingerprint()
    }

    pub fn solve_evidence_fingerprint(&self) -> &str {
        &self.solve_evidence_fingerprint
    }
    pub fn weight_artifact_fingerprint(&self) -> &str {
        &self.weight_artifact_fingerprint
    }
    pub fn status(&self) -> &str {
        &self.status
    }
    pub fn weight_sum_residual(&self) -> f64 {
        self.weight_sum_residual
    }
    pub fn max_industry_residual(&self) -> f64 {
        self.max_industry_residual
    }
    pub fn max_style_residual(&self) -> f64 {
        self.max_style_residual
    }
    pub fn max_bound_residual(&self) -> f64 {
        self.max_bound_residual
    }
    pub fn tolerance(&self) -> f64 {
        self.tolerance
    }
    pub fn deterministic_fingerprint(&self) -> &str {
        &self.deterministic_fingerprint
    }
}
