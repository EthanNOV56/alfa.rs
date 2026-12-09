//! Shared Diag identity and lifecycle DTOs.

use std::fmt;

use serde::{Deserialize, Serialize};

use alfars_core::codec::wire::WireError;
use alfars_core::ids::Sha256Hex;
use alfars_core::time::Timestamp;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LifecycleTransition {
    pub subject: HypothesisId,
    pub from: LifecycleLabel,
    pub to: LifecycleLabel,
    pub at: Timestamp,
}

macro_rules! statistical_id {
    ($name:ident, $tag:ident) => {
        struct $tag;

        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(Sha256Hex<$tag>);

        impl $name {
            #[must_use]
            pub fn as_str(&self) -> &str {
                self.0.as_str()
            }

            pub fn parse(value: impl Into<String>) -> Result<Self, WireError> {
                Sha256Hex::parse(value)
                    .map(Self)
                    .map_err(|_| WireError::InvalidInput)
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(self.as_str())
            }
        }
    };
}

statistical_id!(HypothesisFamilyId, HypothesisFamilyTag);
statistical_id!(FamilyAliasId, FamilyAliasTag);
statistical_id!(FamilyPolicyId, FamilyPolicyTag);
statistical_id!(HypothesisAttemptId, HypothesisAttemptTag);
statistical_id!(CohortAttemptLinkId, CohortAttemptLinkTag);
statistical_id!(CohortId, CohortTag);
statistical_id!(MultipleTestingSnapshotId, MultipleTestingSnapshotTag);
statistical_id!(OutOfSampleLedgerEntryId, OutOfSampleLedgerEntryTag);
statistical_id!(SimilaritySnapshotId, SimilaritySnapshotTag);
statistical_id!(W2StatisticalRunId, W2StatisticalRunTag);

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptCmpReport {
    pub solve_evidence_fingerprint: String,
    pub weight_artifact_fingerprint: String,
    pub status: String,
    pub weight_sum_residual: f64,
    pub max_industry_residual: f64,
    pub max_style_residual: f64,
    pub max_bound_residual: f64,
    pub tolerance: f64,
    pub deterministic_fingerprint: String,
}

impl OptCmpReport {
    #[must_use]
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

    #[must_use]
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

    #[must_use]
    pub fn solve_evidence_fingerprint(&self) -> &str {
        &self.solve_evidence_fingerprint
    }
    #[must_use]
    pub fn weight_artifact_fingerprint(&self) -> &str {
        &self.weight_artifact_fingerprint
    }
    #[must_use]
    pub fn status(&self) -> &str {
        &self.status
    }
    #[must_use]
    pub const fn weight_sum_residual(&self) -> f64 {
        self.weight_sum_residual
    }
    #[must_use]
    pub const fn max_industry_residual(&self) -> f64 {
        self.max_industry_residual
    }
    #[must_use]
    pub const fn max_style_residual(&self) -> f64 {
        self.max_style_residual
    }
    #[must_use]
    pub const fn max_bound_residual(&self) -> f64 {
        self.max_bound_residual
    }
    #[must_use]
    pub const fn tolerance(&self) -> f64 {
        self.tolerance
    }
    #[must_use]
    pub fn deterministic_fingerprint(&self) -> &str {
        &self.deterministic_fingerprint
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn statistical_ids_compose_sha256_hex_and_reject_invalid_wire() {
        let valid = "0123456789abcdef".repeat(4);
        let id = HypothesisFamilyId::parse(valid.clone()).expect("valid sha256");
        assert_eq!(id.as_str(), valid);
        let encoded = serde_json::to_string(&id).expect("serialize");
        assert_eq!(encoded, format!("\"{valid}\""));
        let decoded: HypothesisFamilyId = serde_json::from_str(&encoded).expect("deserialize");
        assert_eq!(decoded, id);

        assert_eq!(
            W2StatisticalRunId::parse("A".repeat(64)),
            Err(WireError::InvalidInput)
        );
        assert!(serde_json::from_str::<CohortId>(&format!("\"{}\"", "A".repeat(64))).is_err());
    }
}
