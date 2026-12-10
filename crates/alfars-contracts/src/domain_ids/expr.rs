//! Shared Expr factor identity and lifecycle enums.

use std::fmt;

use alfars_core::ids::Sha256Hex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FactorIdError {
    pub detail: String,
}

impl fmt::Display for FactorIdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.detail)
    }
}

impl std::error::Error for FactorIdError {}

#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct FactorId(pub u64);

impl FactorId {
    #[must_use]
    pub const fn new(v: u64) -> Self {
        Self(v)
    }

    #[must_use]
    pub const fn unassigned() -> Self {
        Self(0)
    }

    #[must_use]
    pub const fn as_u64(&self) -> u64 {
        self.0
    }

    #[must_use]
    pub const fn from_persisted(v: u64) -> Option<Self> {
        if v != 0 { Some(Self(v)) } else { None }
    }
}

macro_rules! stable_factor_id {
    ($name:ident, $tag:ident, $label:literal) => {
        struct $tag;

        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(Sha256Hex<$tag>);

        impl $name {
            #[must_use]
            pub fn as_str(&self) -> &str {
                self.0.as_str()
            }

            pub fn parse(value: impl Into<String>) -> Result<Self, FactorIdError> {
                Sha256Hex::parse(value)
                    .map(Self)
                    .map_err(|_| FactorIdError {
                        detail: concat!($label, " must be canonical lowercase SHA-256 hex").into(),
                    })
            }

            #[must_use]
            pub fn from_digest(bytes: &[u8]) -> Self {
                Self(Sha256Hex::from_bytes(Sha256::digest(bytes).into()))
            }
        }
    };
}

stable_factor_id!(
    FactorDefinitionId,
    FactorDefinitionTag,
    "FactorDefinitionId"
);
stable_factor_id!(
    FactorEvaluationId,
    FactorEvaluationTag,
    "FactorEvaluationId"
);
stable_factor_id!(FactorReleaseId, FactorReleaseTag, "FactorReleaseId");
stable_factor_id!(FactorCandidateId, FactorCandidateTag, "FactorCandidateId");
stable_factor_id!(
    FactorResearchScopeId,
    FactorResearchScopeTag,
    "factor research scope id"
);

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FactorDirection {
    Long,
    Reverse,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FactorLifecycle {
    Sandbox,
    Candidate,
    Registered,
    Rejected,
    Retired,
    Invalidated,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FactorFreshness {
    Valid,
    Due,
    Invalid,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FactorAdmissionVerdict {
    Register,
    Reject {
        reasons: Vec<FactorAdmissionRejection>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FactorAdmissionRejection {
    MultipleTestingNotSelected,
    HoldoutNotFresh,
    MinimumEffectNotMet,
    PowerNotAdequate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FactorAdmissionDisposition {
    Register,
    Revalidate,
    Reject,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FactorDueReason {
    FamilyPolicyNoLongerPasses,
    UpstreamEvidenceChanged,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FactorFreshnessVerdict {
    Keep,
    MarkDue { reason: FactorDueReason },
    Revalidate,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_factor_ids_compose_sha256_hex_and_preserve_serde_wire() {
        let rel = FactorReleaseId::from_digest(b"factor-release-v1");
        assert_eq!(rel.as_str().len(), 64);
        let encoded = serde_json::to_string(&rel).expect("serialize");
        let decoded: FactorReleaseId = serde_json::from_str(&encoded).expect("deserialize");
        assert_eq!(decoded, rel);
        assert!(FactorEvaluationId::parse("G".repeat(64)).is_err());
        assert!(
            serde_json::from_str::<FactorResearchScopeId>(&format!("\"{}\"", "A".repeat(64)))
                .is_err()
        );
    }
}
