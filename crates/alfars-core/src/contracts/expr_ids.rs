//! Shared Expr factor identity and lifecycle enums.

use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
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
    pub fn new(v: u64) -> Self {
        Self(v)
    }

    pub const fn unassigned() -> Self {
        Self(0)
    }

    pub fn as_u64(&self) -> u64 {
        self.0
    }

    pub fn from_persisted(v: u64) -> Option<Self> {
        (v != 0).then_some(Self(v))
    }
}

fn hex_sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn validate_sha256_hex(value: &str, label: &str) -> Result<(), FactorIdError> {
    if value.len() != 64
        || !value
            .as_bytes()
            .iter()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
    {
        return Err(FactorIdError {
            detail: format!("{label} must be canonical lowercase SHA-256 hex"),
        });
    }
    Ok(())
}

macro_rules! stable_factor_id {
    ($name:ident, $label:literal) => {
        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(pub String);

        impl $name {
            pub fn as_str(&self) -> &str {
                &self.0
            }

            pub fn parse(value: impl Into<String>) -> Result<Self, FactorIdError> {
                let value = value.into();
                validate_sha256_hex(&value, $label)?;
                Ok(Self(value))
            }

            pub fn from_digest(bytes: &[u8]) -> Self {
                Self(hex_sha256(bytes))
            }
        }

        impl Serialize for $name {
            fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
            where
                S: Serializer,
            {
                serializer.serialize_str(self.as_str())
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: Deserializer<'de>,
            {
                let value = crate::resource::deserialize_string(deserializer)?;
                Self::parse(value).map_err(|error| serde::de::Error::custom(format!("{error:?}")))
            }
        }
    };
}

stable_factor_id!(FactorDefinitionId, "FactorDefinitionId");
stable_factor_id!(FactorEvaluationId, "FactorEvaluationId");
stable_factor_id!(FactorReleaseId, "FactorReleaseId");
stable_factor_id!(FactorCandidateId, "FactorCandidateId");
stable_factor_id!(FactorResearchScopeId, "factor research scope id");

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
