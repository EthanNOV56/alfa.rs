//! Shared distributed research identity types and error codes.

use std::fmt;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DistributedResearchErrorCode {
    InvalidRequest,
    UnsupportedVersion,
    UnsupportedCapability,
    AuthenticationFailed,
    ScopeMismatch,
    NotFound,
    Integrity,
    ResourceLimit,
    AuthorityBusy,
    AuthorityBindingMismatch,
    CoordinatorUnavailable,
    LeaseExpired,
    StaleSession,
    StaleGeneration,
    StaleFence,
    InvalidResult,
    NondeterministicResult,
    Conflict,
    Internal,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DistributedIdError {
    pub code: DistributedResearchErrorCode,
    pub detail: String,
}

impl fmt::Display for DistributedIdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.detail)
    }
}

impl std::error::Error for DistributedIdError {}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .as_bytes()
            .iter()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
}

macro_rules! distributed_id {
    ($name:ident, $label:literal) => {
        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(pub String);

        impl $name {
            pub fn parse(value: impl Into<String>) -> Result<Self, DistributedIdError> {
                let value = value.into();
                if !valid_sha256(&value) {
                    return Err(DistributedIdError {
                        code: DistributedResearchErrorCode::InvalidRequest,
                        detail: concat!($label, " must be lowercase SHA-256").into(),
                    });
                }
                Ok(Self(value))
            }

            pub fn as_str(&self) -> &str {
                &self.0
            }

            pub fn from_sha256(value: String) -> Self {
                debug_assert!(valid_sha256(&value));
                Self(value)
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(&self.0)
            }
        }

        impl Serialize for $name {
            fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
            where
                S: serde::Serializer,
            {
                serializer.serialize_str(&self.0)
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: serde::Deserializer<'de>,
            {
                let value = crate::resource::deserialize_string(deserializer)?;
                Self::parse(value).map_err(serde::de::Error::custom)
            }
        }
    };
}

distributed_id!(MiningWaveSpecId, "mining wave spec id");
distributed_id!(MiningWaveId, "mining wave id");
distributed_id!(ResearchTaskId, "research task id");
distributed_id!(ResearchWorkerId, "research worker id");
distributed_id!(ResearchWorkerSessionId, "research worker session id");
distributed_id!(ResearchTaskCheckpointId, "research task checkpoint id");
distributed_id!(ResearchTaskReceiptId, "research task receipt id");
