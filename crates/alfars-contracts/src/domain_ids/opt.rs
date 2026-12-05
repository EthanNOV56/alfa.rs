//! Shared Opt identity types (`OptRunId`, `WeightArtifactId`, `OptIdError`).

use serde::{Deserialize, Serialize};

use alfars_core::ids::digest::is_valid_sha256_hex;

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct OptRunId(pub String);

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct WeightArtifactId(pub String);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OptIdError {
    pub detail: String,
}

impl std::fmt::Display for OptIdError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.detail)
    }
}

impl std::error::Error for OptIdError {}

impl OptRunId {
    pub fn parse(value: &str) -> Result<Self, OptIdError> {
        Self::parse_owned(value.to_string())
    }

    pub fn parse_owned(value: String) -> Result<Self, OptIdError> {
        if !is_valid_sha256_hex(&value) {
            return Err(OptIdError {
                detail: "OptRunId must contain exactly 64 lowercase hexadecimal characters".into(),
            });
        }
        Ok(Self(value))
    }

    pub fn from_verified_hash(value: String) -> Self {
        debug_assert!(is_valid_sha256_hex(&value));
        Self(value)
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl WeightArtifactId {
    pub fn parse(value: &str) -> Result<Self, OptIdError> {
        if !is_valid_sha256_hex(value) {
            return Err(OptIdError {
                detail: "WeightArtifactId must contain exactly 64 lowercase hexadecimal characters"
                    .into(),
            });
        }
        Ok(Self(value.to_string()))
    }

    pub fn from_verified_hash(value: String) -> Self {
        debug_assert!(is_valid_sha256_hex(&value));
        Self(value)
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}
