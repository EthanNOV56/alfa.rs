//! Shared Opt identity types (`OptRunId`, `WeightArtifactId`, `OptIdError`).

use serde::{Deserialize, Serialize};

use alfars_core::ids::Sha256Hex;

struct OptRunTag;
struct WeightArtifactTag;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct OptRunId(Sha256Hex<OptRunTag>);

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct WeightArtifactId(Sha256Hex<WeightArtifactTag>);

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
        Sha256Hex::parse(value).map(Self).map_err(|_| OptIdError {
            detail: "OptRunId must contain exactly 64 lowercase hexadecimal characters".into(),
        })
    }

    #[must_use]
    pub fn from_digest(digest: [u8; 32]) -> Self {
        Self(Sha256Hex::from_bytes(digest))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }
}

impl WeightArtifactId {
    pub fn parse(value: &str) -> Result<Self, OptIdError> {
        Sha256Hex::parse(value).map(Self).map_err(|_| OptIdError {
            detail: "WeightArtifactId must contain exactly 64 lowercase hexadecimal characters"
                .into(),
        })
    }

    #[must_use]
    pub fn from_digest(digest: [u8; 32]) -> Self {
        Self(Sha256Hex::from_bytes(digest))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opt_ids_compose_sha256_hex_and_enforce_serde_canonical_hex() {
        let run = OptRunId::from_digest([0x0f; 32]);
        assert_eq!(run.as_str(), "0f".repeat(32));
        let encoded = serde_json::to_string(&run).expect("serialize");
        assert_eq!(encoded, format!("\"{}\"", "0f".repeat(32)));
        let decoded: OptRunId = serde_json::from_str(&encoded).expect("deserialize");
        assert_eq!(decoded, run);
        assert!(OptRunId::parse(&"0F".repeat(32)).is_err());
        assert!(
            serde_json::from_str::<WeightArtifactId>(&format!("\"{}\"", "0F".repeat(32))).is_err()
        );
    }
}
