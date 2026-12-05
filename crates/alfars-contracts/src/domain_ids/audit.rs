//! Shared Audit identity types (`ApprovalId`, `ArchiveId`, `DecisionEventId`, `AuditIdError`).

use std::fmt;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditIdError {
    pub detail: String,
}

impl fmt::Display for AuditIdError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.detail)
    }
}

impl std::error::Error for AuditIdError {}

use alfars_core::ids::Sha256Hex;

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ApprovalId(pub u64);

impl ApprovalId {
    #[must_use]
    pub const fn new(v: u64) -> Self {
        Self(v)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ArchiveId(pub u64);

impl ArchiveId {
    #[must_use]
    pub const fn new(v: u64) -> Self {
        Self(v)
    }

    #[must_use]
    pub const fn as_u64(&self) -> u64 {
        self.0
    }
}

struct DecisionEventTag;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct DecisionEventId(Sha256Hex<DecisionEventTag>);

impl DecisionEventId {
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }

    pub fn parse(value: impl Into<String>) -> Result<Self, AuditIdError> {
        Sha256Hex::parse(value).map(Self).map_err(|_| AuditIdError {
            detail: "DecisionEventId must contain exactly 64 lowercase hexadecimal characters"
                .into(),
        })
    }
}

impl fmt::Display for DecisionEventId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::DecisionEventId;

    #[test]
    fn decision_event_id_accepts_valid_sha256_hex() {
        let raw = "0123456789abcdef".repeat(4);
        let id = DecisionEventId::parse(raw.clone()).expect("valid sha256");
        assert_eq!(id.as_str(), raw);
        assert_eq!(id.to_string(), raw);
    }

    #[test]
    fn decision_event_id_rejects_invalid_inputs() {
        assert!(DecisionEventId::parse("a".repeat(63)).is_err());
        assert!(DecisionEventId::parse("a".repeat(65)).is_err());
        assert!(DecisionEventId::parse("A".repeat(64)).is_err());
        assert!(DecisionEventId::parse("g".repeat(64)).is_err());

        let valid = "0123456789abcdef".repeat(4);
        let id = DecisionEventId::parse(valid.clone()).expect("valid sha256");
        let json = serde_json::to_string(&id).expect("serialize");
        assert_eq!(json, format!("\"{valid}\""));
        let decoded: DecisionEventId = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(decoded, id);

        let bad_json = format!("\"{}\"", "A".repeat(64));
        assert!(serde_json::from_str::<DecisionEventId>(&bad_json).is_err());
    }
}
