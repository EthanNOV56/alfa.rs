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

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .as_bytes()
            .iter()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ApprovalId(pub u64);

impl ApprovalId {
    pub fn new(v: u64) -> Self {
        Self(v)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ArchiveId(pub u64);

impl ArchiveId {
    pub fn new(v: u64) -> Self {
        Self(v)
    }

    pub fn as_u64(&self) -> u64 {
        self.0
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct DecisionEventId(String);

impl DecisionEventId {
    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn parse(value: impl Into<String>) -> Result<Self, AuditIdError> {
        let value = value.into();
        if !is_sha256_hex(&value) {
            return Err(AuditIdError {
                detail: "DecisionEventId must contain exactly 64 lowercase hexadecimal characters"
                    .into(),
            });
        }
        Ok(Self(value))
    }
}

impl fmt::Display for DecisionEventId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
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
    }
}
